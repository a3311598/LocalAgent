"""Agent Loop：模型决策 -> 槽位解析 -> 审批 -> 工具执行 -> 受控回复。

同时提供轻量 SSE 事件总线，Web 与 CLI 共享同一运行时事件流。
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
from typing import Any, Dict, List, Optional

from .approval import ApprovalManager
from .context import SessionContextStore
from .inference import InferenceEngine, _TEMPLATE_RULES
from .sessions import SessionStore
from .settings import Settings
from .tools import ToolRegistry


class EventBus:
    def __init__(self):
        self._subs: List[queue.Queue] = []
        self._lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=200)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publish(self, event_type: str, data: Dict[str, Any]):
        payload = {"type": event_type, "at": time.strftime("%H:%M:%S"), "data": data}
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass


class AgentLoop:
    def __init__(self, inference: InferenceEngine, tools: ToolRegistry,
                 sessions: SessionStore, bus: Optional[EventBus] = None,
                 settings: Optional[Settings] = None):
        self.inference = inference
        self.tools = tools
        self.sessions = sessions
        self.bus = bus or EventBus()
        self.settings = settings or Settings()
        self.evolver = None  # 由 Runtime 注入 SkillEvolver（纯代码自进化）
        self.sctx = SessionContextStore()  # 会话上下文记忆（实体/产物/不要问我开关）
        self.approvals = ApprovalManager(self._after_approval, self.bus)

    def maybe_auto_approve(self, ap: Dict[str, Any], tool_name: str) -> Optional[Dict[str, Any]]:
        """符合自动审批设置时立即自动批准（后台异步执行），返回决定后的审批记录。"""
        if not self.settings.auto_approvable(tool_name):
            return None
        note = self._assistant(ap["session_id"],
                               "已按「自动审批」设置自动批准 %s，正在后台执行，完成后回复将自动显示在对话里。" % tool_name,
                               {"auto_approved": True, "approval": ap["id"]})
        self.bus.publish("approval_result", {"session_id": ap["session_id"],
                                             "approval_id": ap["id"], "approved": True, "message": note})
        return self.approvals.decide(ap["id"], True)

    def _assistant(self, sid: str, content: str, meta: Optional[Dict] = None) -> Dict[str, Any]:
        msg = self.sessions.append(sid, "assistant", content, meta)
        self.bus.publish("message", {"session_id": sid, "message": msg})
        return msg

    def reply_to_clarify(self, text: str, session_id: str, preset_override: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """把一句话当作「对上一轮待澄清问题的回答」来处理（UI 里点选选项按钮时走这里）。
        没有待澄清问题、或答非所问返回 None，由调用方按普通对话处理。"""
        if self.evolver is None:
            return None
        text = (text or "").strip()
        if not text or not (session_id and self.sessions.exists(session_id)):
            return None
        if self.evolver.get_pending(session_id) is None:
            return None
        self.evolver.begin_turn(session_id)
        self.evolver._turn_is_clarify_reply = True
        clar = self.evolver.handle_clarify_reply(session_id, text, preset_override=preset_override)
        if clar is None:
            return None
        out = self._handle_clarify_outcome(session_id, text, clar)
        if out is None:
            return None
        self.evolver.log_dialogue(session_id, text)
        return out

    def handle(self, user_text: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        user_text = (user_text or "").strip()
        if not user_text:
            return {"status": "error", "reason": "空消息"}
        sid = session_id if (session_id and self.sessions.exists(session_id)) else self.sessions.create()["id"]
        if self.evolver is not None:
            self.evolver.begin_turn(sid)
        # 只有「发出待澄清问题之后的紧接着这一句」才可能是在回答它；在进入正常流程前先判定并记下（之后匹配技能/学习都不再顶掉它）
        self._clarify_answer_turn = bool(self.evolver._pending_matches_turn(sid, user_text))
        umsg = self.sessions.append(sid, "user", user_text)
        self.bus.publish("message", {"session_id": sid, "message": umsg})
        if self.evolver is not None:
            self.evolver.log_dialogue(sid, user_text)

        # 系统控制：清空上下文 / 压缩上下文
        low = user_text.lower()
        if any(k in low for k in ("清空会话", "清空上下文", "清除上下文", "清空对话", "清空当前会话",
                                  "重置对话", "重新开始", "clear session", "新建会话")):
            self.sessions.clear(sid)
            if self.evolver is not None:
                self.evolver.clear_pending(sid)
            self.sctx.clear(sid)
            self.bus.publish("session_cleared", {"session_id": sid})
            # 清空后不再把确认语写回会话，保证上下文真正为空；确认语只在本次响应里返回
            return {"status": "ok", "session_id": sid, "reply": "当前会话上下文已清空，可以重新开始。",
                    "decision": {"intent": "system", "tool": "none", "template": "none", "source": "clear"}}
        if any(k in low for k in ("压缩上下文", "压缩会话", "压缩对话", "压缩一下上下文",
                                  "总结上下文", "摘要上下文", "compact context", "compact")):
            msg = self.sessions.compress(sid, exclude_ids=[umsg["id"]])
            if msg is None:
                # 没有可压缩的历史：把刚写入的这条命令也清掉，保持空上下文
                self.sessions.clear(sid)
                self.bus.publish("session_cleared", {"session_id": sid})
                return {"status": "ok", "session_id": sid, "reply": "当前会话没有可压缩的上下文。",
                        "decision": {"intent": "system", "tool": "none", "template": "none", "source": "compress"}}
            self.bus.publish("message", {"session_id": sid, "message": msg})
            decision = {"intent": "system", "tool": "none", "template": "none", "source": "compress"}
            return {"status": "ok", "session_id": sid, "reply": msg["content"], "message": msg, "decision": decision}

        # 会话级「不要一直问我」开关：说一次即对本会话生效（生成类任务改用内置默认值直接做）
        if SessionContextStore.detect_no_ask(user_text):
            self.sctx.set_no_ask(sid, True)
            if re.fullmatch(r"(?:好|好的|请)?[^，。！？\n]{1,18}", user_text):
                return self._assistant_wrap(sid,
                    "好的，之后生成类任务我会用内置默认配置直接做，不再逐项追问；"
                    "涉及打开文件等关键动作仍会走审批确认。",
                    {"intent": "chat", "tool": "none", "template": "none", "source": "no_ask"})

        refresh = any(k in user_text for k in ("刷新", "重新查", "重查", "最新数据"))

        # 0) 上一轮「需要你确认一下」的回复：序号 / 名字 / 取消 / 1和3 / 补充参数 → 直接继续执行
        if self.evolver is not None:
            pick_txt = self.evolver.clarify_pick_text(user_text)
            if pick_txt:
                return self._assistant_wrap(sid, pick_txt,
                                           {"intent": "chat", "tool": "none", "template": "none", "source": "clarify"})
            clar = self.evolver.handle_clarify_reply(sid, user_text)
            if clar is not None:
                # 本句就是在回答上一轮的待澄清问题（标记后，若 _handle_clarify_outcome 返回 None 走新话题，
                # 会在 handle 发布 decision 之后被判定为新话题；正常返回则待澄清项已消费/已重问）
                self.evolver._turn_is_clarify_reply = True
                handled = self._handle_clarify_outcome(sid, user_text, clar)
                if handled is not None:
                    return handled
                # 用户选了「都不是，我自己说」：继续走正常流程，按这句话重新识别

        # 0.5) 通用示教指令：任意文本规则（示例归纳）/ 任意公开 JSON 接口（教学定义）
        if self.evolver is not None:
            teach_rep = self.evolver.try_teach(user_text)
            if teach_rep is not None:
                if teach_rep.get("learned_now"):
                    self.bus.publish("tools_changed", {"tools_count": len(self.tools.tools)})
                reply = teach_rep.get("summary") or teach_rep.get("error") or "示教完成。"
                decision = {"intent": "tool", "tool": teach_rep.get("tool_name") or "none",
                            "template": "none", "source": "teach"}
                return self._assistant_wrap(sid, reply, decision)

        # 0.6) 纯代码 RSI 元层：自合成产物技能、自生成需求澄清、自改进训练超参
        # 完全离线，不调用任何其它智能体或外部 API
        rsi = getattr(self, "rsi", None)
        if rsi is not None:
            try:
                rsi_r = rsi.route(user_text, sid, loop=self)
            except Exception as e:
                rsi_r = {"status": "ok", "session_id": sid,
                         "reply": "RSI 自合成未通过（未写入技能或文件）：%s" % e,
                         "decision": {"intent": "tool", "tool": "rsi_build",
                                      "template": "none", "source": "rsi_error"}}
            if rsi_r is not None:
                if rsi_r.get("status") in ("pending_approval", "auto_approved"):
                    return rsi_r
                if rsi_r.get("status") == "clarify" and rsi_r.get("decision", {}).get("source") == "rsi_clarify":
                    self.bus.publish("clarify", {"session_id": sid, "question": rsi_r.get("reply")})
                return self._assistant_wrap(sid, rsi_r.get("reply") or "",
                                           rsi_r.get("decision") or {"intent": "tool", "tool": "rsi_build",
                                                                     "template": "none", "source": "rsi"})

        # 0.7) 产物续聊：刚生成的产物说「打开一下游戏 / 运行那个贪吃蛇」直接打开产物文件，
        #      不再当成本机应用去扫描；「好了没有」汇报产物状态
        art = self.sctx.artifact_open(sid, user_text)
        if art is not None and art.get("main") and os.path.isfile(str(art["main"])):
            decision = {"intent": "tool", "tool": "open_artifact", "template": "none",
                        "source": "context_artifact"}
            self.bus.publish("decision", {"session_id": sid, "decision": decision})
            args = {"path": art["main"], "name": art.get("name") or ""}
            ap = self.approvals.create(
                "open_artifact", args, sid,
                "即将打开最近生成的产物「%s」：\n%s" % (art.get("name") or "产物", art["main"]),
                {"session_id": sid, "user_text": user_text, "decision": decision,
                 "slots": args, "args": args, "tool": "open_artifact", "prefix": ""},
            )
            decided = self.maybe_auto_approve(ap, "open_artifact")
            if decided:
                return {"status": "auto_approved", "session_id": sid,
                        "approval": decided, "decision": decision, "args": args}
            return {"status": "pending_approval", "session_id": sid,
                    "approval": ap, "decision": decision, "args": args}
        art_s = self.sctx.artifact_status(sid, user_text)
        if art_s is not None and not art:
            names = "、".join(os.path.basename(f) for f in art_s.get("files") or []) or "（空）"
            reply = ("已经生成好了：%s（%s），共 %d 个文件（%s），保存在 %s。\n"
                     "说「打开一下%s」即可用系统默认程序打开（会先走审批确认）。"
                     ) % (art_s.get("name") or "产物", art_s.get("kind") or "",
                          len(art_s.get("files") or []), names, art_s.get("dir"),
                          art_s.get("name") or "产物")
            return self._assistant_wrap(sid, reply,
                                        {"intent": "chat", "tool": "none", "template": "none",
                                         "source": "context_artifact"})

        # 0.8) 指代消解：把「它 / 那个 / 刚才查的」按最近实体改写后再决策；解析不了保持原句，不猜
        ctx_note = ""
        rw = self.sctx.resolve_pronoun(sid, user_text)
        if rw is not None:
            ctx_note = "（已按上文把代词解析为「%s」）" % rw["value"]
            user_text = rw["text"]

        learn_prefix = re.match(r"^\s*(?:请|帮我|帮忙)?\s*(?:学习|学会|教我)(?:一下|一个|一项|新技能)?\s*[:：]?\s*(.+)$", user_text)

        decision = self.inference.predict(user_text)
        model_raw_tool = decision.get("tool") or "none"
        m_spec = self.tools.get(model_raw_tool)
        model_tool = (model_raw_tool if (m_spec is not None and decision["intent"] in ("tool", "agent")) else None)
        model_tool_learned = bool(model_tool and (m_spec or {}).get("learned"))

        tool_name = model_raw_tool
        use_tool = False
        learn_summary = ""
        follow_args = None

        # 1) 显式学习指令：「学习查天气」「学会汇率查询」
        if learn_prefix and self.evolver is not None:
            tool_name, learn_summary = self._learn_or_none(learn_prefix.group(1), learn_text=user_text, sid=sid)
            if not tool_name:
                return self._assistant_wrap(sid, learn_summary or "现场学习未成功。",
                                           {"intent": "tool", "tool": "none", "template": "none", "source": "evolve"})
            use_tool = True
            decision.update({"intent": "tool", "tool": tool_name, "template": "none", "source": "evolve"})
        elif self.evolver is not None:
            cached_t = self.evolver.match_cached(user_text)
            bp_hit = self.evolver.match_blueprint(user_text)
            auto_learn_on = self.settings.get().get("auto_learn_skills", True)
            override = set((bp_hit or {}).get("override_tools") or ["calculator", "echo"])

            # 2) 已学技能缓存命中：当模型没选出工具、或模型在多个已学技能间混淆、或误判成计算器等通用工具时优先用缓存
            if cached_t and (model_tool is None or model_tool_learned or model_tool in ("calculator", "echo")
                             or decision["source"] == "fallback"):
                tool_name, use_tool = cached_t, True
                if model_tool != cached_t:
                    decision.update({"intent": "tool", "tool": tool_name, "template": "none", "source": "skill_cache"})
                    # 基于对话内容学习：这次说法模型没认出、但关键词命中了技能，记入回放池供下次训练
                    self.evolver.record_dialogue_sample(cached_t, user_text)
            # 3) 未学蓝图骨架命中且模型未锁定某个专用内置工具：先本地资料/缓存，本地走不通再现场学习（联网兜底）
            elif bp_hit and auto_learn_on and (model_tool is None or model_tool_learned
                                               or model_tool in override or decision["source"] == "fallback"):
                local_ans = (self.evolver.local_first_answer(user_text, refresh=refresh)
                             if self.settings.get().get("local_first_enabled", True) else None)
                if local_ans:
                    decision.update({"intent": "tool", "tool": "local_knowledge",
                                     "template": "none", "source": "local_first"})
                    return self._assistant_wrap(sid, local_ans, decision)
                if bp_hit.get("local_first") and not self.settings.get().get("web_search_enabled", True):
                    return self._assistant_wrap(sid, "联网检索已在设置中关闭，且本地资料未找到相关内容。可在左侧「设置 → 学习与缓存」重新开启。", decision)
                tool_name, learn_summary = self._learn_or_none(user_text, learn_text=user_text, sid=sid)
                use_tool = bool(tool_name)
                decision.update({"intent": "tool", "tool": tool_name or "none", "template": "none", "source": "evolve"})
                if not tool_name:
                    return self._assistant_wrap(sid, learn_summary or "现场学习未成功。", decision)
            # 3.5) 明确是「打开/启动 某应用」但本机没有该应用：如实提示，不再误走 read_file / enable_agent
            elif (not cached_t and bp_hit is None
                  and (model_tool in (None, "read_file", "calculator", "echo")
                       or (model_tool == "enable_agent" and decision.get("source") == "fallback"))
                  and self.evolver.looks_like_app_launch(user_text)):
                return self._assistant_wrap(sid, self.evolver.app_not_found_reply(user_text),
                                           {"intent": "tool", "tool": "skill_open_app",
                                            "template": "none", "source": "app_not_found"})
            # 4) 其它情况：若模型选的已学技能并没有关键词命中（短续问如「北京呢」容易被模型误判成知识查询），
            #    优先按对话上下文沿用上一轮技能；「那 XXX 呢 / 换成 XXX」这类明显续问即使模型低置信度选错别的工具也先看上下文；
            #    否则直接信任模型已选出的已注册工具
            elif model_tool is not None:
                conf_t = float(((decision.get("confidence") or {}).get("tool")) or 0)
                fu = self._contextual_followup(sid, user_text) if (
                    (model_tool_learned and not cached_t)
                    or (not cached_t and not model_tool_learned and conf_t < 0.6
                        and self._FOLLOWUP_MARK_RE.search(user_text))) else None
                if fu:
                    tool_name, follow_args = fu
                    use_tool = True
                    decision.update({"intent": "tool", "tool": tool_name, "template": "none", "source": "context"})
                else:
                    tool_name, use_tool = model_tool, True
            else:
                # 模型给了未注册工具名时如实提示；否则先尝试「基于对话上下文续问」，再走对话模板
                if decision["intent"] in ("tool", "agent") and model_raw_tool != "none" and not m_spec:
                    return self._assistant_wrap(sid, "模型选择的工具未注册：%s" % model_raw_tool, decision)
                fu = self._contextual_followup(sid, user_text)
                if fu:
                    tool_name, follow_args = fu
                    use_tool = True
                    decision.update({"intent": "tool", "tool": tool_name, "template": "none", "source": "context"})
                else:
                    tool_name = model_raw_tool
        elif m_spec is not None and decision["intent"] in ("tool", "agent"):
            tool_name, use_tool = model_raw_tool, True

        self.bus.publish("decision", {"session_id": sid, "decision": decision})

        # 走到这里：本句若没能用上上一轮的「需要你确认」（既没有执行/取消/重问/选“我自己说”，
        # 例如工作流先学习、命中别的技能、闲聊、答非所问）→ 它是新话题，旧的待澄清项作废，不再挂着影响后续消息
        if self.evolver is not None and not getattr(self.evolver, "_turn_is_clarify_reply", False):
            try:
                self.evolver._matched_turns.add(self.evolver._turn)
                if self.evolver.get_pending(sid) is not None:
                    self.evolver.clear_pending(sid)
            except Exception:
                pass
        self.evolver._turn_is_clarify_reply = False

        if use_tool and self.tools.get(tool_name):
            spec = self.tools.get(tool_name)
            # 弱工具护栏：问句里完全不含该工具领域关键词（如天气词/算式词/文件词）时，
            # 不把模型低相关度的工具选择强行执行（防幻觉），转诚实回复
            if (decision.get("source") in ("model", "fallback")
                    and self._weak_tool_question(tool_name, user_text, spec)):
                decision.update({"intent": "chat", "tool": "none", "template": "unknown", "source": "honest"})
                return self._assistant_wrap(sid, self._honest_reply(sid, user_text), decision)
            # 联网关闭时，依赖外网的已学技能（检索/解释/HTTP 数据）不执行、不吃缓存，
            # 如实转诚实回复——避免拿陈旧或不相干的联网资料冒充答案
            if (spec.get("learned")
                    and not self.settings.get().get("web_search_enabled", True)
                    and self._tool_needs_web(tool_name, spec)):
                decision.update({"intent": "chat", "tool": "none", "template": "unknown", "source": "honest"})
                return self._assistant_wrap(sid, self._honest_reply(sid, user_text), decision)
            known = self.tools.agents.list()
            if spec.get("learned") and self.evolver is not None:
                if follow_args is not None:
                    slots = dict(follow_args)
                else:
                    # 不确定就问：参数有歧义/缺失时先列出前 N 个可选项让用户确定，不贸然猜测执行
                    # （本句已是在回答上一个待澄清问题时，不再追问新的、把旧问题顶掉）
                    clar = None if getattr(self, "_clarify_answer_turn", False) else self.evolver.maybe_clarify(user_text, sid, tool=tool_name)
                    if clar:
                        # 先展示「需要你确认」的问题，再把本次学习摘要（若有）附在后面，方便在对话里看到新技能学到了什么
                        learn_note = learn_summary or ""
                        learn_summary = ""
                        self.bus.publish("decision", {"session_id": sid, "decision": decision})
                        return self._assistant_wrap(sid, clar["text"] + ("\n\n" + learn_note if learn_note else ""),
                                                   {"intent": "tool", "tool": tool_name, "template": "none",
                                                    "source": "clarify"})
                    try:
                        slots = self.evolver.extract_args(tool_name, user_text)
                    except Exception as e:
                        from .evolve import MathClarify
                        if isinstance(e, MathClarify) and not getattr(self, "_clarify_answer_turn", False):
                            clar = self.evolver.maybe_clarify(user_text, sid, tool=tool_name)
                            if clar:
                                learn_note = learn_summary or ""
                                learn_summary = ""
                                self.bus.publish("decision", {"session_id": sid, "decision": decision})
                                return self._assistant_wrap(sid, clar["text"] + ("\n\n" + learn_note if learn_note else ""),
                                                           {"intent": "tool", "tool": tool_name, "template": "none",
                                                            "source": "clarify"})
                        return self._assistant_wrap(sid, str(e),
                                                   {"intent": "tool", "tool": tool_name, "template": "none",
                                                    "source": "slot_error"})
                # 本地优先：开启时知识类技能执行前，先查本地知识缓存与本地资料；本地走不通才真正联网（用户说「刷新」时跳过）
                ev_spec = (self.evolver.skills.get(tool_name) or {}) if self.evolver is not None else {}
                if (ev_spec.get("local_first") and self.settings.get().get("auto_learn_skills", True)
                        and self.settings.get().get("local_first_enabled", True)
                        and not refresh and slots.get("topic")):
                    local_ans = self.evolver.local_knowledge_for_topic(str(slots["topic"]), refresh=refresh)
                    if local_ans:
                        decision.update({"intent": "tool", "tool": "local_knowledge",
                                         "template": "none", "source": "local_first"})
                        return self._assistant_wrap(sid, local_ans, decision)
            else:
                slots = self.inference.extract_slots(user_text, tool_name, known)
            args = self._fill_defaults(tool_name, slots, user_text)
            if spec.get("learned"):
                args["refresh"] = bool(refresh or args.get("refresh"))
            if tool_name == "dispatch_agent":
                p = dict(args.get("params") or {})
                p.setdefault("timeout", self.settings.get()["default_timeout"])
                args["params"] = p
            if learn_summary and spec["requires_approval"]:
                # 学习摘要先单独展示，审批通过后的执行结果不再重复拼接摘要
                self._assistant(sid, learn_summary, {"source": decision.get("source"),
                                                     "intent": "tool", "tool": tool_name})
                learn_summary = ""
            ctx = {"session_id": sid, "user_text": user_text, "decision": decision,
                   "slots": slots, "args": args, "tool": tool_name,
                   "prefix": ((ctx_note + "\n") if ctx_note else "") + learn_summary}
            if spec["requires_approval"]:
                ap = self.approvals.create(
                    tool_name, args, sid,
                    "即将执行需要确认的操作：%s(%s)" % (tool_name, json.dumps(args, ensure_ascii=False)),
                    ctx,
                )
                decided = self.maybe_auto_approve(ap, tool_name)
                if decided:
                    return {"status": "auto_approved", "session_id": sid,
                            "approval": decided, "decision": decision, "args": args}
                return {"status": "pending_approval", "session_id": sid,
                        "approval": ap, "decision": decision, "args": args}
            return self._execute_and_reply(ctx)

        reply = self.inference.render_chat(decision["template"], {"agent_count": len(self.tools.agents.list())})
        reply, decision = self._honest_chat_guard(sid, user_text, decision, reply)
        if ctx_note and decision.get("source") != "honest":
            reply = ctx_note + "\n" + reply
        return self._assistant_wrap(sid, reply, decision)

    # —— 幻觉抑制：canned 聊天模板不覆盖的真实问题，如实承认答不准，不编造 ——
    _CANNED_TEMPLATES = frozenset({"greeting", "identity", "capability", "thanks", "bye", "help",
                                   "smalltalk", "unknown"})
    _QUESTIONISH_RE = re.compile(
        r"[？?]\s*$|什么|为什么|怎么会|怎么才能|怎么样|如何|意思|区别|原理|"
        r"能不能|可不可以|会不会|值得|还是|吗[？?。!！]?$")
    # 内置工具的领域关键词（用于弱工具护栏判定）
    _TOOL_DOMAIN_KW = {
        "get_time": ("几点", "时间", "日期", "几号", "现在", "今天", "明天", "什么时候"),
        "calculator": ("算", "计算", "等于", "加", "减", "乘", "除", "+", "-", "*", "/"),
        "list_dir": ("列", "目录", "文件夹", "文件", "ls", "路径"),
        "read_file": ("读", "文件", "内容", "read"),
        "system_info": ("系统", "运行状态", "信息", "内存", "磁盘", "版本", "环境", "本机", "配置"),
        "system_health": ("健康", "体检", "卡不卡", "cpu", "内存压力", "swap", "磁盘", "电池"),
        "echo": ("重复", "回显", "复述", "echo"),
        "discover_agents": ("扫描", "发现", "查找本机", "detect", "agent"),
        "list_agents": ("agent", "列表"),
        "enable_agent": ("agent", "启用", "启动", "激活"),
        "disable_agent": ("agent", "停用", "禁用", "关闭"),
        "dispatch_agent": ("agent", "派发", "交给", "委派", "调用", "执行"),
        "open_artifact": ("游戏", "网页", "页面", "插件", "脚本", "产物", "打开"),
        "rsi_build": ("开发", "生成", "写一个", "创建", "做个", "做一个"),
        "rsi_state": ("rsi", "元层", "代次"),
    }

    def _honest_reply(self, sid: str, user_text: str) -> str:
        """如实承认当前答不准，并给出可行路径；同时记下主题供后续指代。"""
        topic = None
        if self.evolver is not None:
            try:
                topic = self.evolver._extract_topic(user_text)
            except Exception:
                topic = None
        if topic and 2 <= len(topic) <= 30:
            self.sctx.record(sid, "topic", topic)
        web_on = self.settings.get().get("web_search_enabled", True)
        tail = "" if web_on else "当前联网检索已在设置中关闭。"
        return ("这个问题我目前答不准，我不想编造答案：本地小模型只做意图/工具决策，没有开放式生成能力。%s\n"
                "可以：\n"
                "· 直接教我：学习「主题」：问题 => 答案（学会后重启也保留）\n"
                "· 在「设置 → 学习与缓存」开启联网检索，我会现场学习后再回答\n"
                "· 或者换个更具体的说法，我看看现有工具能不能做") % tail

    def _tool_domain_keywords(self, tool_name: str, spec: Dict[str, Any]) -> List[str]:
        kws = list(self._TOOL_DOMAIN_KW.get(tool_name) or [])
        if spec.get("learned"):
            kws += [str(k) for k in (spec.get("keywords") or [])]
        return [k.lower() for k in kws]

    # 依赖联网检索/解释的技能管线操作符：联网检索关闭时这些已学技能无法正常工作，
    # 不应再抢答（哪怕有陈旧缓存），否则等于拿不相干资料冒充答案。
    # 注意不含 http_json：天气/空气质量等结构化公共数据接口不属于「联网检索」，
    # 不受 web_search_enabled 开关管辖，不能被此护栏误伤。
    _WEB_PIPELINE_OPS = frozenset({"web_search", "web_explain"})

    def _tool_needs_web(self, tool_name: str, spec: Dict[str, Any]) -> bool:
        if not spec.get("learned") or self.evolver is None:
            return False
        ev_spec = (self.evolver.skills.get(tool_name) or {})
        for st in (ev_spec.get("pipeline") or []):
            if st.get("op") in self._WEB_PIPELINE_OPS:
                return True
        return False

    def _weak_tool_question(self, tool_name: str, user_text: str, spec: Dict[str, Any]) -> bool:
        """问句但完全不含目标工具领域关键词 → 视为模型误选工具，不强行执行。"""
        if not (self._QUESTIONISH_RE.search(user_text or "") and len(user_text or "") >= 5):
            return False
        kws = self._tool_domain_keywords(tool_name, spec)
        if not kws:
            # 已学技能却拿不到领域关键词：视为无领域证据，按弱工具处理；未知工具不拦
            return bool(spec.get("learned"))
        low = (user_text or "").lower()
        if any(k in low for k in kws):
            return False
        # 带运算符/运算词的数字输入不拦（可能只是问法特殊）
        if tool_name == "calculator" and re.search(r"\d", user_text) \
                and re.search(r"[+\-*/%×÷=]|乘|除|加|减|次方", user_text):
            return False
        return True

    def _honest_chat_guard(self, sid: str, user_text: str, decision: Dict[str, Any],
                           reply: str) -> tuple:
        tpl = decision.get("template")
        if decision.get("intent") != "chat" or tpl not in self._CANNED_TEMPLATES:
            return reply, decision
        if decision.get("source") == "fallback":
            # 关键词明确命中的寒暄/身份/帮助类，模板回复是准确的
            return reply, decision
        low = (user_text or "").lower()
        kw_hit = any(kw in low for _t, kws in _TEMPLATE_RULES for kw in kws)
        questionish = bool(self._QUESTIONISH_RE.search(user_text or "")) and len(user_text or "") >= 5
        if not (questionish and not kw_hit):
            return reply, decision
        reply = self._honest_reply(sid, user_text)
        decision = dict(decision)
        decision["source"] = "honest"
        return reply, decision

    def _learn_or_none(self, query_text: str, learn_text: str, sid: str):
        """执行现场学习闭环，返回 (tool_name or None, 前缀说明文本)。"""
        rep = self.evolver.learn_for_text(query_text, trigger=learn_text)
        if rep.get("learned_now"):
            self.bus.publish("tools_changed", {"tools_count": len(self.tools.tools)})
        tn = rep.get("tool_name")
        return tn, rep.get("summary", "")

    # ---------- 澄清回复的处理：按用户选的序号/名字继续执行，或取消 / 换参 ----------
    def _clarify_args(self, kind: Optional[str], opt: Dict[str, Any], preset: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        val = opt.get("value")
        if kind == "app":
            return {"app": opt.get("app") or val}
        if kind == "app_choices":
            return {"query": val, "round": 0}
        if kind == "file":
            return {"path": opt.get("path") or val}
        if kind == "url":
            return {"url": opt.get("url") or val}
        if kind == "expr":
            return {"expr": val}
        if kind == "count":
            return {"path": val, "kind": (preset or {}).get("count_kind") or "files"}
        if kind == "city":
            return {"city": val, "_city_note": "", "_metric": (preset or {}).get("metric") or "天气"}
        if kind == "topic":
            return {"topic": val}
        return {"value": val}

    def _handle_clarify_outcome(self, sid: str, user_text: str, clar) -> Optional[Dict[str, Any]]:
        action, p, tool, payload = clar
        dec0 = {"intent": "tool" if tool else "chat", "tool": tool or "none", "template": "none",
                "source": "clarify", "clarify": {"id": p.get("id"), "action": action}}
        if action == "cancel":
            return self._assistant_wrap(sid, "好的，已取消本次操作。", {**dec0, "intent": "chat", "tool": "none"})
        if action == "switch_url":
            return self._assistant_wrap(sid, "好的，请直接说「打开 <完整网址>」，例如「打开 https://www.example.com/path」。", dec0)
        if action == "free":
            if p.get("bind_kind") == "app":
                tip = "好的，请直接说出要打开的应用名称（本机已安装的应用），例如「打开 Safari」。"
            elif p.get("bind_kind") == "app_choices":
                tip = "好的，请直接说出应用名称，例如「Safari」。"
            elif p.get("bind_kind") == "expr":
                tip = "好的，请直接写出完整算式，例如「12+100」或「1+2+3+...+100」。\n如果只是刚才那个选项里的数字（如 2、12、100），请连名字一起说，例如「用 100 算」「算 1+3+...+99」。"
            else:
                tip = "好的，请直接补充要查的内容（例如城市名、文件名或主题）。"
            return self._assistant_wrap(sid, tip, dec0)
        if action == "reask":
            # 不离开待澄清：已经把下一批候选放进新的澄清问题里，原样返回它的文本
            return self._assistant_wrap(sid, str(payload or ""), dec0)
        if action == "explain":
            again = "我没太明白「%s」的意思。\n" % user_text.strip()
            if p.get("options"):
                return self._assistant_wrap(sid, again + "你可以换个说法，或按上面的选项回复序号/名字（回复「取消」可放弃本次操作）。", dec0)
            return self._assistant_wrap(sid, again + "请换个说法再试一次。", dec0)

        spec_ev = (self.evolver.skills.get(tool) or {}) if (self.evolver is not None and tool) else {}
        preset = dict(self.evolver.pending.get("ctx") or {}) if self.evolver is not None else {}
        tspec = self.tools.get(tool) if tool else None
        if not tspec:
            return self._assistant_wrap(sid, "对应的技能已不存在，本次操作取消。", dec0)
        if action == "multi":
            opts = payload or []
            if spec_ev.get("param_kind") in ("city", "app", "file", "url", "expr", "count", "topic"):
                # 一次选多个同一类参数：逐个执行，结果合并回复（需要一个参数只认一个的技能取第一项）
                opts = opts[:1]
            if len(opts) <= 1:
                action, payload = "execute", self._clarify_args(spec_ev.get("param_kind"), opts[0], preset) if opts else {}
            else:
                replies, errors = [], []
                for o in opts:
                    a = self._clarify_args(spec_ev.get("param_kind"), o, preset)
                    if spec_ev.get("param_kind") == "app":
                        from .evolve import find_app, _clean_app_query
                        app = find_app(_clean_app_query(o.get("app") or o.get("value") or ""))
                        if not app:
                            errors.append("本机没有找到应用「%s」" % (o.get("label") or o.get("value")))
                            continue
                        a = {"app": app["name"]}
                    if spec_ev:
                        a = {**{k: v for k, v in (spec_ev.get("default_args") or {}).items() if not str(k).startswith("_")}, **a}
                    a["refresh"] = False
                    ctx = {"session_id": sid, "user_text": user_text, "decision": dec0, "slots": a,
                           "args": a, "tool": tool, "prefix": ""}
                    if tspec["requires_approval"]:
                        ap = self.approvals.create(tool, a, sid,
                                                   "即将执行需要确认的操作：%s(%s)" % (tool, json.dumps(a, ensure_ascii=False)), ctx)
                        decided = self.maybe_auto_approve(ap, tool)
                        if decided:
                            replies.append("已自动批准 %s（%s）并开始执行，结果稍后显示。" % (tool, json.dumps(a, ensure_ascii=False)))
                        else:
                            replies.append("已为 %s 创建审批（%s），请到「待审批」里确认或拒绝。" % (tool, json.dumps(a, ensure_ascii=False)))
                        continue
                    try:
                        out = self._execute_and_reply(ctx)
                        replies.append(out.get("reply", ""))
                    except Exception as e:
                        errors.append("%s 执行失败：%s" % (tool, e))
                text = "\n\n".join([x for x in replies if x] + errors)
                return self._assistant_wrap(sid, text or "没有可执行的项目。", dec0)
        args = dict(payload or {})
        if spec_ev:
            for k, v in (spec_ev.get("default_args") or {}).items():
                if not str(k).startswith("_") and k not in args:
                    args[k] = v
            args["refresh"] = False
        slots = dict(args)
        ctx = {"session_id": sid, "user_text": user_text,
               "decision": {**dec0, "intent": "tool"}, "slots": slots, "args": args,
               "tool": tool, "prefix": ""}
        if tspec["requires_approval"]:
            ap = self.approvals.create(tool, args, sid,
                                       "即将执行需要确认的操作：%s(%s)" % (tool, json.dumps(args, ensure_ascii=False)), ctx)
            decided = self.maybe_auto_approve(ap, tool)
            if decided:
                return {"status": "auto_approved", "session_id": sid, "approval": decided, "decision": ctx["decision"], "args": args}
            return {"status": "pending_approval", "session_id": sid, "approval": ap, "decision": ctx["decision"], "args": args}
        out = self._execute_and_reply(ctx)
        out["decision"]["clarify"] = dec0["clarify"]
        return out

    # ---------- 基于对话上下文的续问（沿用上一轮已学技能，只换参数） ----------
    _FOLLOWUP_MARK_RE = re.compile(
        r"(呢|吗|换成|换到|改查|改问|再查|再问|再来|还有|另外|那|查一下|查查|看看|怎么样|如何|是什么|介绍一下|打开|启动)")

    def _contextual_followup(self, sid: str, user_text: str):
        """上一轮执行过已学技能时，把「北京呢 / 那量子计算呢 / 换成上海」这类续问识别为同一技能的新参数。"""
        if self.evolver is None:
            return None
        t = (user_text or "").strip()
        if not (2 <= len(t) <= 28):
            return None
        try:
            msgs = self.sessions.messages(sid)
        except Exception:
            return None
        if len(msgs) < 2:
            return None
        # 当前用户消息已追加在末尾，向前找最近一次真正执行过的「已学技能」
        prev_tool = None
        prev_tool_idx = -1
        for i in range(len(msgs) - 2, max(-1, len(msgs) - 10), -1):
            m = msgs[i]
            meta = m.get("meta") or {}
            tool = meta.get("tool")
            if m.get("role") == "assistant" and tool and (self.tools.get(tool) or {}).get("learned"):
                prev_tool, prev_tool_idx = tool, i
                break
        if not prev_tool:
            return None
        spec = self.evolver.skills.get(prev_tool) or {}
        kind = spec.get("param_kind", "city")
        has_mark = bool(self._FOLLOWUP_MARK_RE.search(t))
        if not has_mark and len(t) > 4:
            return None

        if kind == "city":
            city, note, unresolved = self.evolver._resolve_city(t)
            if not city or unresolved:
                return None
            args = dict(spec.get("default_args") or {})
            args["city"] = city
            args["_city_note"] = note
            return prev_tool, args

        if kind == "topic":
            if not has_mark:
                return None
            topic = self.evolver._extract_topic(t)
            if not topic or topic == t:
                # 兜底：短续问去掉提示词后剩下的部分（「那区块链呢」→「区块链」「换成红烧肉」→「红烧肉」）
                topic = re.sub(r"^(?:那|还有|另外|换成|换到|改查|改问|再查一下|再查|再问一下|再问|再来一个|再来|查一下|查查|看看|介绍一下|说说)", "", t)
                topic = re.sub(r"(?:呢|吗|怎么样|如何|是什么|吧)[？?。.!！]*$", "", topic).strip(" ？?。：:，,、\"'“”「」『』")
            else:
                topic = re.sub(r"^(?:那|还有|另外|换成|换到|改查|改问|再查一下|再查|再问一下|再问|再来一个|再来)", "", topic).strip(" ：:，,、\"'“”「」『』")
            topic = topic.strip(" ？?。.!！")
            if len(topic) < 2 or len(topic) > 30:
                return None
            return prev_tool, {"topic": topic}

        if kind == "app":
            from .evolve import find_app, _clean_app_query
            q = _clean_app_query(t)
            q = re.sub(r"^(?:那|还有|另外|换成|换到|改打开|再打开)", "", q).strip()
            app = find_app(q) if q else None
            if not app:
                return None
            return prev_tool, {"app": q}

        if kind == "url":
            url = self.evolver._extract_url(t)
            if not url or not any(k in t.lower() for k in ("打开", "访问", "浏览", "open", "进入", "那", "呢")):
                return None
            return prev_tool, {"url": url}

        if kind == "currency":
            if not re.search(r"(美元|人民币|欧元|英镑|日元|港币|港元|澳元|加元|usd|cny|eur|gbp|jpy|hkd|aud|cad|元|币|换|兑|\d)", t, re.I):
                return None
            try:
                args = self.evolver.extract_args(prev_tool, t)
            except Exception:
                return None
            return prev_tool, args

        return None

    def _assistant_wrap(self, sid, content, decision) -> Dict[str, Any]:
        msg = self._assistant(sid, content, {"source": decision.get("source"), "intent": decision.get("intent")})
        return {"status": "ok", "session_id": sid, "reply": content, "message": msg, "decision": decision}

    def _fill_defaults(self, tool: str, slots: Dict[str, Any], user_text: str) -> Dict[str, Any]:
        args = dict(slots)
        if tool == "list_dir" and not args.get("path"):
            args["path"] = "~/Desktop" if "桌面" in user_text else "."
        if tool == "echo" and not args.get("text"):
            args["text"] = user_text
        return args

    def _execute_and_reply(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        res = self.tools.execute(ctx["tool"], ctx["args"])
        self.bus.publish("tool_result", {"session_id": ctx["session_id"], "result": res})
        if res.get("ok"):
            # 真实执行成功：把参数实体与 RSI 产物记入会话上下文，供后续指代/续聊使用
            try:
                self.sctx.record_tool_args(ctx["session_id"], ctx["tool"], ctx["args"])
                if ctx["tool"] == "rsi_build":
                    self.sctx.record_artifact(ctx["session_id"], res.get("result"))
            except Exception:
                pass
        reply = self._format_tool_reply(ctx["tool"], ctx["args"], res)
        if ctx.get("prefix"):
            reply = ctx["prefix"] + reply
        decision = dict(ctx["decision"])
        decision["tool_result"] = res
        msg = self.sessions.append(ctx["session_id"], "assistant", reply,
                                   {"source": decision.get("source"), "intent": decision.get("intent"), "tool": ctx["tool"]})
        self.bus.publish("message", {"session_id": ctx["session_id"], "message": msg})
        return {"status": "ok", "session_id": ctx["session_id"], "reply": reply,
                "message": msg, "decision": decision}

    def _after_approval(self, item: Dict[str, Any], approved: bool):
        ctx = item.get("_ctx") or {}
        sid = ctx.get("session_id")
        if not sid:
            return
        if not approved:
            msg = self._assistant(sid, "已拒绝执行 %s。" % item["tool"], {"approval": item["id"], "approved": False})
            self.bus.publish("approval_result", {"session_id": sid, "approval_id": item["id"], "approved": False, "message": msg})
            return
        out = self._execute_and_reply(ctx)
        self.bus.publish("approval_result", {"session_id": sid, "approval_id": item["id"], "approved": True, "reply": out.get("reply")})

    def _format_tool_reply(self, tool: str, args: Dict[str, Any], res: Dict[str, Any]) -> str:
        if not res["ok"]:
            err = res.get("error") or ""
            spec0 = self.tools.get(tool) or {}
            # 已学技能给出的「没找到/没识别到」属于正常业务提示，直接如实回复，不包装成工具故障
            if spec0.get("learned") and err.startswith(("没有找到", "本机没有找到", "本机未找到", "未找到", "没识别到",
                                                        "联网检索已在设置中关闭", "本地资料未找到")):
                return err
            return "工具执行失败（%s）：%s" % (tool, err)
        r = res["result"]
        if tool == "get_time":
            return "现在是 %s（%s）。" % (r["time"], r["weekday"])
        if tool == "calculator":
            return "%s = %s" % (r["expression"], r["value"])
        if tool == "list_dir":
            items = r["items"]
            preview = "、".join(items[:15]) + (" ..." if len(items) > 15 else "")
            return "目录 %s 共 %d 项：%s" % (r["path"], r["count"], preview or "（空）")
        if tool == "read_file":
            body = r["content"]
            if len(body) > 1200:
                body = body[:1200] + "\n...（已截断）"
            return "文件 %s 内容：\n%s" % (r["path"], body)
        if tool == "system_health" or tool == "rsi_state":
            return r["text"]
        if tool == "rsi_build":
            return "RSI 自合成产物已写入 %s，共 %d 个文件：%s" % (
                r["dir"], r["count"], "、".join(os.path.basename(x) for x in r["files"]))
        if tool == "open_artifact":
            nm = args.get("name") or os.path.basename(str(r.get("path") or "产物"))
            return "已打开产物「%s」：%s" % (nm, r.get("path"))
        spec = self.tools.get(tool) or {}
        if spec.get("learned") and isinstance(r, dict) and "text" in r:
            ttl = int(spec.get("cache_ttl") or 0)
            if spec.get("param_kind") in ("expr", "count", "app_choices", "faq"):
                return r["text"]
            if ttl <= 0:
                return r["text"] + "\n[动作类技能：本次为真实执行，不读取结果缓存]"
            if spec.get("param_kind") == "taught_text":
                return r["text"]
            if r.get("cache_hit"):
                foot = "\n[命中结果临时缓存：%.1f 秒前的查询结果，TTL %d 秒内复用；说「刷新」可立即重查]" % (r.get("cache_age", 0), r.get("cache_ttl", ttl))
            else:
                foot = "\n[实时查询完成（%s ms），结果已写入临时缓存，TTL %d 秒]" % (r.get("exec_ms", "?"), r.get("cache_ttl", ttl))
            return r["text"] + foot
        if tool == "echo":
            return r["text"]
        if tool == "system_info":
            return (
                "本机：%s %s | Python %s | CPU %d 核\n"
                "模型：%s，权重 %.2f MB\n"
                "已登记 Agent：%d 个\n"
                "存储：%s"
            ) % (
                r["system"], r["machine"], r["python"], r["cpu_count"],
                r["model"]["type"], r["model"]["weights_bytes"] / 1e6,
                r["agent_count"], r["storage"],
            )
        if tool == "discover_agents":
            return "扫描完成：发现 %d 个本机 Agent 应用，新增登记 %d 个，当前共 %d 个。" % (
                r["scanned"], r["new"], r["total"])
        if tool == "list_agents":
            if not r["agents"]:
                return "还没有登记任何 Agent，输入「扫描本机 agent」开始发现。"
            lines = ["已登记 %d 个：" % r["count"]]
            for a in r["agents"][:30]:
                lines.append("· %s [%s/%s] %s" % (
                    a["name"], a["source"], a["type"], "启用" if a["enabled"] else "停用"))
            return "\n".join(lines)
        if tool == "dispatch_agent":
            d = r.get("dispatch") or {}
            status = {"ok": "执行完成", "launched": "已唤起", "error": "执行失败"}.get(d.get("status"), d.get("status", "未知"))
            out = (d.get("output") or "").strip()
            if len(out) > 1500:
                out = out[:1500] + "\n...（输出已截断）"
            model = d.get("model") or (d.get("params") or {}).get("model")
            if d.get("submitted") and d.get("readback") is False:
                status = "已提交·未自动读回"
            head = "%s %s%s（%s，%s，%s ms）：\n" % (
                "调用失败" if d.get("status") == "error" else "已调用",
                d.get("agent_name", args.get("agent_id", "")),
                (" · 模型 " + str(model)) if model else "",
                status, d.get("run_mode", "?"), d.get("elapsed_ms", 0))
            return head + (out or "（无输出）")
        return r.get("message") or json.dumps(r, ensure_ascii=False)
