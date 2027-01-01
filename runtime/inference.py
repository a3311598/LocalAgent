"""推理引擎：加载自训练权重，输出意图/工具/模板，并做槽位解析与受控回复生成。

模型本身负责决策（intent / tool / reply template），槽位抽取与模板渲染属于运行时
确定性部分；当模型置信度偏低时启用轻量关键词兜底，并如实标注决策来源。
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

import numpy as np

from train.model import MiniNet
from train.tokenizer import Tokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE, "model")

# 低置信度兜底规则（仅用于模型不确定的情况）
_FALLBACK_RULES = [
    ("get_time", ["几点", "时间", "日期", "几号", "什么时候"]),
    ("calculator", ["算", "计算", "乘以", "除以", "加", "减", "等于", "calculate"]),
    ("list_dir", ["列", "目录", "文件夹", "文件列表", "ls"]),
    ("read_file", ["读", "读取", "文件内容", "read"]),
    ("system_health", ["系统健康", "健康状况", "体检", "健康检查", "健康度", "电脑卡不卡", "cpu占用", "cpu 占用", "内存压力", "swap"]),
    ("system_info", ["系统信息", "运行状态", "运行时", "内存", "磁盘", "环境", "版本"]),
    ("echo", ["重复", "回显", "复述", "echo"]),
    ("discover_agents", ["扫描", "发现", "查找本机", "detect"]),
    ("list_agents", ["agent 列表", "列出 agent", "有哪些 agent", "所有 agent", "list agent"]),
    ("enable_agent", ["启用", "启动", "激活", "打开", "enable"]),
    ("disable_agent", ["停用", "禁用", "关闭", "disable"]),
    ("dispatch_agent", ["派发", "交给", "分配给", "委派", "dispatch", "调用", "执行任务", "跑一下", "让 agent"]),
]
_TEMPLATE_RULES = [
    ("greeting", ["你好", "您好", "嗨", "哈喽", "早上好", "hello", "hi", "在吗"]),
    ("identity", ["你是谁", "名字", "介绍你自己", "什么模型", "怎么训练", "who are you"]),
    ("capability", ["能做什么", "功能", "能力", "支持什么", "工具", "what can you do"]),
    ("thanks", ["谢谢", "感谢", "多谢", "辛苦", "thanks"]),
    ("bye", ["再见", "拜拜", "晚安", "下次聊", "bye"]),
    ("help", ["帮助", "怎么用", "使用说明", "示例", "help", "指令"]),
]

_EXPR_RE = re.compile(r"(?<![a-zA-Z0-9_])([0-9+\-*/%().\s]+)")


def _balance_expr(expr: str) -> str:
    """裁剪不配对的括号与首尾运算符，避免把 '12+8)*3' 直接送去求值。"""
    expr = expr.strip()
    depth = 0
    cut = None
    for i, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                cut = i
                break
    if cut is not None:
        expr = expr[:cut]
    while expr.endswith("("):
        expr = expr[:-1]
    return expr.strip(" +-*/%.")
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\[^\s]+|/[^\s]+|\.{1,2}/[^\s]+|[A-Za-z0-9_.\-]+\.[A-Za-z0-9]+)")
_AGENT_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{1,20}")


class InferenceEngine:
    def __init__(self, model_dir: str = MODEL_DIR):
        wpath = os.path.join(model_dir, "weights.npz")
        vpath = os.path.join(model_dir, "vocab.json")
        if not (os.path.exists(wpath) and os.path.exists(vpath)):
            raise FileNotFoundError("未找到自训练模型权重，请先运行: /usr/bin/python3 train/run_train.py")
        self.tok = Tokenizer.load(vpath)
        self.net, self.idx2label = MiniNet.load(wpath)
        self.net.idx2label = self.idx2label
        self.model_dir = model_dir

    def info(self) -> Dict[str, Any]:
        return {
            "type": "self-trained-specialist-mlp",
            "framework": "pure NumPy (hand-written backprop + Adam)",
            "weights_file": "model/weights.npz",
            "weights_bytes": os.path.getsize(os.path.join(self.model_dir, "weights.npz")),
            "feature_dim": self.tok.dim,
            "vocab_size": len(self.tok.vocab),
            "architecture": "D->64(tanh)->32(tanh)->3 heads(intent/tool/template)",
            "labels": {
                "intent": self.idx2label["intent"],
                "tool": self.idx2label["tool"],
                "template": self.idx2label["template"],
            },
        }

    def predict(self, text: str) -> Dict[str, Any]:
        """返回模型决策与置信度，必要时启用规则兜底。"""
        raw = self.net.predict(self.tok.encode(text))
        intent, ic = raw["intent"]
        tool, tc = raw["tool"]
        template, rc = raw["template"]
        source = "model"
        min_conf = min(ic, tc, rc)

        # 置信度不足时用关键词兜底，并标注来源
        if min_conf < 0.55:
            low = text.lower()
            for t, kws in _FALLBACK_RULES:
                if any(k in low for k in kws):
                    intent = "agent" if t.startswith(("discover", "list_agents", "enable", "disable", "dispatch")) else "tool"
                    if t == "system_health":
                        template = "none"
                    tool = t
                    template = "none"
                    source = "fallback"
                    break
            else:
                for tpl, kws in _TEMPLATE_RULES:
                    if any(k in low for k in kws):
                        intent, tool, template = "chat", "none", tpl
                        source = "fallback"
                        break

        return {
            "intent": intent,
            "tool": tool,
            "template": template,
            "confidence": {"intent": ic, "tool": tc, "template": rc},
            "source": source,
            "raw": {k: {"label": v[0], "score": round(v[1], 4)} for k, v in raw.items()},
        }

    def extract_slots(self, text: str, tool: str, known_agents: Optional[List[Any]] = None) -> Dict[str, Any]:
        """从用户输入中抽取工具参数（确定性解析）。

        known_agents 可为 Agent 记录列表（含 id/name），用于把用户口语中的
        展示名映射到带来源前缀的真实 id（如 openclaw -> agents-md:openclaw）。
        """
        slots: Dict[str, Any] = {}
        low = text.lower()
        records = known_agents or []

        if tool == "calculator":
            # 优先用和已学计算技能同一个解析器：支持数列省略号求和、中文运算词、次方、续算记忆
            done = False
            try:
                from .evolve import _parse_math_text, MathClarify
                try:
                    r = _parse_math_text(text, {})
                    if str(r.get("expr") or "") == "等差数列求和":
                        # 省略号数列之和没有短表达式，交给算术工具会失败；返回空让上层改用已学计算技能/澄清
                        done = False
                    else:
                        slots["expression"] = str(r.get("expr") or "").strip()
                        done = bool(slots["expression"])
                except MathClarify:
                    done = False
                except Exception:
                    done = False
            except Exception:
                done = False
            if not done:
                m = _EXPR_RE.search(text)
                if m:
                    expr = _balance_expr(m.group(1).replace(" ", ""))
                    if any(c.isdigit() for c in expr) and any(c in "+-*/%" for c in expr):
                        slots["expression"] = expr
        elif tool == "list_dir":
            m = _PATH_RE.search(text)
            if m:
                slots["path"] = m.group(0)
            elif "桌面" in text:
                slots["path"] = "~/Desktop"
            elif "当前" in text or "目录" in text:
                slots["path"] = "."
        elif tool == "read_file":
            m = _PATH_RE.search(text)
            if m:
                slots["path"] = m.group(0)
        elif tool == "echo":
            parts = re.split(r"(?:重复一下|重复|回显|复述|echo)\s*", text, maxsplit=1, flags=re.I)
            if len(parts) > 1:
                slots["text"] = parts[1].strip(" 。！，,.")
        elif tool in ("enable_agent", "disable_agent", "dispatch_agent"):
            # 优先按展示名/真实 id 匹配已登记 agent，映射为真实 id
            candidates = []
            for rec in records:
                if isinstance(rec, dict):
                    candidates.append((str(rec.get("name", "")).lower(), rec.get("id")))
                    candidates.append((str(rec.get("id", "")).lower(), rec.get("id")))
                else:
                    k = str(rec).lower()
                    candidates.append((k, k))
            # 长名优先，避免 "openclaw" 抢先匹配 "openclaw:byteplus"
            for key, real_id in sorted(candidates, key=lambda kv: -len(kv[0])):
                if key and re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", low):
                    slots["agent_id"] = real_id
                    break
            if "agent_id" not in slots:
                words = _AGENT_WORD_RE.findall(low)
                skip = {"agent", "to", "for", "the", "please", "help", "enable", "disable",
                        "dispatch", "list", "enable_agent", "disable_agent", "dispatch_agent"}
                for w in words:
                    if w not in skip:
                        slots["agent_id"] = w
                        break
            if tool == "dispatch_agent":
                task = text.strip()
                # 按已识别的 Agent 展示名精确剥离调用前缀，避免误吃 Agent 名首字母
                head = r"^(?:请|帮我|帮忙)?\s*(?:派发任务给|分配给|委派给|交给|调用|让|用)\s*"
                names = [str(rec.get("name", "")) for rec in records
                         if isinstance(rec, dict) and rec.get("id") == slots.get("agent_id")]
                for name in names:
                    if not name:
                        continue
                    m = re.match(
                        head + re.escape(name) + r"\s*(?:帮我|帮忙|去|执行|运行|处理|做|跑一下|跑)?\s*[:：,，]?\s*",
                        task, flags=re.I)
                    if m and m.end() < len(task):
                        rest = task[m.end():].strip(" 。！，,.:：")
                        if len(rest) >= 2:
                            task = rest
                        break
                slots["task"] = task
        return slots

    def render_chat(self, template: str, ctx: Optional[Dict[str, Any]] = None) -> str:
        """受控对话回复生成（模板由自训练模型选出）。"""
        ctx = ctx or {}
        n_agents = ctx.get("agent_count", 0)
        replies = {
            "greeting": "你好，我是本地运行的 Agent。完全离线，模型是自己从零训练的。有什么可以帮你？",
            "identity": (
                "我是一个本地优先的 Agent 运行时 + 自训练专用小模型：\n"
                "· 模型：纯 NumPy 手写前向/反向传播与 Adam，权重 0.41 MB，训练语料 2633 条，全程离线；\n"
                "· 职责：意图识别、工具选择、回复模板决策与本机 Agent 管理；\n"
                "· 不调用任何外部 API，也不依赖本机已有的大模型。"
            ),
            "capability": (
                "我能做这些事：\n"
                "· 对话：问候、自我介绍、能力说明、帮助\n"
                "· 工具：查看时间、算术计算、列目录、读文件、系统健康检查、系统信息、回显\n"
                "· 纯代码自进化（领域不写死，现场学会就记住，重启保留）：\n"
                "  - 计算：任意算式、中文运算词、「1+2+3+...+100」这类省略号等差数列求和，还能接着说「再乘以2」续算；\n"
                "  - 统计：数任意目录里的文件/文件夹数量，如「我桌面有多少个文件？」；\n"
                "  - 桌面动作：打开任意已安装应用（如「打开微信」）、一次打开多个应用（「打开 Safari 和 备忘录」）、打开任意网址；\n"
                "  - 开放域问答/推荐：本地资料与知识缓存优先，本地没有才联网多引擎检索并归纳成摘要与要点，"
                "如「汕头美食有哪些」「红烧肉的做法」「为什么天空是蓝色的」；\n"
                "  - 数据查询：预置天气/空气/汇率骨架，也支持用「教学接口」教任意公开 JSON 接口；\n"
                "  - 文本规则：用示例教任意规则，如「学习「欢迎语」：北京 => 北京欢迎你；上海 => 上海欢迎你」\n"
                "· 不确定就问：信息不全或有歧义时我不会瞎猜，而是列出前 N 个可选项（编号），你回复序号或名字即可继续，"
                "回复「取消」放弃，回复「1和3」多选；例如只说「广东天气」会先问你想看哪个城市。\n"
                "· Agent 管理：扫描发现本机 Agent 应用并直接调用执行（需审批）\n"
                "试试「算一下 1+2+3+...+100」「我桌面有多少个文件」「汕头美食有哪些」「今天深圳天气怎么样」「帮我打开微信」。"
            ),
            "thanks": "不客气，有事随时叫我。",
            "bye": "好的，先到这里，需要时再找我。",
            "help": (
                "常用指令：\n"
                "· 对话：你好 / 你是谁 / 你能做什么\n"
                "· 工具：现在几点了 / 算一下 12*3+5 / 列出当前目录 / 读一下 README.md / 系统信息 / 系统健康检查\n"
                "· 现场学习（学会后重启保留）：\n"
                "  - 计算：算一下 1+2+3+...+100 / 2的10次方 / 25乘以4，之后说「再乘以2」接着上一轮结果续算\n"
                "  - 统计：我桌面有多少个文件？ / 下载文件夹有多少个文件\n"
                "  - 桌面动作：帮我打开微信 / 打开 Safari 和 备忘录 / 打开 https://www.example.com\n"
                "  - 开放域问答：汕头美食有哪些 / 红烧肉的做法 / Python怎么读 / 为什么天空是蓝色的（本地优先，没有才联网）\n"
                "  - 数据查询：今天广东深圳天气怎么样 / 北京空气质量 / 100美元换多少人民币\n"
                "· 不确定就问、列前 N 项让你选：问题不清楚时我会列编号选项（如「广东天气」→ 回复 1=广州、2=深圳…；\n"
                "  「打开 Muse」→ 列相近应用；「算一下 1+3+...+100」→ 问末项怎么取）。回复序号/名字即可继续，「取消」放弃，「1和3」多选；「澄清」可再看一次问题。\n"
                "· 教它新技能：\n"
                "  - 文本规则：学习「欢迎语」：北京 => 北京欢迎你；上海 => 上海欢迎你，之后说「用欢迎语处理 广州」\n"
                "  - 任意接口：教学接口「查快递」：问法 查一下{no}的快递、{no}快递到哪了 | 接口 https://api.example.com/track?no={no} | 字段 data.status\n"
                "· Agent：扫描本机 agent / 列出 agent / 让 OpenClaw 只回复 OK\n"
                "· 系统：清空会话 / 重新开始\n"
                "打开应用/网址这类动作会进入审批队列，点「批准」后真正执行并回传结果。"
            ),
            "smalltalk": "收到。我可以陪你聊几句，也可以帮你查时间、算数、读文件或管理本机 Agent，需要哪个？",
            "unknown": "这个问题超出我当前自训练模型的覆盖范围。我可以做对话、基础工具调用和本机 Agent 管理，输入「帮助」看示例。",
        }
        return replies.get(template, replies["unknown"])
