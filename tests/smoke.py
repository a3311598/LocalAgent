"""LocalAgent 端到端冒烟测试（需先启动本地运行时）。

用法：/usr/bin/python3 tests/smoke.py
可用环境变量 LOCALAGENT_BASE 指向测试实例（默认 http://127.0.0.1:8765）。
注意：用例会真实启动一次「计算器」应用并随后关闭，以验证「现场学习→审批→执行」闭环。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

BASE = os.environ.get("LOCALAGENT_BASE", "http://127.0.0.1:8765")


def wait_for(cond, timeout=6.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.25)
    return cond()


def api(path, method="GET", body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=150) as r:
        return json.loads(r.read().decode("utf-8"))


def clear_pending(sid):
    """清空会话悬挂的待澄清问题，保证下一段用例按全新话题进入（澄清只对紧接的一轮有效）。"""
    for _ in range(3):
        p = (api("/v1/clarify?session_id=" + sid) or {}).get("pending")
        if not p:
            return
        api("/v1/chat", "POST", {"message": "取消", "session_id": sid})


def check(label, cond, detail=""):
    print(("  [OK] " if cond else "  [FAIL] ") + label + (" | " + detail if detail else ""))
    if not cond:
        raise AssertionError(label)


def main():
    print("=== LocalAgent 端到端冒烟测试 ===")
    info = api("/v1/runtime/info")
    check("运行时信息", info["name"] == "LocalAgent" and info["external_api"] is False,
          "model=%s tools=%d" % (info["model"]["type"], info["tools_count"]))
    with urllib.request.urlopen(BASE + "/", timeout=10) as r:
        check("Web UI 可访问", r.status == 200 and b"LocalAgent" in r.read())

    tools = api("/v1/tools")["tools"]
    check("工具注册表", len(tools) >= 12, "%d 个工具" % len(tools))
    settings_now = api("/v1/settings")
    check("自进化开关设置存在", "auto_learn_skills" in settings_now)

    sess = api("/v1/sessions", "POST", {"title": "冒烟测试"})["id"]
    cases = [
        ("你好", "greeting", "你好"),
        ("你是谁", "identity", "自训练"),
        ("你有什么功能", "capability", "对话"),
        ("现在几点了", "get_time", "现在是"),
        ("算一下 12*3+5", "*", " 41"),  # 现场学会 skill_math_expr 后由它算（【计算】12×3+5 = 41），未学会前走内置 calculator（= 41）
        ("系统信息", "system_info", "模型"),
        ("查一下系统健康状况", "system_health", "系统体检结论"),
        ("回显 测试内容", "echo", "测试内容"),
        ("读一下 README.md", "read_file", "LocalAgent"),
        ("列出当前目录", "list_dir", "共"),
    ]
    for text, expect_tool, expect_reply in cases:
        r = api("/v1/chat", "POST", {"message": text, "session_id": sess})
        d = r.get("decision") or {}
        is_chat = expect_tool in ("greeting", "identity", "capability")
        got = d.get("template") if is_chat else d.get("tool")
        if expect_tool == "*":
            ok = got in ("calculator", "skill_math_expr") and expect_reply in (r.get("reply") or "").replace("= ", " ")
        else:
            ok = (got == expect_tool) and (expect_reply in (r.get("reply") or ""))
        check("对话/工具: %s" % text, ok, "intent=%s tool=%s tpl=%s src=%s" % (
            d.get("intent"), d.get("tool"), d.get("template"), d.get("source")))

    disc = api("/v1/agents/discover", "POST", {})
    check("本机 Agent 只读发现", disc["scanned"] > 0, "发现 %d 个，新增 %d" % (disc["scanned"], disc["new"]))
    agents = api("/v1/agents")["agents"]
    check("Agent 列表", len(agents) > 0, "%d 个" % len(agents))
    r = api("/v1/chat", "POST", {"message": "列出 agent", "session_id": sess})
    check("列出 agent 工具", "已登记" in (r.get("reply") or ""))

    # 审批流程：启用 -> 批准；停用 -> 拒绝（显式关闭自动审批以保证用例确定性，结束后恢复原设置）
    s_pre = api("/v1/settings")
    api("/v1/settings", "POST", {"auto_approve": False})
    aid = agents[0]["id"]
    r = api("/v1/chat", "POST", {"message": "启用 agent " + agents[0]["name"], "session_id": sess})
    check("敏感操作挂起审批", r["status"] == "pending_approval", "approval=%s" % r.get("approval", {}).get("id"))
    ap_id = r["approval"]["id"]
    dec = api("/v1/approvals/" + ap_id + "/decide", "POST", {"approved": True})
    check("批准审批（非阻塞返回）", dec["status"] == "approved")
    ok = wait_for(lambda: any("已在本运行时启用" in (m.get("content") or "")
                              for m in api("/v1/sessions/" + sess + "/messages")["messages"]))
    check("批准后异步写入回复", ok)

    r = api("/v1/chat", "POST", {"message": "停用 agent " + agents[0]["name"], "session_id": sess})
    check("第二次挂起审批", r["status"] == "pending_approval")
    dec = api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": False})
    check("拒绝审批", dec["status"] == "rejected")
    ok = wait_for(lambda: any("已拒绝执行" in (m.get("content") or "")
                              for m in api("/v1/sessions/" + sess + "/messages")["messages"]))
    check("拒绝后异步写入回复", ok)

    # 设置与自动审批（用普通只读工具验证，不触碰外部应用）
    s0 = api("/v1/settings")
    check("设置接口读取", "auto_approve" in s0 and "default_timeout" in s0)
    api("/v1/settings", "POST", {"auto_approve": True, "auto_approve_tools": True, "auto_approve_agents": False})
    try:
        r = api("/v1/chat", "POST", {"message": "启用 agent " + agents[0]["name"], "session_id": sess})
        check("自动审批命中普通工具", r["status"] == "auto_approved", r["status"])
        ok = wait_for(lambda: any("已在本运行时启用" in (m.get("content") or "")
                                  for m in api("/v1/sessions/" + sess + "/messages")["messages"][-3:]))
        check("自动审批后台执行完成", ok)
    finally:
        api("/v1/settings", "POST", s0)
    check("自动审批恢复默认设置", api("/v1/settings")["auto_approve"] == s0["auto_approve"])

    # 调用其它 Agent：对话入口挂起审批，拒绝以免在测试中真的唤起/执行外部应用
    r = api("/v1/chat", "POST", {"message": "派发任务给 " + agents[0]["name"] + " 帮我检查", "session_id": sess})
    check("调用 Agent 挂起审批", r["status"] == "pending_approval", "tool=%s" % (r.get("approval") or {}).get("tool"))
    api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": False})

    # 模型与参数配置（只读）
    cfg = api("/v1/agents/hermes/config")
    check("Agent 模型配置读取", len(cfg["models"]) > 0 and cfg["default_model"],
          "hermes %d 个模型，默认 %s" % (len(cfg["models"]), cfg["default_model"]))
    cfg_oc = api("/v1/agents/openclaw/config")
    check("OpenClaw 模型配置读取", len(cfg_oc["models"]) > 0 and cfg_oc["default_model"],
          "openclaw %d 个模型" % len(cfg_oc["models"]))

    # 对话框直接调用入口（带模型参数）
    r = api("/v1/agents/hermes/run", "POST",
            {"task": "只回复 OK", "params": {"model": cfg["default_model"], "timeout": 60}, "session_id": sess})
    check("对话框调用入口挂起审批", r["status"] == "pending_approval"
          and r["approval"]["args"]["agent_id"] == "hermes"
          and r["approval"]["args"]["params"].get("model") == cfg["default_model"],
          "含用户消息=%s" % bool(r.get("user_message")))
    api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": False})
    ok = wait_for(lambda: any("已拒绝执行" in (m.get("content") or "")
                              for m in api("/v1/sessions/" + sess + "/messages")["messages"]))
    check("拒绝调用后异步写入回复", ok)
    api("/v1/settings", "POST", {"auto_approve": s_pre["auto_approve"], "auto_approve_agents": s_pre["auto_approve_agents"]})

    # 超时默认值不能被误钳成 10 秒；仅唤起/执行能力标识分离
    agents_after = api("/v1/agents")["agents"]
    oc = next((a for a in agents_after if a["id"] == "openclaw"), None)
    if oc:
        check("OpenClaw 可执行且超时未受空值钳制", oc["can_execute"] is True and oc["can_launch"] is True)
    wb_ai = next((a for a in agents_after if a["id"] == "workbuddy_ai"), None)
    if wb_ai:
        check("WorkBuddy AI 独立识别", wb_ai["name"] == "WorkBuddy AI" and wb_ai["can_execute"] is False)

    # SSE ready 事件
    with urllib.request.urlopen(BASE + "/v1/events", timeout=5) as r:
        first = r.readline().decode("utf-8")
    check("SSE 事件流", first.startswith("event: ready"), first.strip())

    # ---------- 任意领域现场学习：城市参数不静默回退 ----------
    r = api("/v1/chat", "POST", {"message": "今天广东深圳天气怎么样？", "session_id": sess})
    check("省份+城市组合词解析为深圳（不再静默答北京）",
          "【深圳天气】" in (r.get("reply") or "") and "【北京天气】" not in (r.get("reply") or ""),
          (r.get("reply") or "").splitlines()[0] if r.get("reply") else "")
    r = api("/v1/chat", "POST", {"message": "广东天气怎么样", "session_id": sess})
    check("只说省名时不硬猜省会：先列前 N 个城市让用户选",
          "需要你确认一下" in (r.get("reply") or "") and "广东" in (r.get("reply") or "")
          and "可选：" in (r.get("reply") or "") and "1. 广州" in (r.get("reply") or "")
          and "2. 深圳" in (r.get("reply") or "") and (r.get("decision") or {}).get("source") == "clarify",
          "src=%s | %s" % ((r.get("decision") or {}).get("source"), (r.get("reply") or "").splitlines()[:2]))
    pend = (api("/v1/clarify?session_id=" + sess) or {}).get("pending") or {}
    check("待澄清问题可查询（/v1/clarify）", pend.get("bind_kind") == "city" and len(pend.get("options") or []) >= 3,
          "bind_kind=%s n_opts=%d" % (pend.get("bind_kind"), len(pend.get("options") or [])))
    r = api("/v1/chat", "POST", {"message": "1", "session_id": sess})
    check("回复序号后按所选城市真实查询",
          "【广州天气】" in (r.get("reply") or "") and (r.get("decision") or {}).get("source") == "clarify",
          (r.get("reply") or "").splitlines()[0] if r.get("reply") else "")
    check("回复后待澄清问题已清除", (api("/v1/clarify?session_id=" + sess) or {}).get("pending") is None)
    r = api("/v1/chat", "POST", {"message": "广东天气怎么样", "session_id": sess})
    check("再次询问同一省份重新列选项", "需要你确认一下" in (r.get("reply") or ""))
    r = api("/v1/chat", "POST", {"message": "取消", "session_id": sess})
    check("回复「取消」放弃操作", "已取消本次操作" in (r.get("reply") or ""), (r.get("reply") or "")[:30])

    # ---------- 基于对话内容学习：本地优先，本地走不通才联网；结果与知识持久化缓存 ----------
    ldirs = os.environ.get("LOCALAGENT_LOCAL_DIRS", "")
    if ldirs:
        r = api("/v1/chat", "POST", {"message": "量子计算是什么", "session_id": sess})
        check("本地优先：本地资料命中时不联网",
              "本地优先" in (r.get("reply") or "") and "量子计算" in (r.get("reply") or "")
              and (r.get("decision") or {}).get("source") == "local_first",
              (r.get("reply") or "").splitlines()[0] if r.get("reply") else "")
    r = api("/v1/chat", "POST", {"message": "人工智能是什么", "session_id": sess})
    rep = r.get("reply") or ""
    res = rep[rep.index("【人工智能】"):] if "【人工智能】" in rep else ""
    body = res.split("来源：")[0]
    check("开放域知识：现场学会联网检索并归纳为最佳结果摘要（不堆原始列表）",
          bool(res) and "来源：" in res and "已归纳为最佳结果摘要" in res
          and "链接：" not in rep and "http" not in body and len(res.splitlines()) <= 6 and "人工（" not in rep,
          "tool=%s src=%s result_lines=%d" % ((r.get("decision") or {}).get("tool"),
                                              (r.get("decision") or {}).get("source"), len(res.splitlines())))
    r = api("/v1/chat", "POST", {"message": "人工智能是什么", "session_id": sess})
    check("知识结果持久化缓存：TTL 内再问不联网",
          "命中结果临时缓存" in (r.get("reply") or "") and "【人工智能】" in (r.get("reply") or ""),
          (r.get("reply") or "").splitlines()[-1] if r.get("reply") else "")
    r = api("/v1/chat", "POST", {"message": "那区块链呢", "session_id": sess})
    check("对话续问：沿用已学知识技能查新主题并给出摘要",
          "【区块链】" in (r.get("reply") or "") and "来源：" in (r.get("reply") or ""),
          "tool=%s src=%s" % ((r.get("decision") or {}).get("tool"), (r.get("decision") or {}).get("source")))
    r = api("/v1/chat", "POST", {"message": "深圳天气怎么样", "session_id": sess})
    check("天气首问", "【深圳天气】" in (r.get("reply") or ""), (r.get("decision") or {}).get("source"))
    r = api("/v1/chat", "POST", {"message": "北京呢", "session_id": sess})
    check("对话续问：沿用上一轮天气技能换城市",
          "【北京天气】" in (r.get("reply") or "") and (r.get("decision") or {}).get("source") == "context",
          "tool=%s src=%s" % ((r.get("decision") or {}).get("tool"), (r.get("decision") or {}).get("source")))
    r = api("/v1/chat", "POST", {"message": "它现在怎么样", "session_id": sess})
    check("指代消解：「它」按上文解析为北京并沿用天气技能",
          "【北京天气】" in (r.get("reply") or ""),
          "src=%s | %s" % ((r.get("decision") or {}).get("source"), (r.get("reply") or "").splitlines()[0] if r.get("reply") else ""))

    # ---------- 幻觉抑制：canned 模板答不了的真实问题，如实承认而不是答非所问 ----------
    settings_bak = api("/v1/settings")
    api("/v1/settings", "POST", {"web_search_enabled": False, "auto_learn_skills": False})
    sess2 = api("/v1/sessions", "POST", {"title": "冒烟-幻觉抑制"})["id"]
    r = api("/v1/chat", "POST", {"message": "紫色的量子猫为什么喜欢星期八", "session_id": sess2})
    check("幻觉抑制：模型没学过的问题如实承认答不准（source=honest）",
          "答不准" in (r.get("reply") or "") and "不想编造答案" in (r.get("reply") or "")
          and (r.get("decision") or {}).get("source") == "honest",
          "src=%s | %s" % ((r.get("decision") or {}).get("source"), (r.get("reply") or "").splitlines()[0] if r.get("reply") else ""))
    r = api("/v1/chat", "POST", {"message": "你好", "session_id": sess2})
    check("寒暄不受护栏影响：正常模板回复",
          "你好" in (r.get("reply") or "") and (r.get("decision") or {}).get("source") != "honest",
          (r.get("reply") or "")[:40])
    api("/v1/settings", "POST", {"web_search_enabled": settings_bak.get("web_search_enabled"),
                                 "auto_learn_skills": settings_bak.get("auto_learn_skills")})

    # ---------- 上下文产物续聊：生成 → 问进度 → 说「打开一下游戏」直接打开产物 ----------
    sess3 = api("/v1/sessions", "POST", {"title": "冒烟-产物续聊"})["id"]
    r = api("/v1/chat", "POST", {"message": "不要一直问我，直接帮我生成一个贪吃蛇网页小游戏", "session_id": sess3})
    check("「不要问我」生效：RSI 跳过逐项追问直接进入审批",
          r.get("status") in ("pending_approval", "auto_approved")
          and (r.get("decision") or {}).get("source") == "rsi",
          "status=%s src=%s" % (r.get("status"), (r.get("decision") or {}).get("source")))
    if r.get("approval"):
        api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": True})
        time.sleep(1.5)
    r = api("/v1/chat", "POST", {"message": "好了没有", "session_id": sess3})
    check("产物进度续聊：「好了没有」汇报刚生成的产物而非乱猜",
          "已经生成好了" in (r.get("reply") or "") and "贪吃蛇" in (r.get("reply") or ""),
          (r.get("reply") or "").splitlines()[0] if r.get("reply") else "")
    r = api("/v1/chat", "POST", {"message": "好了没有，好了打开一下游戏", "session_id": sess3})
    check("产物打开续聊：「打开一下游戏」直接命中产物文件（不再扫 /Applications）",
          r.get("status") in ("pending_approval", "auto_approved")
          and (r.get("decision") or {}).get("tool") == "open_artifact"
          and (r.get("decision") or {}).get("source") == "context_artifact",
          "status=%s tool=%s" % (r.get("status"), (r.get("decision") or {}).get("tool")))
    if r.get("approval"):
        api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": False})


    # ---------- 新技能族：计算（含等差数列/续算/残缺算式澄清）、目录统计、开放域问答与解释 ----------
    r = api("/v1/chat", "POST", {"message": "算一下 1+2+3+...+100", "session_id": sess})
    rep = r.get("reply") or ""
    check("新技能·计算：现场自学等差数列求和（不再只认简单算式）",
          "【计算】" in rep and "5050" in rep and (r.get("decision") or {}).get("tool") in ("skill_math_expr", "calculator"),
          "tool=%s src=%s | %s" % ((r.get("decision") or {}).get("tool"), (r.get("decision") or {}).get("source"), rep[:60]))
    check("新技能已注册：skill_math_expr", "skill_math_expr" in {t["name"] for t in api("/v1/tools")["tools"]})
    r = api("/v1/chat", "POST", {"message": "那 1+3+...+100 呢", "session_id": sess})
    check("计算：末项与数列规律对不上时不硬算，先说明并给选项",
          "需要你确认一下" in (r.get("reply") or "") and "末项 100 与前面的规律" in (r.get("reply") or "")
          and "可选：" in (r.get("reply") or ""),
          (r.get("reply") or "").splitlines()[1] if r.get("reply") else "")
    r = api("/v1/chat", "POST", {"message": "1", "session_id": sess})
    check("计算：选「按公差落到最大项」后真实求和（1+3+…+99 = 2500）",
          "= 2500" in (r.get("reply") or ""), (r.get("reply") or "")[:60])
    r = api("/v1/chat", "POST", {"message": "算一下 12+", "session_id": sess})
    check("计算：残缺算式先问清楚后面是什么数",
          "需要你确认一下" in (r.get("reply") or "") and "算式没写完整" in (r.get("reply") or ""),
          (r.get("reply") or "").splitlines()[1] if r.get("reply") else "")
    r = api("/v1/chat", "POST", {"message": "100", "session_id": sess})
    check("计算：回复补充的数后拼回原算式求值（12+100 = 112）", "= 112" in (r.get("reply") or ""), (r.get("reply") or "")[:60])
    r = api("/v1/chat", "POST", {"message": "再乘以2", "session_id": sess})
    check("计算：接着上一轮结果续算（112×2 = 224）", "= 224" in (r.get("reply") or ""), (r.get("reply") or "")[:60])

    r = api("/v1/chat", "POST", {"message": "我桌面有多少个文件？", "session_id": sess})
    rep = r.get("reply") or ""
    check("新技能·统计：现场自学统计桌面文件数并如实给出数量",
          "统计】" in rep and ("个文件" in rep or "文件 " in rep) and "只读统计" in rep
          and (r.get("decision") or {}).get("tool") == "skill_count_dir",
          "tool=%s src=%s | %s" % ((r.get("decision") or {}).get("tool"), (r.get("decision") or {}).get("source"), rep.splitlines()[0] if rep else ""))

    r = api("/v1/chat", "POST", {"message": "汕头美食有哪些？", "session_id": sess})
    rep = r.get("reply") or ""
    check("新技能·开放域问答：现场自学并归纳为带来源的摘要",
          "【汕头美食有哪些】" in rep and "来源：" in rep and "已归纳为摘要与要点" in rep
          and (r.get("decision") or {}).get("tool") == "skill_kb_qa",
          "tool=%s src=%s | %s" % ((r.get("decision") or {}).get("tool"), (r.get("decision") or {}).get("source"), rep.splitlines()[0] if rep else ""))
    r = api("/v1/chat", "POST", {"message": "红烧肉的做法", "session_id": sess})
    rep = r.get("reply") or ""
    check("开放域问答：换一个生活类问题仍命中已学技能（本地优先/结果缓存）并给出来源",
          "【红烧肉的做法】" in rep and "来源：" in rep and (r.get("decision") or {}).get("tool") == "skill_kb_qa",
          "src=%s | %s" % ((r.get("decision") or {}).get("source"), rep.splitlines()[0] if rep else ""))
    r = api("/v1/chat", "POST", {"message": "为什么天空是蓝色的", "session_id": sess})
    rep = r.get("reply") or ""
    check("新技能·解释类问答：现场自学并归纳摘要",
          "【为什么天空是蓝色的】" in rep and "来源：" in rep
          and (r.get("decision") or {}).get("tool") == "skill_web_explain",
          "tool=%s src=%s | %s" % ((r.get("decision") or {}).get("tool"), (r.get("decision") or {}).get("source"), rep.splitlines()[0] if rep else ""))

    # ---------- 现场学习：打开任意已安装应用（学习 → 审批 → 真实执行） ----------
    clear_pending(sess)
    s_pre = api("/v1/settings")
    api("/v1/settings", "POST", {"auto_approve": False})
    had_open_app = "skill_open_app" in {t["name"] for t in api("/v1/tools")["tools"]}
    calc_was_running = subprocess.run(["pgrep", "-x", "Calculator"], capture_output=True).returncode == 0
    try:
        r = api("/v1/chat", "POST", {"message": "帮我打开计算器", "session_id": sess})
        check("打开应用现场学习并挂起审批",
              r.get("status") == "pending_approval"
              and (r.get("approval") or {}).get("tool") == "skill_open_app"
              and (r.get("approval") or {}).get("args", {}).get("app") == "计算器",
              "status=%s tool=%s args=%s | %s" % (r.get("status"), (r.get("approval") or {}).get("tool"),
                                                  (r.get("approval") or {}).get("args"), (r.get("reply") or "")[:80]))
        if not had_open_app:
            ok = wait_for(lambda: any("已现场" in (m.get("content") or "") or "完成「纯代码自进化」学习" in (m.get("content") or "")
                                      for m in api("/v1/sessions/" + sess + "/messages")["messages"][-3:]))
            check("学习摘要即时可见", ok)
        ap_id = r["approval"]["id"]
        t0 = time.time()
        dec = api("/v1/approvals/" + ap_id + "/decide", "POST", {"approved": True})
        check("批准非阻塞返回", dec["status"] == "approved" and (time.time() - t0) < 1.0)
        ok = wait_for(lambda: any("已打开应用「Calculator」" in (m.get("content") or "")
                                  for m in api("/v1/sessions/" + sess + "/messages")["messages"][-3:]))
        check("批准后真实打开计算器", ok)
        ok = wait_for(lambda: subprocess.run(["pgrep", "-x", "Calculator"], capture_output=True).returncode == 0, timeout=5)
        check("系统进程中出现 Calculator", ok)
    finally:
        api("/v1/settings", "POST", s_pre)
        if not calc_was_running:
            subprocess.run(["pkill", "-x", "Calculator"], capture_output=True)

    # 清掉可能残留的待澄清状态，保证下面按全新话题进入应用候选流程
    clear_pending(sess)
    r = api("/v1/chat", "POST", {"message": "帮我打开陌陌", "session_id": sess})
    rep = r.get("reply") or ""
    check("没装的应用不硬猜也不误读文件：说明没找到并列出前 N 个已装应用供选择",
          "没有找到应用「陌陌」" in rep and "可选：" in rep and "1. " in rep and "read_file" not in json.dumps(r.get("decision") or {}),
          "tool=%s src=%s | %s" % ((r.get("decision") or {}).get("tool"), (r.get("decision") or {}).get("source"), rep.splitlines()[1] if len(rep.splitlines()) > 1 else rep[:60]))
    r = api("/v1/chat", "POST", {"message": "取消", "session_id": sess})
    check("应用候选：回复取消结束本次操作", "已取消本次操作" in (r.get("reply") or ""),
          "tool=%s src=%s | %s" % ((r.get("decision") or {}).get("tool"), (r.get("decision") or {}).get("source"), (r.get("reply") or "")[:160]))
    r = api("/v1/chat", "POST", {"message": "打开 Calc", "session_id": sess})
    rep = r.get("reply") or ""
    if "需要你确认一下" in rep and "Calculator" in rep:
        check("模糊应用名：先列前 N 个候选让用户确认而不是直接启动",
              (r.get("decision") or {}).get("source") == "clarify" and "可选：" in rep,
              rep.splitlines()[1] if len(rep.splitlines()) > 1 else rep[:60])
        api("/v1/chat", "POST", {"message": "取消", "session_id": sess})
    r = api("/v1/chat", "POST", {"message": "打开 config.json", "session_id": sess})
    check("文件请求仍走 read_file 不被应用技能抢占", (r.get("decision") or {}).get("tool") == "read_file")

    # ---------- 现场学习：动作类技能匹配最佳动作——只读查找本机文件 ----------
    clear_pending(sess)
    r = api("/v1/chat", "POST", {"message": "帮我找一下 README.md 文件", "session_id": sess})
    rep = r.get("reply") or ""
    if (r.get("decision") or {}).get("source") == "clarify":
        # 本机存在多个同名 README.md 时先列候选，回复 1 应精确返回所选文件
        r = api("/v1/chat", "POST", {"message": "1", "session_id": sess})
        rep = r.get("reply") or ""
    check("查找文件：现场学会只读查找动作并给出最佳匹配",
          "最佳匹配：README.md" in rep and "只读查找" in rep and "/README.md" in rep
          and (r.get("decision") or {}).get("tool") == "skill_find_file",
          "tool=%s src=%s | %s" % ((r.get("decision") or {}).get("tool"), (r.get("decision") or {}).get("source"), rep[:120].replace("\n", " / ")))
    r = api("/v1/chat", "POST", {"message": "run.command 文件在哪", "session_id": sess})
    rep = r.get("reply") or ""
    if (r.get("decision") or {}).get("source") == "clarify":
        r = api("/v1/chat", "POST", {"message": "1", "session_id": sess})
        rep = r.get("reply") or ""
    check("查找文件：换文件名仍匹配到最佳文件（参数未写死）",
          "最佳匹配：run.command" in rep and "/run.command" in rep,
          rep[:120].replace("\n", " / "))
    r = api("/v1/chat", "POST", {"message": "帮我找一下 zzqxyz999 文件", "session_id": sess})
    check("查找文件：不存在的文件如实说明没找到（不包装成工具失败）",
          "没有找到" in (r.get("reply") or "") and "工具执行失败" not in (r.get("reply") or ""),
          (r.get("reply") or "")[:60])
    r = api("/v1/chat", "POST", {"message": "读一下 README.md", "session_id": sess})
    check("查找文件技能不抢占读取文件动作", (r.get("decision") or {}).get("tool") == "read_file"
          and "LocalAgent" in (r.get("reply") or ""))

    # ---------- 现场示教：任意文本规则（示例归纳） ----------
    # 技能名带时间后缀：示教技能会沉淀落盘，固定名会导致重复运行测试时「已存在同名技能」
    clear_pending(sess)
    tname = "欢迎语%d" % int(time.time() % 100000)
    r = api("/v1/chat", "POST", {"message": "学习「%s」：北京 => 北京欢迎你；上海 => 上海欢迎你" % tname,
                                 "session_id": sess})
    check("示例示教学会文本模板",
          "已现场学会文本模板技能" in (r.get("reply") or "") and "按模板泛化" in (r.get("reply") or ""),
          (r.get("decision") or {}).get("source"))
    r = api("/v1/chat", "POST", {"message": "用%s处理广州" % tname, "session_id": sess})
    check("未见输入按学到的模板泛化", "广州欢迎你" in (r.get("reply") or ""), (r.get("reply") or "")[:40])

    # ---------- 现场示教：任意公开 JSON 接口 ----------
    clear_pending(sess)
    iname = "查回声%d" % int(time.time() % 100000)
    r = api("/v1/chat", "POST",
            {"message": "教学接口「%s」：问法 查一下{q}的回声 | 接口 https://httpbin.org/get?q={q} | 字段 args.q"
                        % iname,
             "session_id": sess})
    check("接口教学学会任意 HTTP JSON 技能", "已现场学会数据接口技能" in (r.get("reply") or ""), (r.get("reply") or "")[:50])
    r = api("/v1/chat", "POST", {"message": "查一下hello123的回声", "session_id": sess})
    check("接口技能按学过的问法抽取参数并真实请求",
          "hello123" in (r.get("reply") or "") and "工具执行失败" not in (r.get("reply") or ""),
          (r.get("reply") or "")[:80])

    # ---------- 打开网址：仅域名不含路径时先确认，再挂起审批，拒绝以免测试时弹出浏览器 ----------
    clear_pending(sess)
    r = api("/v1/chat", "POST", {"message": "打开 https://example.com", "session_id": sess})
    rep = r.get("reply") or ""
    if "需要你确认一下" in rep and "要打开的是 https://example.com 吗" in rep:
        check("打开网址：只给了域名时先确认打开哪一个", (r.get("decision") or {}).get("source") == "clarify"
              and "是，打开 https://example.com" in rep, rep.splitlines()[1] if len(rep.splitlines()) > 1 else "")
        r = api("/v1/chat", "POST", {"message": "1", "session_id": sess})
    elif "需要你确认一下" in rep:
        check("打开网址：澄清问题格式正确", "可选：" in rep and "取消" in rep, rep[:60])
        r = api("/v1/chat", "POST", {"message": "1", "session_id": sess})
    check("打开网址现场学习并挂起审批",
          r.get("status") == "pending_approval" and (r.get("approval") or {}).get("tool") == "skill_open_url",
          "status=%s args=%s | %s" % (r.get("status"), (r.get("approval") or {}).get("args"), (r.get("reply") or "")[:60]))
    if r.get("approval"):
        api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": False})

    # ---------- 澄清状态随会话管理清理 ----------
    s_tmp = api("/v1/sessions", "POST", {"title": "澄清清理测试"})["id"]
    r = api("/v1/chat", "POST", {"message": "广东天气怎么样", "session_id": s_tmp})
    check("临时会话里出现待澄清问题", "需要你确认一下" in (r.get("reply") or "")
          and (api("/v1/clarify?session_id=" + s_tmp) or {}).get("pending") is not None)
    check("待澄清问题只属于该会话（其它会话查不到）", (api("/v1/clarify?session_id=" + sess) or {}).get("pending") is None)
    api("/v1/sessions/" + s_tmp + "/clear", "POST", {})
    check("清空上下文同时清掉待澄清问题", (api("/v1/clarify?session_id=" + s_tmp) or {}).get("pending") is None)
    r = api("/v1/chat", "POST", {"message": "1", "session_id": s_tmp})
    check("清空后回复旧序号不会误触发旧操作", "【广州天气】" not in (r.get("reply") or ""), (r.get("reply") or "")[:40])
    api("/v1/sessions/" + s_tmp, "DELETE")
    # 主测试会话里若残留待澄清问题，顺手取消，避免影响后面的用例
    if (api("/v1/clarify?session_id=" + sess) or {}).get("pending") is not None:
        api("/v1/chat", "POST", {"message": "取消", "session_id": sess})

    # ---------- 新增工具标签后旧工具不退化 ----------
    clear_pending(sess)
    tools_now = api("/v1/tools")["tools"]
    names = {t["name"] for t in tools_now}
    check("学习后新技能已注册",
          {"skill_open_app", "skill_text_1", "skill_http_1", "skill_web_search", "skill_find_file",
           "skill_math_expr", "skill_count_dir", "skill_kb_qa", "skill_web_explain"} <= names,
          "%d 个工具；缺：%s" % (len(names), sorted({"skill_open_app", "skill_text_1", "skill_http_1", "skill_web_search", "skill_find_file",
                                                     "skill_math_expr", "skill_count_dir", "skill_kb_qa", "skill_web_explain"} - names)))
    r = api("/v1/chat", "POST", {"message": "算一下 12*3+5", "session_id": sess})
    check("增量训练后旧工具仍正确", "= 41" in (r.get("reply") or ""), (r.get("decision") or {}).get("tool"))

    # ---------- 会话管理：压缩上下文 / 清空上下文 / 删除会话 ----------
    clear_pending(sess)
    s2 = api("/v1/sessions", "POST", {"title": "会话管理测试"})["id"]
    api("/v1/chat", "POST", {"message": "算一下 2+2", "session_id": s2})
    api("/v1/chat", "POST", {"message": "现在几点了", "session_id": s2})
    msgs = api("/v1/sessions/" + s2 + "/messages")["messages"]
    check("新会话写入消息", len(msgs) >= 4, "%d 条" % len(msgs))

    r = api("/v1/chat", "POST", {"message": "压缩上下文", "session_id": s2})
    msgs = api("/v1/sessions/" + s2 + "/messages")["messages"]
    meta = (msgs[0].get("meta") or {}) if msgs else {}
    check("压缩上下文：多条消息归纳为一条摘要",
          len(msgs) == 1 and meta.get("compressed") is True and "【上下文已压缩】" in (msgs[0].get("content") or "")
          and (r.get("decision") or {}).get("source") == "compress",
          "messages=%d meta=%s" % (len(msgs), meta.get("source")))
    r = api("/v1/chat", "POST", {"message": "算一下 6*7", "session_id": s2})
    check("压缩后仍可继续正常对话", "= 42" in (r.get("reply") or ""), (r.get("decision") or {}).get("tool"))

    r = api("/v1/chat", "POST", {"message": "清空上下文", "session_id": s2})
    msgs = api("/v1/sessions/" + s2 + "/messages")["messages"]
    check("清空上下文：当前会话消息归零",
          len(msgs) == 0 and "已清空" in (r.get("reply") or ""), "messages=%d" % len(msgs))
    r = api("/v1/chat", "POST", {"message": "压缩上下文", "session_id": s2})
    check("空上下文压缩给出明确提示", "没有可压缩" in (r.get("reply") or ""), (r.get("reply") or "")[:30])

    r = api("/v1/chat", "POST", {"message": "算一下 1+1", "session_id": s2})
    r = api("/v1/sessions/" + s2 + "/compress", "POST", {})
    check("压缩接口直接调用", r.get("status") == "compressed" and "【上下文已压缩】" in (r.get("summary") or ""),
          "压缩后消息数=%d" % len(api("/v1/sessions/" + s2 + "/messages")["messages"]))
    r = api("/v1/sessions/" + s2 + "/clear", "POST", {})
    check("清空接口直接调用", len(api("/v1/sessions/" + s2 + "/messages")["messages"]) == 0)
    r = api("/v1/sessions/" + s2, "DELETE")
    check("删除会话接口", r.get("deleted") is True)
    gone = False
    try:
        api("/v1/sessions/" + s2 + "/messages")
    except Exception as e:
        gone = "404" in str(e) or getattr(e, "code", None) == 404
    check("删除后会话不可再访问", gone and all(s["id"] != s2 for s in api("/v1/sessions")["sessions"]))
    check("删除不影响其它会话", any(s["id"] == sess for s in api("/v1/sessions")["sessions"]))

    print("\n全部通过。")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n测试失败:", e, file=sys.stderr)
        sys.exit(1)
