"""LocalAgent 终端客户端（与 Web GUI 共享同一本地运行时状态）。

用法：
    /usr/bin/python3 cli.py
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

BASE_URL = os.environ.get("LOCALAGENT_URL", "http://127.0.0.1:8765")


def api(path: str, method: str = "GET", body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        BASE_URL + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.URLError as e:
        print("无法连接本地运行时（%s）。请先运行 run.command 或 /usr/bin/python3 -m runtime.server" % e)
        return None


def print_help():
    print("""
命令：
  /help                 显示帮助
  /info                 运行时与模型信息
  /tools                工具列表
  /agents               已登记的 Agent
  /discover             只读扫描本机 Agent
  /approvals            待审批列表
  /approve <id>         批准审批
  /reject <id>          拒绝审批
  /sessions             会话列表
  /new                  新建会话
  /quit                 退出
其他任意输入直接发送给自训练模型对话/调用工具。
""")


def main():
    info = api("/v1/runtime/info")
    if not info:
        return
    print("LocalAgent %s | 模型 %s (%.2f MB) | 工具 %d 个" % (
        info["version"], info["model"]["type"],
        info["model"]["weights_bytes"] / 1e6, info["tools_count"]))
    print("输入 /help 查看命令。\n")
    sid = None
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        if not text:
            continue
        low = text.lower()
        if low in ("/quit", "/exit"):
            break
        if low == "/help":
            print_help(); continue
        if low == "/info":
            print(json.dumps(api("/v1/runtime/info"), ensure_ascii=False, indent=2)); continue
        if low == "/tools":
            for t in api("/v1/tools")["tools"]:
                print("  %-18s %s%s" % (t["name"], t["description"],
                                         " [需审批]" if t["requires_approval"] else ""))
            continue
        if low == "/agents":
            for a in api("/v1/agents")["agents"]:
                print("  %-28s %s/%s %s" % (a["name"], a["source"], a["type"],
                                             "启用" if a["enabled"] else "停用"))
            continue
        if low == "/discover":
            print(api("/v1/agents/discover", "POST", {})); continue
        if low == "/approvals":
            aps = api("/v1/approvals?status=pending")["approvals"]
            if not aps:
                print("  暂无待审批")
            for a in aps:
                print("  %s | %s %s" % (a["id"], a["tool"], json.dumps(a["args"], ensure_ascii=False)))
            continue
        if low.startswith("/approve ") or low.startswith("/reject "):
            parts = text.split()
            if len(parts) < 2:
                print("  用法: /approve <id> 或 /reject <id>"); continue
            approved = low.startswith("/approve")
            r = api("/v1/approvals/" + urllib.parse.quote(parts[1]) + "/decide", "POST", {"approved": approved})
            print("  ", r); continue
        if low == "/sessions":
            for s in api("/v1/sessions")["sessions"]:
                print("  %s %s %s" % (s["id"], s["title"], s["created_at"]))
            continue
        if low == "/new":
            s = api("/v1/sessions", "POST", {"title": "新会话"})
            sid = s["id"]
            print("  已创建会话", sid); continue
        if low == "/clear":
            print("  提示：发送「清空会话」即可重置当前会话"); continue

        r = api("/v1/chat", "POST", {"message": text, "session_id": sid})
        if not r:
            continue
        sid = r.get("session_id") or sid
        d = r.get("decision") or {}
        if d:
            print("  [模型] intent=%s tool=%s tpl=%s conf=%.2f source=%s" % (
                d.get("intent"), d.get("tool"), d.get("template"),
                d.get("confidence", {}).get("intent", 0), d.get("source")))
        if r.get("status") == "pending_approval":
            ap = r["approval"]
            print("  [待审批 %s] %s" % (ap["id"], ap["message"]))
            print("  输入 /approve %s 或 /reject %s" % (ap["id"], ap["id"]))
        else:
            print("agent> %s" % r.get("reply", ""))
        print()


if __name__ == "__main__":
    main()
