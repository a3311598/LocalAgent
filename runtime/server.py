"""LocalAgent 本地 HTTP/SSE 运行时（唯一权威状态源）。

GUI 与 CLI 只是同一运行时的前端，共享会话、模型、工具、
审批与后台任务。仅监听 127.0.0.1，不对外暴露。
"""
from __future__ import annotations

import json
import os
import sys
import time
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from . import agent_config  # noqa: E402
from .agents import AgentRegistry  # noqa: E402
from .inference import InferenceEngine  # noqa: E402
from .evolve import EVO_LOG, HEALTH_TRAIN_TEMPLATES, SkillEvolver, public_pending  # noqa: E402
from .loop import AgentLoop  # noqa: E402
from .rsi import RecursiveSelfImprover  # noqa: E402
from .sessions import SessionStore  # noqa: E402
from .settings import Settings  # noqa: E402
from .tools import ToolRegistry  # noqa: E402

VERSION = "0.1.0"


class Runtime:
    def __init__(self):
        self.inference = InferenceEngine()
        self.sessions = SessionStore()
        self.agents = AgentRegistry()
        self.settings = Settings()
        self.tools = ToolRegistry(self.agents, self.inference.info)
        self.tools.settings = self.settings
        self.loop = AgentLoop(self.inference, self.tools, self.sessions, settings=self.settings)
        self.evolver = SkillEvolver(self.inference, self.tools)
        self.evolver.settings = self.settings
        self.evolver.runner.settings = self.settings
        self.tools.evolver = self.evolver
        self.evolver.register_into_tools()
        self.loop.evolver = self.evolver
        self.evolver.register_skill_samples_now("system_health", HEALTH_TRAIN_TEMPLATES)
        self.rsi = RecursiveSelfImprover(self.evolver, self.tools, self.settings)
        self.loop.rsi = self.rsi
        self.tools.rsi = self.rsi
        self.approvals = self.loop.approvals
        self.bus = self.loop.bus
        self.evolver.bus = self.bus

    def maybe_auto_compact(self, sid: Optional[str]) -> None:
        """上下文条数超过阈值时自动压缩（0 表示关闭）。"""
        th = int(self.settings.get().get("auto_compact_threshold") or 0)
        if th <= 0 or not sid:
            return
        msgs = [m for m in self.sessions.messages(sid) if not (m.get("meta") or {}).get("local")]
        if len(msgs) <= th:
            return
        msg = self.sessions.compress(sid)
        if msg:
            self.bus.publish("message", {"session_id": sid, "message": msg})
            self.bus.publish("session_compressed", {
                "session_id": sid,
                "from_messages": (msg.get("meta") or {}).get("from_messages", 0),
            })

    def append_and_publish(self, sid: str, role: str, content: str, meta: Optional[Dict] = None):
        msg = self.sessions.append(sid, role, content, meta)
        self.bus.publish("message", {"session_id": sid, "message": msg})
        return msg

    def info(self) -> Dict[str, Any]:
        return {
            "name": "LocalAgent",
            "version": VERSION,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "local_only": True,
            "external_api": False,
            "model": self.inference.info(),
            "tools_count": len(self.tools.tools),
            "learned_skills_count": len(self.evolver.skills),
            "rsi_generation": self.rsi.meta["generation"],
            "agents_count": len(self.agents.list()),
            "sessions_count": len(self.sessions.list()),
            "ui": "/",
        }


class Handler(BaseHTTPRequestHandler):
    runtime: Runtime

    def log_message(self, fmt, *args):
        if os.environ.get("LOCALAGENT_QUIET") != "1":
            sys.stderr.write("[LocalAgent] " + (fmt % args) + "\n")

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, data: Any, code: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> Dict[str, Any]:
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return {}

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        path, qs = u.path, urllib.parse.parse_qs(u.query)
        rt = self.runtime

        if path in ("/", "/index.html"):
            fp = os.path.join(BASE, "ui", "index.html")
            if not os.path.exists(fp):
                return self._json({"error": "UI 文件缺失"}, 404)
            body = open(fp, "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)

        if path == "/v1/runtime/info":
            return self._json(rt.info())
        if path == "/v1/settings":
            return self._json(rt.settings.get())
        if path == "/v1/tools":
            return self._json({"tools": rt.tools.specs()})
        if path == "/v1/skills":
            logs = rt.evolver._load_json(EVO_LOG, [])
            return self._json({"skills": rt.evolver.list_skills(),
                               "evolutions": logs[-15:] if isinstance(logs, list) else []})
        if path == "/v1/rsi":
            return self._json(rt.rsi.state())
        if path == "/v1/agents":
            return self._json({"agents": rt.agents.list()})
        if path.startswith("/v1/agents/") and path.endswith("/config"):
            aid = urllib.parse.unquote(path.split("/")[3])
            rec = rt.agents.get(aid)
            if not rec:
                return self._json({"error": "agent not found", "agent_id": aid}, 404)
            return self._json(agent_config.config_for(rec))
        if path == "/v1/dispatches":
            return self._json({"dispatches": rt.agents.dispatches()})
        if path == "/v1/approvals":
            return self._json({"approvals": rt.approvals.list(qs.get("status", [None])[0])})
        if path == "/v1/clarify":
            return self._json({"pending": public_pending(rt.evolver.get_pending(qs.get("session_id", [None])[0]))})
        if path == "/v1/sessions":
            return self._json({"sessions": rt.sessions.list()})
        if path.startswith("/v1/sessions/") and path.endswith("/messages"):
            sid = urllib.parse.unquote(path.split("/")[3])
            if not rt.sessions.exists(sid):
                return self._json({"error": "session not found", "session_id": sid}, 404)
            return self._json({"session_id": sid, "messages": rt.sessions.messages(sid)})
        if path == "/v1/events":
            return self._sse()
        return self._json({"error": "not found", "path": path}, 404)

    def _sse(self):
        q = self.runtime.bus.subscribe()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self._cors()
        self.end_headers()
        try:
            self.wfile.write(("event: ready\ndata: %s\n\n" % json.dumps({"ok": True})).encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    ev = q.get(timeout=1.0)
                    chunk = "event: %s\ndata: %s\n\n" % (ev["type"], json.dumps(ev, ensure_ascii=False))
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
                except Exception:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.runtime.bus.unsubscribe(q)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        path = u.path
        body = self._body()
        rt = self.runtime

        if path == "/v1/chat":
            msg = body.get("message") or ""
            sid = body.get("session_id")
            r = None
            if body.get("clarify_reply") or body.get("clarify_more"):
                # 前端点选澄清选项/确认当前高亮项：作为对上一轮待澄清问题的回答处理（不是新话题）
                if sid and rt.evolver.get_pending(sid) is not None:
                    r = rt.loop.reply_to_clarify(msg, sid, preset_override=body.get("preset_override") or None)
            if r is None:
                r = rt.loop.handle(msg, sid)
            # 附带本轮用户消息的 id，供前端与 SSE 事件按 id 去重
            for m in reversed(rt.sessions.messages(r.get("session_id"))):
                if m.get("role") == "user" and m.get("content") == msg:
                    r["user_message"] = m
                    break
            rt.maybe_auto_compact(r.get("session_id"))
            return self._json(r)
        if path == "/v1/sessions":
            return self._json(rt.sessions.create(body.get("title") or "新会话"), 201)
        if path.startswith("/v1/sessions/") and path.endswith("/clear"):
            sid = urllib.parse.unquote(path.split("/")[3])
            ok = rt.sessions.clear(sid)
            if ok:
                rt.evolver.clear_pending(sid)
                rt.bus.publish("session_cleared", {"session_id": sid})
            return self._json({"status": "cleared" if ok else "not_found", "session_id": sid},
                              200 if ok else 404)
        if path.startswith("/v1/sessions/") and path.endswith("/compress"):
            sid = urllib.parse.unquote(path.split("/")[3])
            msg = rt.sessions.compress(sid)
            if msg is None:
                return self._json({"error": "session empty or not found", "session_id": sid}, 400)
            rt.bus.publish("message", {"session_id": sid, "message": msg})
            rt.bus.publish("session_compressed", {"session_id": sid,
                                                  "from_messages": (msg.get("meta") or {}).get("from_messages", 0)})
            return self._json({"status": "compressed", "session_id": sid,
                               "summary": msg["content"], "message": msg})
        if path == "/v1/settings":
            s = rt.settings.update(body)
            rt.bus.publish("settings", s)
            return self._json(s)
        if path == "/v1/rsi/improve":
            return self._json(rt.rsi.meta_improve())
        if path == "/v1/agents/discover":
            return self._json(rt.agents.discover(body.get("roots")))
        if path == "/v1/agents":
            return self._json(rt.agents.register(
                body.get("name") or "未命名", body.get("type") or "custom",
                body.get("path") or "", body.get("description") or ""), 201)
        if path.startswith("/v1/agents/") and path.endswith("/toggle"):
            aid = urllib.parse.unquote(path.split("/")[3])
            rec = rt.agents.set_enabled(aid, bool(body.get("enabled")))
            return self._json(rec or {"error": "agent not found"}, 200 if rec else 404)
        if path.startswith("/v1/agents/") and path.endswith("/launch"):
            # 仅唤起窗口/终端：独立于执行，不走任务审批，立即执行并回显结果到会话
            aid = urllib.parse.unquote(path.split("/")[3])
            entry = rt.agents.launch(aid)
            if not entry:
                return self._json({"error": "agent not found", "agent_id": aid}, 404)
            sid = body.get("session_id") if (body.get("session_id") and rt.sessions.exists(body["session_id"])) else rt.sessions.create()["id"]
            umsg = rt.append_and_publish(sid, "user", "唤起 %s（不发送任务）" % entry["agent_name"])
            amsg = rt.append_and_publish(sid, "assistant", entry["output"],
                                         {"intent": "agent", "source": "launch", "run_mode": "launch"})
            return self._json({"status": entry["status"], "session_id": sid,
                               "user_message": umsg, "message": amsg, "launch": entry})
        if path.startswith("/v1/agents/") and path.endswith("/run"):
            aid = urllib.parse.unquote(path.split("/")[3])
            rec = rt.agents.get(aid)
            if not rec:
                return self._json({"error": "agent not found", "agent_id": aid}, 404)
            task = (body.get("task") or "").strip()
            if not task:
                return self._json({"error": "task is required"}, 400)
            sid = body.get("session_id") if (body.get("session_id") and rt.sessions.exists(body["session_id"])) else rt.sessions.create()["id"]
            params = dict(body.get("params") or {})
            params.setdefault("timeout", rt.settings.get()["default_timeout"])
            umsg = rt.append_and_publish(sid, "user", "@%s %s" % (rec["name"], task))

            if not rec.get("can_execute"):
                msg = ("当前只支持「唤起」，不支持直接执行任务：%s。"
                       "请点击左侧「唤起」或上方「仅唤起窗口」按钮。" % rec.get("run_detail", "未找到执行入口"))
                amsg = rt.append_and_publish(sid, "assistant", msg, {"intent": "agent", "source": "guard"})
                return self._json({"status": "unsupported", "session_id": sid,
                                   "user_message": umsg, "message": amsg})

            args = {"agent_id": aid, "task": task, "params": params}
            ctx = {
                "session_id": sid,
                "user_text": umsg["content"],
                "decision": {"intent": "agent", "tool": "dispatch_agent", "template": "none", "source": "ui"},
                "slots": args, "args": args, "tool": "dispatch_agent",
            }
            ap = rt.approvals.create(
                "dispatch_agent", args, sid,
                "即将调用 %s%s 执行：%s" % (
                    rec["name"],
                    ("（模型 %s）" % params["model"]) if params.get("model") else "",
                    task[:120]), ctx)
            decided = rt.loop.maybe_auto_approve(ap, "dispatch_agent")
            if decided:
                return self._json({"status": "auto_approved", "session_id": sid,
                                   "user_message": umsg, "approval": decided})
            return self._json({"status": "pending_approval", "session_id": sid,
                               "user_message": umsg, "approval": ap})
        if path.startswith("/v1/approvals/") and path.endswith("/decide"):
            aid = path.split("/")[3]
            ap = rt.approvals.decide(aid, bool(body.get("approved")))
            if ap is None:
                # 幂等：已决定（含自动审批已执行）的审批再次 decide 返回当前状态，不重复执行
                cur = rt.approvals.get(aid)
                if cur is not None:
                    pub = dict(rt.approvals.public(cur))
                    pub["already_decided"] = True
                    return self._json(pub)
                return self._json({"error": "approval not found"}, 404)
            return self._json(ap)
        return self._json({"error": "not found", "path": path}, 404)

    def do_DELETE(self):
        path = urllib.parse.urlparse(self.path).path
        rt = self.runtime
        if path.startswith("/v1/sessions/"):
            sid = urllib.parse.unquote(path.split("/")[3])
            ok = rt.sessions.delete(sid)
            if ok:
                rt.evolver.clear_pending(sid)
                rt.bus.publish("session_deleted", {"session_id": sid})
            return self._json({"deleted": ok, "session_id": sid}, 200 if ok else 404)
        if path.startswith("/v1/agents/"):
            aid = path.split("/")[3]
            return self._json({"removed": rt.agents.remove(aid)})
        return self._json({"error": "not found"}, 404)


def _ensure_model():
    """首次运行（例如刚 clone 仓库）时，从零训练出初始权重，无需手工准备模型文件。"""
    wpath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "model", "weights.npz")
    if not os.path.exists(wpath):
        print("[LocalAgent] 未找到 model/weights.npz，正在从零训练初始模型（约 5 秒）...")
        from train.run_train import main as train_main
        train_main()


def create_server(host: str = "127.0.0.1", port: int = 8765) -> Tuple[ThreadingHTTPServer, Runtime]:
    _ensure_model()
    rt = Runtime()
    Handler.runtime = rt
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv, rt


def main():
    host = os.environ.get("LOCALAGENT_HOST", "127.0.0.1")
    port = int(os.environ.get("LOCALAGENT_PORT", "8765"))
    srv, rt = create_server(host, port)
    print("LocalAgent %s 已启动: http://%s:%d" % (VERSION, host, port))
    print("模型: %s | 权重 %.2f MB | 工具 %d 个" % (
        rt.inference.info()["type"], rt.inference.info()["weights_bytes"] / 1e6,
        len(rt.tools.tools)))
    print("按 Ctrl+C 停止")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
