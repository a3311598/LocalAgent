"""运行时级审批队列（审批是运行时能力，不是 UI 层弹窗）。

敏感操作挂起生成审批请求；决定后立刻返回审批结果，后续工具执行放到后台线程，
不阻塞前端 HTTP 请求——执行结果通过会话消息与 SSE 事件自动回传给所有前端。
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional


class ApprovalManager:
    def __init__(self, continuation: Callable[[Dict[str, Any], bool], None], bus: Any = None):
        self._lock = threading.RLock()
        self._items: Dict[str, Dict[str, Any]] = {}
        self._continuation = continuation
        self._bus = bus

    def create(self, tool: str, args: Dict[str, Any], session_id: str,
               message: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            aid = "ap_" + uuid.uuid4().hex[:10]
            item = {
                "id": aid,
                "tool": tool,
                "args": args,
                "session_id": session_id,
                "message": message,
                "status": "pending",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "decided_at": None,
                "_ctx": ctx,
            }
            self._items[aid] = item
            pub = self.public(item)
        self._publish(pub)
        return pub

    def _publish(self, pub: Dict[str, Any]) -> None:
        if self._bus is not None:
            self._bus.publish("approval", {"session_id": pub["session_id"], "approval": pub})

    def public(self, item: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in item.items() if k != "_ctx"}

    def list(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._items.values())
        if status:
            items = [i for i in items if i["status"] == status]
        return [self.public(i) for i in sorted(items, key=lambda x: x["created_at"], reverse=True)]

    def get(self, aid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._items.get(aid)

    def decide(self, aid: str, approved: bool) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._items.get(aid)
            if not item or item["status"] != "pending":
                return None
            item["status"] = "approved" if approved else "rejected"
            item["decided_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            out = self.public(item)
        self._publish(out)
        # 后台线程执行后续流程，decide 立即返回，不阻塞 UI
        t = threading.Thread(target=self._run_continuation, args=(item, approved), daemon=True)
        t.start()
        return out

    def _run_continuation(self, item: Dict[str, Any], approved: bool) -> None:
        try:
            self._continuation(item, approved)
        except Exception as e:
            if self._bus is not None:
                sid = (item.get("_ctx") or {}).get("session_id")
                self._bus.publish("approval_result", {
                    "session_id": sid, "approval_id": item["id"],
                    "approved": approved, "error": str(e)[:500],
                })
