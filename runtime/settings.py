"""LocalAgent 运行时设置（持久化到 data/settings.json，Web/CLI 共享）。

设置项：
- auto_approve：自动审批总开关（默认关闭）
- auto_approve_tools：普通工具（如列目录）自动批准
- auto_approve_agents：外部 Agent 调用（dispatch_agent）自动批准
- default_timeout：未单独指定 Agent 超时时使用的默认秒数（默认 120）
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")

DEFAULTS: Dict[str, Any] = {
    "auto_approve": False,
    "auto_approve_tools": False,
    "auto_approve_agents": False,
    "default_timeout": 120,
    "auto_learn_skills": True,
}


class Settings:
    def __init__(self):
        self._lock = threading.RLock()
        self._data = dict(DEFAULTS)
        self._load()

    def _load(self):
        if os.path.exists(SETTINGS_FILE):
            try:
                with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d, dict):
                    for k in DEFAULTS:
                        if k in d:
                            self._data[k] = d[k]
            except Exception:
                pass
        self._sanitize(self._data)

    @staticmethod
    def _sanitize(d: Dict[str, Any]) -> None:
        for k in ("auto_approve", "auto_approve_tools", "auto_approve_agents", "auto_learn_skills"):
            d[k] = bool(d.get(k))
        try:
            d["default_timeout"] = min(300, max(15, int(d.get("default_timeout") or 120)))
        except (ValueError, TypeError):
            d["default_timeout"] = 120

    def get(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for k in DEFAULTS:
                if k in patch:
                    self._data[k] = patch[k]
            self._sanitize(self._data)
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            return dict(self._data)

    def auto_approvable(self, tool: str) -> bool:
        d = self.get()
        if not d["auto_approve"]:
            return False
        if tool == "dispatch_agent":
            return d["auto_approve_agents"]
        return d["auto_approve_tools"]
