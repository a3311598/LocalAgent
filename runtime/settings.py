"""LocalAgent 运行时设置（持久化到 data/settings.json，Web/CLI 共享）。

设置分类参考本机常见 Agent 运行时（OpenClaw / Hermes / Codex / WorkBuddy）：
- 界面与语言：language、theme、font_size、show_decision_tags、confirm_destructive
- 审批与安全：auto_approve、auto_approve_tools、auto_approve_agents、default_timeout
- 学习与缓存：auto_learn_skills、web_search_enabled、local_first_enabled、result_cache_enabled
- Agent 与上下文：auto_discover_agents、auto_compact_threshold、max_file_read_chars
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")

DEFAULTS: Dict[str, Any] = {
    # 界面与语言
    "language": "zh",
    "theme": "light",
    "font_size": 14,
    "show_decision_tags": True,
    "confirm_destructive": True,
    # 审批与安全
    "auto_approve": False,
    "auto_approve_tools": False,
    "auto_approve_agents": False,
    "default_timeout": 120,
    # 学习与缓存
    "auto_learn_skills": True,
    "web_search_enabled": True,
    "local_first_enabled": True,
    "result_cache_enabled": True,
    # Agent 与上下文
    "auto_discover_agents": True,
    "auto_compact_threshold": 0,
    "max_file_read_chars": 20000,
}

_BOOL_KEYS = (
    "show_decision_tags", "confirm_destructive",
    "auto_approve", "auto_approve_tools", "auto_approve_agents", "auto_learn_skills",
    "web_search_enabled", "local_first_enabled", "result_cache_enabled",
    "auto_discover_agents",
)


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        return min(hi, max(lo, int(val)))
    except (ValueError, TypeError):
        return default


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
        for k in _BOOL_KEYS:
            d[k] = bool(d.get(k, DEFAULTS[k]))
        d["language"] = d.get("language") if d.get("language") in ("zh", "en") else "zh"
        d["theme"] = d.get("theme") if d.get("theme") in ("light", "dark") else "light"
        d["font_size"] = _clamp_int(d.get("font_size"), 14, 12, 18)
        d["default_timeout"] = _clamp_int(d.get("default_timeout"), 120, 15, 300)
        d["auto_compact_threshold"] = _clamp_int(d.get("auto_compact_threshold"), 0, 0, 500)
        d["max_file_read_chars"] = _clamp_int(d.get("max_file_read_chars"), 20000, 2000, 100000)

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
