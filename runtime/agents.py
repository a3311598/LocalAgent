"""本机 Agent 发现、登记与调用。

发现器只读扫描目录名与文件路径，登记到 data/agents.json，不改动现有 Agent 配置。
调用时通过 runtime/executor.py 实际执行已登记 Agent（CLI 型跑子进程并回传输出，
GUI 型唤起应用），每次调用都要经过审批并写入本地派发日志。
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
AGENTS_FILE = os.path.join(DATA_DIR, "agents.json")
DISPATCH_FILE = os.path.join(DATA_DIR, "dispatches.jsonl")

from . import agent_rules, executor  # noqa: E402


class AgentRegistry:
    def __init__(self):
        self._lock = threading.RLock()
        os.makedirs(DATA_DIR, exist_ok=True)
        self._records: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self):
        if os.path.exists(AGENTS_FILE):
            try:
                with open(AGENTS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self._records = data
            except Exception:
                self._records = {}

    def _save(self):
        with open(AGENTS_FILE, "w", encoding="utf-8") as f:
            json.dump(self._records, f, ensure_ascii=False, indent=2)

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            return sorted(self._records.values(), key=lambda r: (r.get("source", ""), r.get("name", "")))

    def get(self, agent_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._records.get(agent_id)

    def upsert(self, rec: Dict[str, Any]) -> bool:
        """新增或更新元数据；返回是否为新登记。"""
        with self._lock:
            aid = rec["id"]
            is_new = aid not in self._records
            if is_new:
                rec.setdefault("enabled", True)
                rec.setdefault("discovered_at", time.strftime("%Y-%m-%d %H:%M:%S"))
                self._records[aid] = rec
                self._save()
            return is_new

    def register(self, name: str, agent_type: str, path: str, description: str = "") -> Dict[str, Any]:
        with self._lock:
            aid = name.strip().lower().replace(" ", "_")
            rec = {
                "id": aid,
                "name": name,
                "type": agent_type,
                "path": path,
                "source": "manual",
                "description": description,
                "enabled": True,
                "discovered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            rec.update(executor.describe(rec))
            self._records[aid] = rec
            self._save()
            return rec

    def set_enabled(self, agent_id: str, enabled: bool) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._records.get(agent_id)
            if not rec:
                return None
            rec["enabled"] = enabled
            self._save()
            return rec

    def remove(self, agent_id: str) -> bool:
        with self._lock:
            if agent_id in self._records:
                del self._records[agent_id]
                self._save()
                return True
            return False

    def launch(self, agent_id: str) -> Optional[Dict[str, Any]]:
        """仅唤起应用/终端，不执行任务；结果写入派发日志并返回。"""
        with self._lock:
            rec = self._records.get(agent_id)
        if not rec:
            return None
        res = executor.launch(rec)
        entry = {
            "id": "l%d" % int(time.time() * 1000),
            "agent_id": agent_id,
            "agent_name": rec["name"],
            "task": "（仅唤起窗口，不发送任务）",
            "kind": "launch",
            "status": res["status"],
            "run_mode": res.get("run_mode", "gui"),
            "output": res.get("output", ""),
            "elapsed_ms": res.get("elapsed_ms"),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with self._lock:
            with open(DISPATCH_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def dispatch(self, agent_id: str, task: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """实际调用已登记 Agent 执行任务，并把执行结果写入派发日志。"""
        with self._lock:
            rec = self._records.get(agent_id)
        if not rec:
            return None
        params = params or {}
        if not rec.get("enabled", True):
            return {"id": "d%d" % int(time.time() * 1000), "agent_id": agent_id,
                    "agent_name": rec["name"], "task": task, "status": "error",
                    "output": "该 Agent 已停用，请先启用", "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        res = executor.run(rec, task, params)
        entry = {
            "id": "d%d" % int(time.time() * 1000),
            "agent_id": agent_id,
            "agent_name": rec["name"],
            "task": task,
            "kind": "execute",
            "params": params,
            "status": res["status"],
            "run_mode": res["run_mode"],
            "returncode": res.get("returncode"),
            "output": res.get("output", ""),
            "elapsed_ms": res.get("elapsed_ms"),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with self._lock:
            with open(DISPATCH_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def dispatches(self) -> List[Dict[str, Any]]:
        if not os.path.exists(DISPATCH_FILE):
            return []
        out = []
        with open(DISPATCH_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
        return list(reversed(out[-50:]))

    def discover(self, extra_roots: Optional[List[str]] = None) -> Dict[str, Any]:
        """按智能体定义与可验证规则只读扫描本机 Agent 应用，登记元数据。

        规则见 runtime/agent_rules.py：先界定 Agent，再用 R1~R4 证据判定，
        不按名称关键词扩张，不展开应用内部子 Agent / 技能包。
        重新扫描替换此前的自动发现记录，保留用户手动登记条目。
        """
        result = agent_rules.scan()
        by_name = {c["name"]: c for c in agent_rules.CANDIDATES}
        accepted = set(result["accepted"])

        found: List[Dict[str, Any]] = []
        for ev in result["evaluations"]:
            if ev["name"] not in accepted:
                continue
            cand = by_name[ev["name"]]
            paths = [p for p in cand["roots"] + cand["app_paths"] + cand["cli"]
                     if os.path.exists(os.path.expanduser(p))]
            if not paths:
                continue
            aid = ev["name"].lower().replace(" ", "_").replace("-", "_")
            found.append({
                "id": aid,
                "name": ev["name"],
                "type": "agent-app",
                "path": paths[0],
                "paths": paths,
                "source": "detected",
                "description": cand["description"],
                "verdict": ev["verdict"],
                "verdict_reason": ev["reason"],
                "evidence": ev.get("evidence", []),
                "rule_hits": {k: v for k, v in ev["hits"].items() if v},
            })
            found[-1].update(executor.describe(found[-1]))

        # OpenClaw 子 Agent 数量仅作备注，不拆成独立条目
        for rec in found:
            if rec["id"] == "openclaw":
                oc_agents = os.path.join(os.path.expanduser("~"), ".openclaw", "agents")
                if os.path.isdir(oc_agents):
                    n = sum(1 for x in os.listdir(oc_agents)
                            if os.path.isdir(os.path.join(oc_agents, x)))
                    rec["description"] = "OpenClaw Agent 应用（含 %d 个子 Agent，按应用统一登记）" % n

        with self._lock:
            for aid in list(self._records):
                if self._records[aid].get("source") != "manual":
                    del self._records[aid]
            new_count = 0
            for rec in found:
                if self.upsert(rec):
                    new_count += 1
            self._save()
            return {
                "scanned": len(result["evaluations"]),
                "new": new_count,
                "total": len(self._records),
                "definition": result["definition"],
                "rules": result["rules"],
                "evaluations": result["evaluations"],
                "excluded": [x["name"] for x in result["rejected"]
                             if x["name"].lower() in {e["name"].lower() for e in result["evaluations"] if e["present"]}],
                "rejected_rules": result["rejected"],
            }
