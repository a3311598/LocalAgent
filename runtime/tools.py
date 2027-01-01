"""工具注册表与安全执行。

只读工具自动放行；会改变状态的 Agent 启停与任务派发需要人工审批。
文件类工具限制在用户目录内，并拦截常见敏感路径。
"""
from __future__ import annotations

import ast
import datetime
import os
import platform
import shutil
import time
from typing import Any, Callable, Dict, List, Optional

from .agents import AgentRegistry
from . import system_health

SENSITIVE_PARTS = (".ssh", ".aws", ".gnupg", "keychains", "cookies", ".env", "id_rsa", ".kube")


class ToolError(Exception):
    pass


def _safe_path(path: str) -> str:
    home = os.path.expanduser("~")
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.abspath(os.path.expanduser(path or "."))
    if not any(p == root or p.startswith(root + os.sep) for root in (home, base)):
        raise ToolError("路径超出允许范围（仅限用户目录或项目目录内）")
    low = p.lower()
    if any(part in low for part in SENSITIVE_PARTS):
        raise ToolError("敏感路径已拦截")
    return p


def _safe_eval(expr: str) -> float:
    """仅允许数字与算术运算的表达式求值。"""
    tree = ast.parse(expr, mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow,
               ast.USub, ast.UAdd)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ToolError("表达式只允许数字与 +-*/%** 运算")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ToolError("表达式只允许数字常量")
    val = eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {})
    if isinstance(val, complex):
        raise ToolError("不支持复数结果")
    return val


class ToolRegistry:
    def __init__(self, registry: AgentRegistry, inference_info: Callable[[], Dict[str, Any]]):
        self.agents = registry
        self.inference_info = inference_info
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.evolver = None
        self._register()

    def _reg(self, name, description, params, requires_approval, handler, category="general"):
        self.tools[name] = {
            "name": name,
            "description": description,
            "params": params,
            "requires_approval": requires_approval,
            "category": category,
            "handler": handler,
        }

    def _register(self):
        self._reg("get_time", "获取当前本地日期与时间", [], False, self._get_time)
        self._reg("calculator", "安全算术表达式计算", ["expression"], False, self._calculator)
        self._reg("list_dir", "列出目录内容（仅限用户目录）", ["path"], False, self._list_dir)
        self._reg("read_file", "读取文本文件（上限可在设置中调整，仅限用户目录或项目目录）", ["path"], False, self._read_file)
        self._reg("system_info", "查看本机与运行时基础信息", [], False, self._system_info)
        self._reg("rsi_state", "查看纯代码 RSI 元层代次、自合成规则与自改进训练策略", [], False,
                  self._rsi_state, "rsi")
        self._reg("system_health", "只读系统健康体检（CPU/内存/Swap/磁盘/电池/网络/端口，不调用本地模型）",
                  [], False, self._system_health, "system")
        self._reg("echo", "原样回显文本", ["text"], False, self._echo)
        self._reg("discover_agents", "只读扫描本机 Agent 并登记元数据", [], False, self._discover_agents, "agent")
        self._reg("list_agents", "列出已登记的 Agent", [], False, self._list_agents, "agent")
        self._reg("enable_agent", "启用已登记的 Agent（需审批）", ["agent_id"], True, self._enable_agent, "agent")
        self._reg("disable_agent", "停用已登记的 Agent（需审批）", ["agent_id"], True, self._disable_agent, "agent")
        self._reg("dispatch_agent", "调用本机 Agent 执行任务并返回结果（需审批）", ["agent_id", "task"], True,
                  self._dispatch_agent, "agent")
        self._reg("open_artifact", "打开本运行时自生成的产物文件（如网页小游戏，需审批）", ["path"], True,
                  self._open_artifact)

    def _open_artifact(self, args):
        import subprocess
        import sys
        p = _safe_path(str(args.get("path") or ""))
        if not os.path.isfile(p):
            raise ToolError("文件不存在：%s" % p)
        if sys.platform == "darwin":
            cmd = ["/usr/bin/open", p]
        elif os.name == "nt":
            cmd = ["cmd", "/c", "start", "", p]
        else:
            cmd = ["xdg-open", p]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        except Exception as e:
            raise ToolError("打开失败：%s" % e)
        if res.returncode != 0:
            raise ToolError("打开失败：%s" % ((res.stderr or res.stdout or "").strip() or res.returncode))
        return {"ok": True, "opened": True, "path": p}

    def specs(self) -> List[Dict[str, Any]]:
        return [
            {k: v for k, v in t.items() if k != "handler"}
            for t in self.tools.values()
        ]

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        return self.tools.get(name)

    def execute(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        t = self.tools.get(name)
        if not t:
            raise ToolError("未知工具: %s" % name)
        t0 = time.time()
        try:
            result = t["handler"](args or {})
            return {"ok": True, "tool": name, "result": result,
                    "elapsed_ms": round((time.time() - t0) * 1000, 1)}
        except Exception as e:
            return {"ok": False, "tool": name, "error": str(e),
                    "elapsed_ms": round((time.time() - t0) * 1000, 1)}

    # --- handlers ---
    def _get_time(self, args):
        now = datetime.datetime.now()
        return {"time": now.strftime("%Y-%m-%d %H:%M:%S"), "weekday": now.strftime("%A")}

    def _calculator(self, args):
        expr = str(args.get("expression") or "").strip()
        if not expr:
            raise ToolError("未解析到算术表达式")
        val = _safe_eval(expr)
        return {"expression": expr, "value": val}

    def _list_dir(self, args):
        p = _safe_path(args.get("path") or ".")
        if not os.path.isdir(p):
            raise ToolError("目录不存在: %s" % p)
        items = sorted(os.listdir(p))[:50]
        return {"path": p, "count": min(len(os.listdir(p)), 50), "items": items}

    def _read_file(self, args):
        path = args.get("path") or ""
        if not path:
            raise ToolError("未解析到文件路径")
        p = _safe_path(path)
        if not os.path.isfile(p):
            raise ToolError("文件不存在: %s" % p)
        st = getattr(self, "settings", None)
        max_chars = int(st.get().get("max_file_read_chars", 20000)) if st else 20000
        max_bytes = max(65536, max_chars * 4)
        if os.path.getsize(p) > max_bytes:
            raise ToolError("文件超过读取大小限制（%d KB）" % (max_bytes // 1024))
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            return {"path": p, "content": f.read()[:max_chars]}

    def _system_info(self, args):
        mem = ""
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                mem = f.readline().strip()
        except Exception:
            if hasattr(shutil, "get_disk_usage"):
                try:
                    du = shutil.disk_usage(os.path.expanduser("~"))
                    mem = "磁盘可用 %.1f GiB / %.1f GiB" % (du.free / 2**30, du.total / 2**30)
                except Exception:
                    pass
        return {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "storage": mem,
            "model": self.inference_info(),
            "agent_count": len(self.agents.list()),
        }

    def _rsi_state(self, args):
        rsi = getattr(self, "rsi", None)
        if rsi is None:
            return {"text": "RSI 元层未启用"}
        s = rsi.state()
        return {"text": (
            "RSI 代次：%d | 纯代码离线（无外部智能体/API/本地模型资源）\n"
            "当前自改进训练策略：epochs=%s, lr=%s, weight_decay=%s, 门禁 train>=%s / holdout>=%s / base>=%s\n"
            "自合成规则：%d 条 | 算子使用：%d 类 | 元改进记录：%d 次"
        ) % (s["generation"], s["learner"]["epochs"], s["learner"]["lr"],
             s["learner"]["weight_decay"], s["learner"]["gate_train"],
             s["learner"]["gate_holdout"], s["learner"]["gate_base"],
             s["composed_rules"], len(s["operators"]), s["history_count"])}

    def _system_health(self, args):
        learned_n = len(getattr(self.evolver, "skills", {}) or {})
        info = dict(self.inference_info())
        info.update({"tools_count": len(self.tools), "agents_count": len(self.agents.list())})
        return system_health.collect(info, learned_n)

    def _echo(self, args):
        return {"text": str(args.get("text") or "")}

    def _discover_agents(self, args):
        return self.agents.discover()

    def _list_agents(self, args):
        recs = self.agents.list()
        return {"count": len(recs), "agents": [
            {"id": r["id"], "name": r["name"], "type": r["type"],
             "source": r["source"], "enabled": r.get("enabled", True)}
            for r in recs
        ]}

    def _enable_agent(self, args):
        aid = str(args.get("agent_id") or "")
        rec = self.agents.set_enabled(aid, True)
        if not rec:
            raise ToolError("未找到 Agent: %s" % aid)
        return {"agent": rec, "message": "已在本运行时启用 %s" % rec["name"]}

    def _disable_agent(self, args):
        aid = str(args.get("agent_id") or "")
        rec = self.agents.set_enabled(aid, False)
        if not rec:
            raise ToolError("未找到 Agent: %s" % aid)
        return {"agent": rec, "message": "已在本运行时停用 %s" % rec["name"]}

    def _dispatch_agent(self, args):
        aid = str(args.get("agent_id") or "")
        task = str(args.get("task") or "")
        entry = self.agents.dispatch(aid, task, args.get("params") or {})
        if not entry:
            raise ToolError("未找到 Agent: %s" % aid)
        return {"dispatch": entry, "message": "已调用 %s 执行任务" % entry["agent_name"]}
