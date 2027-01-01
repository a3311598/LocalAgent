"""本机 Agent 应用执行器：严格区分「唤起」与「执行」。

- 唤起 launch()：只打开/置前应用窗口（GUI）或终端交互入口（CLI），绝不声称传入了任务文本；
- 执行 run()：
  * CLI 型（OpenClaw / Hermes / Codex / Claude Code 等已安装 CLI）：子进程非交互执行并回传输出；
  * AX 型（已配置 gui_ax 的应用如 Muse）：辅助功能输入任务并读回回复；
  * GUI 无执行入口型：明确拒绝伪造执行，提示用户先用 launch() 唤起后在应用内操作；
- 全部使用 argv 列表传参，不经过 shell；严格超时保护。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from typing import Any, Dict, Optional

from . import gui_ax

# 非交互执行模板；{task} 会被替换为任务文本（作为单个 argv 元素）
# bin 查找顺序：which(name) -> candidates
CLI_PROFILES: Dict[str, Dict[str, Any]] = {
    "openclaw": {
        "name": "openclaw",
        "candidates": ["/opt/homebrew/bin/openclaw", "/usr/local/bin/openclaw", "~/.local/bin/openclaw"],
        "cmd": ["{bin}", "agent", "--message", "{task}", "--json", "--timeout", "110"],
        "timeout": 150,
    },
    "hermes": {
        "name": "hermes",
        "candidates": ["~/.local/bin/hermes", "/opt/homebrew/bin/hermes", "/usr/local/bin/hermes"],
        "cmd": ["{bin}", "chat", "-q", "{task}", "-Q"],
        "timeout": 120,
    },
    "codex": {
        "name": "codex",
        "candidates": ["~/.local/bin/codex", "/opt/homebrew/bin/codex", "/usr/local/bin/codex", "~/.npm-global/bin/codex"],
        "cmd": ["{bin}", "exec", "--skip-git-repo-check", "{task}"],
        "timeout": 150,
    },
    "claude": {
        "name": "claude",
        "candidates": ["~/.local/bin/claude", "/opt/homebrew/bin/claude", "/usr/local/bin/claude", "~/.claude/local/claude"],
        "cmd": ["{bin}", "-p", "{task}"],
        "timeout": 150,
    },
}

# GUI 型 Agent（仅支持唤起，除非有 CLI 或 AX 执行配置）
GUI_APPS: Dict[str, str] = {
    "workbuddy": "/Applications/WorkBuddy.app",
    "workbuddy_ai": "/Applications/WorkBuddy AI.app",
    "deepseek_harness": "/Applications/DeepSeek Harness.app",
    "antigravity": "/Applications/Antigravity.app",
    "muse": "/Applications/Muse.app",
    "claude": "/Applications/Claude.app",
    "codex": "/Applications/Codex.app",
}

MAX_OUTPUT = 4000


def _find_bin(source: str) -> Optional[str]:
    spec = CLI_PROFILES.get(source)
    if not spec:
        return None
    found = shutil.which(spec["name"])
    if found and os.path.isfile(found):
        return found
    for c in spec["candidates"]:
        ep = os.path.expanduser(c)
        if os.path.isfile(ep) and os.access(ep, os.X_OK):
            return ep
    return None


def _compact_output(source: str, stdout: str, stderr: str) -> str:
    """对结构化 CLI 输出做精简，只保留有意义的回复文本。"""
    if source == "openclaw" and stdout:
        lines = stdout.splitlines()
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].lstrip().startswith("{"):
                try:
                    data = json.loads("\n".join(lines[i:]))
                    res = data.get("result") or {}
                    texts = [p.get("text") for p in (res.get("payloads") or [])
                             if isinstance(p, dict) and p.get("text")]
                    if texts:
                        return "\n".join(texts)
                    if data.get("status") and data.get("status") != "ok":
                        return "OpenClaw 执行状态：%s（%s）" % (data.get("status"), data.get("summary", ""))
                except Exception:
                    continue
    return ((stdout or "") + ("\n" + stderr if stderr else "")).strip()


def profile_for(rec: Dict[str, Any]) -> Dict[str, Any]:
    """解析执行方式：cli（有命令行可执行）/ ax（辅助功能执行）/ gui（仅可唤起）/ none。"""
    key = str(rec.get("id") or "").lower()
    name = str(rec.get("name") or "").lower().replace(" ", "_")

    custom = rec.get("run_cmd")
    if custom:
        argv = custom if isinstance(custom, list) else [str(custom)]
        return {"mode": "cli", "cmd": argv, "timeout": 150, "source": "custom"}

    for k in (key, name):
        if k in CLI_PROFILES:
            bin_path = _find_bin(k)
            if bin_path:
                p = CLI_PROFILES[k]
                cmd = [bin_path if x == "{bin}" else os.path.expanduser(x) for x in p["cmd"]]
                return {"mode": "cli", "cmd": cmd, "timeout": p["timeout"], "source": k}

    for k in (key, name):
        prof = gui_ax.profile_for(k)
        if prof and gui_ax.available() and os.path.exists("/Applications/%s.app" % prof["app"]):
            return {"mode": "ax", "app": prof["app"], "profile": prof,
                    "timeout": 90, "source": k}

    # 只有应用但无 CLI / AX：标记为 GUI 仅唤起
    for k in (key, name):
        if k in GUI_APPS and os.path.exists(GUI_APPS[k]):
            return {"mode": "gui", "app": GUI_APPS[k], "timeout": 20, "source": k}
    # 规则里登记了 app_paths 的应用（如 Codex 若存在 .app）
    for p in rec.get("paths") or []:
        ep = os.path.expanduser(str(p))
        if ep.endswith(".app") and os.path.exists(ep):
            return {"mode": "gui", "app": ep, "timeout": 20, "source": key}

    reason = "未找到可执行入口"
    if key == "codex":
        reason = "本机只有 ~/.codex 配置，未找到 codex 命令行（可执行 npm i -g @openai/codex 安装后再扫描）"
    elif key == "claude":
        reason = "未找到 claude 命令行（如需命令行执行可安装 Claude Code CLI；桌面版可点「唤起」）"
    return {"mode": "none", "reason": reason, "timeout": 120, "source": ""}


def describe(rec: Dict[str, Any]) -> Dict[str, Any]:
    """给前端展示的调用能力摘要（不执行命令）。run_mode=gui 表示仅可唤起。"""
    p = profile_for(rec)
    can_launch = bool(p["mode"] in ("gui", "ax", "cli"))
    if p["mode"] == "cli":
        return {"run_mode": "cli", "can_execute": True, "can_launch": can_launch,
                "run_label": "可执行", "run_detail": os.path.basename(p["cmd"][0])}
    if p["mode"] == "ax":
        return {"run_mode": "ax", "can_execute": True, "can_launch": True,
                "run_label": "可执行", "run_detail": "辅助功能输入 · " + p["app"]}
    if p["mode"] == "gui":
        return {"run_mode": "gui", "can_execute": False, "can_launch": True,
                "run_label": "仅可唤起", "run_detail": os.path.basename(p["app"])}
    return {"run_mode": "none", "can_execute": False, "can_launch": False,
            "run_label": "不可执行", "run_detail": p["reason"]}


def _resolve_timeout(params: Dict[str, Any], default: int) -> int:
    """修复空 timeout 被误钳成最小值的 bug：未指定时才用默认超时。"""
    try:
        raw = int((params or {}).get("timeout") or 0)
    except (ValueError, TypeError):
        raw = 0
    return min(300, max(15, raw)) if raw > 0 else int(default)


def launch(rec: Dict[str, Any]) -> Dict[str, Any]:
    """仅唤起：打开/置前 GUI 窗口，或打开终端运行 CLI 交互入口；不发送任何任务。"""
    t0 = time.time()
    p = profile_for(rec)
    name = rec.get("name", rec.get("id", ""))
    if p["mode"] in ("gui", "ax"):
        app_path = p["app"]
        app_name = os.path.splitext(os.path.basename(app_path))[0]
        cmd = ["open", "-a", app_name] if os.path.exists("/Applications/%s.app" % app_name) else ["open", "-a", app_path]
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
            if cp.returncode == 0:
                return {"status": "launched", "run_mode": "gui", "returncode": 0,
                        "output": "已唤起并打开 %s 窗口（仅唤起，未向应用发送任务内容）。" % name,
                        "elapsed_ms": round((time.time() - t0) * 1000, 1)}
            return {"status": "error", "run_mode": "gui", "returncode": cp.returncode,
                    "output": (cp.stderr or cp.stdout or "唤起失败")[:MAX_OUTPUT],
                    "elapsed_ms": round((time.time() - t0) * 1000, 1)}
        except Exception as e:
            return {"status": "error", "run_mode": "gui", "output": str(e)[:MAX_OUTPUT],
                    "elapsed_ms": round((time.time() - t0) * 1000, 1)}

    if p["mode"] == "cli":
        # CLI 型：在「终端」中打开其交互入口，便于用户在原工具里直接对话
        try:
            cp = subprocess.run(["open", "-a", "Terminal", p["cmd"][0]],
                                capture_output=True, text=True, timeout=15, check=False)
            ok = cp.returncode == 0
            return {"status": "launched" if ok else "error", "run_mode": "gui", "returncode": cp.returncode,
                    "output": ("已在「终端」中唤起 %s 交互式命令行（未发送任务）。" % name) if ok
                              else (cp.stderr or "打开终端失败"),
                    "elapsed_ms": round((time.time() - t0) * 1000, 1)}
        except Exception as e:
            return {"status": "error", "run_mode": "gui", "output": str(e)[:MAX_OUTPUT],
                    "elapsed_ms": round((time.time() - t0) * 1000, 1)}

    return {"status": "error", "run_mode": "none",
            "output": "%s 未找到可唤起的应用或命令行入口。" % name,
            "elapsed_ms": round((time.time() - t0) * 1000, 1)}


def run(rec: Dict[str, Any], task: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """实际执行：只接受能真正执行任务的通道（CLI / AX），GUI 仅唤起通道明确拒绝。"""
    task = (task or "").strip()
    if not task:
        return {"status": "error", "output": "任务内容为空"}
    params = params or {}
    p = profile_for(rec)
    t0 = time.time()
    timeout = _resolve_timeout(params, p.get("timeout", 120))
    if p["mode"] == "none":
        return {"status": "error", "run_mode": "none", "returncode": -1,
                "output": p["reason"], "elapsed_ms": 0}

    if p["mode"] == "ax":
        return gui_ax.run_via_ax(rec, task, params, timeout=timeout)

    if p["mode"] == "gui":
        return {"status": "error", "run_mode": "gui", "returncode": -1,
                "output": "%s 目前没有命令行执行入口，系统辅助功能也未暴露可写的输入框，无法直接执行任务。"
                          "请用左侧「唤起」按钮打开应用后在应用内输入（调用输入栏旁的「仅唤起窗口」也可以）。"
                          % rec.get("name", ""), "elapsed_ms": round((time.time() - t0) * 1000, 1)}

    cmd = [x.replace("{task}", task) for x in p["cmd"]]
    model = str(params.get("model") or "").strip()
    if model:
        if p["source"] == "openclaw":
            cmd += ["--model", model]
        elif p["source"] == "hermes":
            cmd += ["-m", model]
        elif p["source"] == "codex":
            cmd += ["--model", model]
    env = dict(os.environ)
    env["LOCALAGENT_CALLER"] = "localagent"
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True,
                            timeout=timeout, check=False,
                            env=env, cwd=os.path.expanduser("~"))
        text = _compact_output(p["source"], cp.stdout or "", cp.stderr or "")
        if len(text) > MAX_OUTPUT:
            text = text[:MAX_OUTPUT] + "\n...（输出已截断）"
        return {
            "status": "ok" if cp.returncode == 0 else "error",
            "run_mode": "cli",
            "model": model or None,
            "returncode": cp.returncode,
            "output": text or ("（无输出，退出码 %s）" % cp.returncode),
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        }
    except subprocess.TimeoutExpired:
        return {"status": "error", "run_mode": "cli", "returncode": -1,
                "model": model or None,
                "output": "调用超时（超过 %s 秒被终止；可在左侧该 Agent 的「超时」里调大，默认 120~150 秒）" % timeout,
                "elapsed_ms": round((time.time() - t0) * 1000, 1)}
    except Exception as e:
        return {"status": "error", "run_mode": "cli", "returncode": -1,
                "output": str(e)[:MAX_OUTPUT],
                "elapsed_ms": round((time.time() - t0) * 1000, 1)}
