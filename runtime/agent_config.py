"""只读解析各本机 Agent 的真实模型清单与可调参数。

绝不修改任何现有 Agent 的配置文件；只读取本机配置中实际存在的模型 id，
不臆造模型名称。GUI 型应用若配置文件未暴露模型清单，如实返回空列表并说明。
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

HOME = os.path.expanduser("~")


def _read_json(path: str) -> Any:
    try:
        with open(os.path.expanduser(path), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _read_text(path: str) -> str:
    try:
        with open(os.path.expanduser(path), "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def _models_from_openclaw() -> Dict[str, Any]:
    d = _read_json("~/.openclaw/openclaw.json")
    if not isinstance(d, dict):
        return {"models": [], "default": "", "source": ""}
    models: List[Dict[str, str]] = []
    seen = set()
    providers = ((d.get("models") or {}).get("providers") or {})
    for pname, pval in providers.items():
        if not isinstance(pval, dict):
            continue
        for m in (pval.get("models") or []):
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or "")
            if not mid or mid in seen:
                continue
            seen.add(mid)
            label = str(m.get("name") or mid)
            models.append({"id": mid, "label": label if label == mid else "%s · %s" % (mid, label),
                           "provider": pname})
    default = str(((d.get("agents") or {}).get("defaults") or {}).get("model") or "")
    if default and default not in seen:
        models.insert(0, {"id": default, "label": default, "provider": "default"})
    return {"models": models, "default": default, "source": "~/.openclaw/openclaw.json"}


def _models_from_hermes() -> Dict[str, Any]:
    text = _read_text("~/.hermes/config.yaml")
    default = ""
    provider = ""
    m = re.search(r"^[ \t]*default:\s*['\"]?([^\s'\"#]+)", text, re.M)
    if m:
        default = m.group(1)
    m = re.search(r"^[ \t]*provider:\s*['\"]?([^\s'\"#]+)", text, re.M)
    if m:
        provider = m.group(1)

    models: List[Dict[str, str]] = []
    cache = _read_json("~/.hermes/models_dev_cache.json")
    if isinstance(cache, dict):
        pinfo = cache.get(provider) or {}
        pmodels = pinfo.get("models") if isinstance(pinfo, dict) else None
        if isinstance(pmodels, dict):
            for mid in pmodels:
                models.append({"id": str(mid), "label": str(mid), "provider": provider})
        elif isinstance(pmodels, list):
            for item in pmodels:
                mid = str(item.get("id") if isinstance(item, dict) else item)
                if mid:
                    models.append({"id": mid, "label": mid, "provider": provider})
    if default and not any(x["id"] == default for x in models):
        models.insert(0, {"id": default, "label": default, "provider": provider or "default"})
    return {"models": models, "default": default, "source": "~/.hermes/config.yaml"}


def _models_from_codex() -> Dict[str, Any]:
    text = _read_text("~/.codex/config.toml")
    m = re.search(r'^model\s*=\s*["\']([^"\']+)["\']', text, re.M)
    default = m.group(1) if m else ""
    models = [{"id": default, "label": default, "provider": "codex"}] if default else []
    return {"models": models, "default": default, "source": "~/.codex/config.toml"}


def config_for(rec: Dict[str, Any]) -> Dict[str, Any]:
    """返回该 Agent 的可用模型、默认模型、可调参数与来源说明。"""
    aid = str(rec.get("id") or "")
    name = str(rec.get("name") or aid)
    run_mode = rec.get("run_mode") or "none"
    params: List[Dict[str, Any]] = []
    notes = ""
    source = ""

    if aid == "openclaw":
        info = _models_from_openclaw()
        source = info["source"]
        models, default = info["models"], info["default"]
        params.append({"key": "model", "label": "模型", "type": "select",
                       "options": [m["id"] for m in models], "default": default})
        notes = "通过 openclaw agent --model 指定模型；默认读取当前配置"
    elif aid == "hermes":
        info = _models_from_hermes()
        source = info["source"]
        models, default = info["models"], info["default"]
        params.append({"key": "model", "label": "模型", "type": "select",
                       "options": [m["id"] for m in models], "default": default})
        notes = "通过 hermes chat -m 指定模型；默认读取当前配置"
    elif aid == "codex":
        info = _models_from_codex()
        source = info["source"]
        models, default = info["models"], info["default"]
        notes = "本机未安装 codex 命令行，模型仅供查看；安装 CLI 后可调用"
    else:
        models, default = [], ""
        if run_mode == "ax":
            notes = ("GUI 应用：模型在应用内选择；LocalAgent 通过辅助功能把对话内容"
                     "填入输入框并回车执行，并尝试读回回复，不修改其配置")
        elif run_mode == "gui":
            notes = ("该应用当前仅支持「唤起」（无可用 CLI，且界面输入框未开放给辅助功能，"
                     "不能伪造传入任务）；模型在应用内选择")
        else:
            notes = "未找到可用模型配置"

    if run_mode in ("cli", "ax"):
        params.append({"key": "timeout", "label": "超时（秒）", "type": "number",
                       "default": 120 if run_mode == "cli" else 90, "min": 10, "max": 300})

    return {
        "agent_id": aid,
        "name": name,
        "run_mode": run_mode,
        "run_label": rec.get("run_label") or "",
        "models": models,
        "default_model": default,
        "params": params,
        "source": source,
        "notes": notes,
    }
