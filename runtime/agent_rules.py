"""智能体（Agent）定义与本机可验证判定规则。

## 定义依据（先界定概念，再谈扫描）
- Anthropic《Building effective agents》：Workflow 由预定义代码路径编排；
  Agent 由 LLM 动态决定自身流程与工具使用，并基于环境反馈推进任务。
- OpenAI《A practical guide to building agents》：Agents independently accomplish
  tasks on your behalf；集成 LLM 但不让其控制工作流执行的聊天机器人、单轮调用
  不是 Agent。
- 中国信通院《家庭智能体发展研究报告(2026)》：能自主感知环境、理解任务目标、
  推理决策，并通过调用工具或执行操作完成任务；规划、记忆、工具调用协同支撑。
- 全国科学技术名词审定委员会：智能体 = 体现自治性、反应性、社会性的软硬件实体。

最窄共识：以模型为推理内核，在运行时由模型（而非预写代码）决定下一步动作，
通过工具循环调用与结果反馈推进任务直至满足终止条件。
MCP / Skills / AGENTS.md 属于接入与能力层，本身不等于 Agent；
聊天助手、IDE 补全、固定脚本自动化均不构成 Agent。

## 判定规则（静态可验证证据）
R1 任务循环与状态：存在会话/任务/检查点/目标队列/进程状态等带环执行证据
R2 模型决策与代理身份：存在 agent 定义、指令注入或代理控制面证据
R3 工具与动作能力：存在 skills / MCP / extensions / 计算机使用等工具证据
R4 记忆与反馈闭环（加分项）：存在记忆、审计、轨迹、会话索引等证据

核心三要素 R1+R2+R3 必须同时命中，才可由规则自动认定为 Agent。
GUI 型 Agent 应用（核心循环在应用进程/云端，本地仅留容器数据）静态证据不足时，
不伪装成规则命中，而是标为 confirmed_agent_app 并说明依据。
"""
from __future__ import annotations

import fnmatch
import os
from typing import Any, Dict, List, Optional

DEFINITION = {
    "consensus": "以模型为推理内核，运行时由模型决定下一步动作，通过工具循环调用与反馈闭环自主完成任务",
    "core_requirements": [
        "目标输入而非步骤输入",
        "模型控制循环（下一步由模型决定，非预写代码）",
        "工具调用与外部动作能力",
        "执行结果反馈与纠错，直至满足终止条件",
    ],
    "not_agent": ["聊天机器人", "IDE 补全/内联建议", "固定工作流/RPA", "普通 CLI 工具"],
    "sources": [
        "Anthropic - Building effective agents",
        "OpenAI - A practical guide to building agents",
        "中国信通院 - 家庭智能体发展研究报告(2026)",
        "全国科学技术名词审定委员会 - 智能体",
    ],
}

# 每个规则维度对应一组可观察证据（匹配应用根目录下的一层条目名或指定子路径）
RULE_PATTERNS = {
    "R1_task_loop": [
        "sessions", "runs", "checkpoints", "cron", "tasks", "processes*",
        "state.db", "state.json", "state", "control", "goals_*.sqlite",
        "queue_*.sqlite", "session_index.jsonl", "antigravity-unified-session",
        "conversation_summaries.db", "antigravity_state.pbtxt",
    ],
    "R2_model_control": [
        "agents", "hermes-agent", "agent-cli-prompt-vars", "SOUL.md", "AGENTS.md",
        "openclaw.json", "config.toml", "config.yaml", "bin/agentapi",
        "ChromeBridge", "dsh-desktop",
    ],
    "R3_tools": [
        "skills", "plugin-skills", "buddy-skill-store", "extensions", "hooks",
        "connectors", "plugins", "mcp", "mcp-tool-list.json", "mcp-approvals.json",
        "computer-use", "sandboxes", "sandbox", "plugin_data/swarm",
        "ChromeBridge/chrome-native-host.py",
    ],
    "R4_memory_feedback": [
        "memories", "memory", "MEMORY.md", "audit-log", "logs", "logs_2.sqlite",
        "artifact-index", "annotations", "state.db", "sessions",
    ],
}

# 候选应用：只定义「去哪里找证据」，不预设结论；结论由规则 + 核验给出
CANDIDATES = [
    {
        "name": "OpenClaw",
        "roots": ["~/.openclaw"],
        "app_paths": ["/Applications/OpenClaw.app"],
        "cli": ["/opt/homebrew/bin/openclaw", "/usr/local/bin/openclaw"],
        "description": "OpenClaw Agent 应用",
    },
    {
        "name": "WorkBuddy",
        "roots": ["~/.workbuddy"],
        "app_paths": ["/Applications/WorkBuddy.app"],
        "cli": [],
        "description": "WorkBuddy 智能体应用（com.tencent.workbuddy.mac）",
    },
    {
        "name": "WorkBuddy AI",
        "roots": ["~/.workbuddy-ai"],
        "app_paths": ["/Applications/WorkBuddy AI.app"],
        "cli": [],
        "description": "WorkBuddy AI 智能体应用（com.workbuddy.workbuddy-ai，与 WorkBuddy 独立）",
    },
    {
        "name": "DeepSeek Harness",
        "roots": ["~/Library/Application Support/@deepseek-ai/dsh-desktop"],
        "app_paths": ["/Applications/DeepSeek Harness.app"],
        "cli": [],
        "description": "DeepSeek Harness 智能体驾驭（Harness）应用",
    },
    {
        "name": "Hermes",
        "roots": ["~/.hermes"],
        "app_paths": ["/Applications/Hermes.app"],
        "cli": ["~/.local/bin/hermes", "/opt/homebrew/bin/hermes"],
        "description": "Hermes Agent 应用",
    },
    {
        "name": "Codex",
        "roots": ["~/.codex"],
        "app_paths": ["/Applications/Codex.app"],
        "cli": ["/opt/homebrew/bin/codex", "~/.local/bin/codex", "/usr/local/bin/codex"],
        "description": "Codex 编码智能体（需 codex CLI 支持命令行执行）",
    },
    {
        "name": "Claude",
        "roots": ["~/.claude", "~/Library/Application Support/Claude"],
        "app_paths": ["/Applications/Claude.app"],
        "cli": ["~/.local/bin/claude", "/opt/homebrew/bin/claude", "/usr/local/bin/claude"],
        "description": "Claude 智能体应用（Claude Code / 桌面 Agent 模式与 MCP 工具）",
    },
    {
        "name": "Antigravity",
        "roots": ["~/.gemini/antigravity", "~/.gemini/antigravity-unified-session"],
        "app_paths": ["/Applications/Antigravity.app"],
        "cli": [],
        "description": "Antigravity 多智能体应用",
    },
    {
        "name": "Muse",
        "roots": ["~/Library/Application Support/Muse/ChromeBridge"],
        "app_paths": ["/Applications/Muse.app"],
        "cli": [],
        "description": "Muse 智能体应用（浏览器动作桥接）",
    },
]

# 经概念核验 + 用户确认的非 Agent 应用（附排除理由，不做名称扩张）
REJECTED = {
    "qclaw": "用户明确排除：QClaw",
    "trae cn": "IDE 代码补全/编辑为主，静态证据只有 argv.json/extensions/worktrees，无任务循环与代理控制面",
    "copilot": "IDE 插件，静态证据只有 config.json/logs，无 Agent 运行时",
    "gemini": "对话客户端（~/.gemini 下 history/state.json 为会话状态，非 Agent 控制循环；antigravity 部分归属 Antigravity）",
    "roxy agent": "浏览器自动化运行器，有 runs/sessions/memory 但无模型自主决策与工具注册证据，属固定流程执行",
    "cursor": "IDE 补全/编辑模式为主，未确认独立 Agent 运行时",
    "windsurf": "IDE 补全/编辑模式为主，未确认独立 Agent 运行时",
    "aionclaw": "未确认具备智能体闭环，按保守原则不纳入",
}

REJECTED_DISPLAY = {
    "qclaw": "QClaw", "trae cn": "Trae CN", "copilot": "Copilot",
    "gemini": "Gemini", "roxy agent": "Roxy Agent",
    "cursor": "Cursor", "windsurf": "Windsurf", "aionclaw": "AionClaw",
}
REJECTED_PATHS = {
    "qclaw": ["~/.qclaw"],
    "trae cn": ["~/.trae-cn", "/Applications/Trae CN.app"],
    "copilot": ["~/.copilot"],
    "gemini": ["~/.gemini", "/Applications/Gemini.app"],
    "roxy agent": ["~/.roxy-agent", "/Applications/Roxy Agent.app"],
    "cursor": ["~/.cursor", "/Applications/Cursor.app"],
    "windsurf": ["~/.windsurf", "/Applications/Windsurf.app"],
    "aionclaw": ["/Applications/AionClaw.app"],
}

# GUI 型 Agent 应用：核心循环在应用进程/云端，本地仅留 Electron 容器，
# 静态目录无法证明 R1+R2+R3；经应用身份核验后按 confirmed_agent_app 登记
CONFIRMED_GUI_AGENTS = {
    "deepseek harness": "DeepSeek Harness 为智能体驾驭（Harness）应用；本地仅存 Electron 容器 dsh-desktop，核心规划与执行闭环在应用进程内",
    "muse": "Muse 为智能体应用；本机存在 ChromeBridge（chrome-native-host.py + host/）作为浏览器动作执行桥，核心决策在应用进程内",
    "claude": "Claude 具备智能体形态（Claude Code 编码智能体 / 桌面 Agent 模式；应用包内置 github-mcp-server、office365-mcp 与 node-pty 执行环境）。本机已安装桌面版但未启动登录，尚无本地会话与 claude CLI",
}


def _entries(roots: List[str]) -> Dict[str, List[str]]:
    """只读收集根目录一层条目名与常见二级路径，不读取任何文件内容。"""
    names: List[str] = []
    for root in roots:
        p = os.path.expanduser(root)
        if not os.path.exists(p):
            continue
        if os.path.isdir(p):
            try:
                names.extend(os.listdir(p))
            except OSError:
                pass
        else:
            names.append(os.path.basename(p))
    return {"names": names, "roots": roots}


def _match_rule(patterns: List[str], names: List[str], roots: List[str]) -> List[str]:
    hits: List[str] = []
    for pat in patterns:
        if "/" in pat:
            for root in roots:
                full = os.path.join(os.path.expanduser(root), pat)
                if os.path.exists(full):
                    hits.append(pat)
                    break
        else:
            for n in names:
                if fnmatch.fnmatch(n.lower(), pat.lower()):
                    hits.append(n)
                    break
    return hits


def evaluate(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """对一个候选应用执行规则判定，返回证据与结论（不写任何状态）。"""
    name = candidate["name"]
    key = name.lower()
    hits = {}
    evidence: List[str] = []
    for rule, patterns in RULE_PATTERNS.items():
        found = _match_rule(patterns, _entries(candidate["roots"])["names"], candidate["roots"])
        hits[rule] = found
        evidence.extend(found[:6])

    # 存在性认定：至少有一个 roots / app_paths / cli 命中
    present = any(os.path.exists(os.path.expanduser(p)) for p in
                  candidate["roots"] + candidate["app_paths"] + candidate["cli"])
    if not present:
        return {"name": name, "verdict": "absent", "present": False, "hits": hits, "reason": "本机未安装"}

    if key in REJECTED:
        return {"name": name, "verdict": "rejected", "present": True, "hits": hits,
                "evidence": evidence, "reason": REJECTED[key]}

    core = all(hits[r] for r in ("R1_task_loop", "R2_model_control", "R3_tools"))
    if core:
        return {"name": name, "verdict": "verified_by_evidence", "present": True,
                "hits": hits, "evidence": evidence,
                "reason": "命中智能体三要素：任务循环(R1) + 模型控制(R2) + 工具能力(R3)"}

    if key in CONFIRMED_GUI_AGENTS:
        return {"name": name, "verdict": "confirmed_agent_app", "present": True,
                "hits": hits, "evidence": evidence, "reason": CONFIRMED_GUI_AGENTS[key]}

    return {"name": name, "verdict": "uncertain", "present": True, "hits": hits,
            "evidence": evidence, "reason": "静态证据未同时满足 R1+R2+R3，不予登记"}


def scan() -> Dict[str, Any]:
    """执行规则扫描，返回逐应用判定与定义说明（含被排除应用的理由）。"""
    evals = [evaluate(c) for c in CANDIDATES]
    known = {c["name"].lower() for c in CANDIDATES}
    for key, paths in REJECTED_PATHS.items():
        if key in known:
            continue
        if any(os.path.exists(os.path.expanduser(p)) for p in paths):
            evals.append({
                "name": REJECTED_DISPLAY.get(key, key),
                "verdict": "rejected",
                "present": True,
                "hits": {},
                "evidence": [],
                "reason": REJECTED[key],
            })
    return {
        "definition": DEFINITION,
        "rules": list(RULE_PATTERNS.keys()),
        "evaluations": evals,
        "accepted": [e["name"] for e in evals
                     if e["verdict"] in ("verified_by_evidence", "confirmed_agent_app")],
        "rejected": [{"name": e["name"], "reason": e.get("reason", "")}
                     for e in evals if e["verdict"] == "rejected"],
    }
