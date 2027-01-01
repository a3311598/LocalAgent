"""LocalAgent 纯代码递归自我改进（RSI）元层。

完全离线：不调用任何外部智能体、不发起任何网络请求、不加载 Ollama / Hermes
等本地或云端模型。只用纯 Python 与自建 NumPy MLP 实现三层递归闭环：

1. 技能/算子自合成：从任务描述解析领域与槽位，用纯代码组合器现场合成新产物规则，
   以两组不同参数做反写死验证，通过后才注册为技能。
2. 需求访谈自生成：缺必要槽位时由领域模式自动构造澄清问题，而不是固定话术。
3. 元学习自改进：在留出样本上以坐标搜索改进自己的增量训练超参（epochs / lr /
   weight_decay / 门禁阈值），达标才写回 data/rsi_meta.json 并递增代次；
   改进后的策略用于下一次技能合成与训练，形成递归改进。

所有产物写入都经运行时审批队列，代码生成只来自白名单静态模板组合。
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
META_FILE = os.path.join(DATA_DIR, "rsi_meta.json")
HISTORY_FILE = os.path.join(DATA_DIR, "rsi_history.jsonl")

DEFAULT_LEARNER: Dict[str, Any] = {
    "epochs": 45,
    "lr": 0.002,
    "weight_decay": 0.002,
    "gate_train": 0.96,
    "gate_holdout": 0.60,
    "gate_base": 0.95,
}

# ---------- 领域与意图解析（纯代码，无 LLM、无网络） ----------

CREATE_VERBS = ("开发", "做", "写", "生成", "创建", "制作", "搭建", "实现", "build", "create", "make", "develop", "write")
ARTIFACT_RULES = [
    ("chrome_ext", ("chrome", "浏览器插件", "浏览器扩展", "谷歌插件", "谷歌浏览器插件", "extension", "manifest", "插件", "扩展")),
    ("html_page", ("网页", "html", "页面", "静态网站", "落地页")),
    ("py_script", ("python脚本", "py脚本", "脚本工具", "自动化脚本", "小工具")),
]

EXT_TYPES = [
    {"value": "popup_tool", "label": "弹出面板工具（点击图标打开Popup）"},
    {"value": "page_note", "label": "网页笔记（在当前页面记录/导出）"},
    {"value": "tab_manager", "label": "标签页管理（统计/整理标签）"},
    {"value": "quick_search", "label": "快捷搜索（选中文字一键搜索）"},
    {"value": "content_blocker", "label": "页面元素隐藏（按规则隐藏广告/节点）"},
]

SLOT_QUESTIONS = {
    "ext_type": ("你想开发哪种类型的 Chrome 插件？", EXT_TYPES),
    "name": ("给这个产物起什么名字？", None),
    "feature": ("它具体要实现什么功能？", None),
    "dir": ("保存到哪个目录？（默认项目内 rsi_output/）", None),
}


DEFAULT_OUT_DIR = os.path.join(BASE, "rsi_output")


def _safe_dir(path: str) -> str:
    """产物只允许落在用户目录或项目目录内，禁止路径穿越；默认写项目内 rsi_output/。"""
    home = os.path.expanduser("~")
    p = os.path.abspath(os.path.expanduser(path or DEFAULT_OUT_DIR))
    roots = (home, BASE)
    if not any(p == root or p.startswith(root + os.sep) for root in roots):
        raise ValueError("输出目录超出允许范围（仅限用户目录或项目目录内）")
    return p


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "-", (name or "").strip()).strip("-")
    return s[:40] or "my-extension"


def _balanced(code: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: List[str] = []
    for ch in code:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return not stack


# ---------- 纯代码产物组合器（白名单静态模板） ----------

def _build_chrome_ext(slots: Dict[str, Any]) -> Dict[str, Any]:
    name = str(slots.get("name") or "我的插件").strip()
    etype = str(slots.get("ext_type") or "popup_tool")
    feature = str(slots.get("feature") or name).strip()
    slug = _slug(name)
    perms = ["storage"]
    if etype == "tab_manager":
        perms.append("tabs")
    if etype == "quick_search":
        perms.extend(["activeTab", "contextMenus"])
    if etype == "content_blocker":
        perms.extend(["activeTab", "scripting"])
    if etype == "page_note":
        perms.extend(["activeTab", "storage"])

    manifest = {
        "manifest_version": 3,
        "name": name,
        "version": "1.0.0",
        "description": feature,
        "permissions": perms,
        "action": {"default_popup": "popup.html", "default_title": name},
    }
    popup_html = (
        '<!doctype html>\n<html lang="zh-CN">\n<head><meta charset="utf-8">'
        '<title>%s</title><style>body{font:14px system-ui;padding:14px;min-width:220px}'
        'button{margin-top:8px;padding:6px 12px}</style></head>\n'
        '<body><h3>%s</h3><p>%s</p><input id="q" placeholder="输入内容">'
        '<button id="run">执行</button><pre id="out"></pre>'
        '<script src="popup.js"></script></body>\n</html>\n'
    ) % (name, name, feature)
    popup_js = (
        'const out = document.getElementById("out");\n'
        'document.getElementById("run").addEventListener("click", () => {\n'
        '  const q = document.getElementById("q").value.trim();\n'
        '  if (!q) { out.textContent = "请先输入内容"; return; }\n'
        '  chrome.storage.local.get({"%s": []}, (d) => {\n'
        '    const list = d["%s"].concat([q]);\n'
        '    chrome.storage.local.set({"%s": list}, () => {\n'
        '      out.textContent = "已记录 " + list.length + " 条：\\n" + list.join("\\n");\n'
        '    });\n'
        '  });\n'
        '});\n'
    ) % (slug, slug, slug)
    files = {
        "manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        "popup.html": popup_html,
        "popup.js": popup_js,
    }
    if etype == "content_blocker":
        files["content.js"] = (
            'const rules = ["ads", "advertisement", "banner"];\n'
            'document.querySelectorAll("[class*=ad], [id*=ad]").forEach((el) => {\n'
            '  if (rules.some((r) => (el.className + " " + el.id).toLowerCase().includes(r))) {\n'
            '    el.style.display = "none";\n'
            '  }\n'
            '});\n'
        )
        files["manifest.json"] = json.dumps({**manifest, "content_scripts": [
            {"matches": ["<all_urls>"], "js": ["content.js"], "run_at": "document_idle"}
        ]}, ensure_ascii=False, indent=2) + "\n"
    elif etype == "tab_manager":
        files["background.js"] = (
            'chrome.action.onClicked.addListener(() => {\n'
            '  chrome.tabs.query({}, (tabs) => {\n'
            '    console.log("当前标签页数：" + tabs.length);\n'
            '  });\n'
            '});\n'
        )
    elif etype == "quick_search":
        files["background.js"] = (
            'chrome.contextMenus.create({id: "%s", title: "快捷搜索：%%s", contexts: ["selection"]});\n'
            'chrome.contextMenus.onClicked.addListener((info) => {\n'
            '  if (info.menuItemId === "%s" && info.selectionText) {\n'
            '    chrome.tabs.create({url: "https://www.google.com/search?q=" + encodeURIComponent(info.selectionText)});\n'
            '  }\n'
            '});\n'
        ) % (slug, slug)
    files["README.md"] = (
        "# %s\n\n%s\n\n## 安装（纯本地，无需联网）\n"
        "1. 打开 Chrome → `chrome://extensions`\n"
        "2. 开启「开发者模式」→「加载已解压的扩展程序」\n"
        "3. 选择本目录\n"
    ) % (name, feature)
    return {"files": files, "entry": "manifest.json", "kind": "Chrome MV3 插件"}


def _build_html_page(slots: Dict[str, Any]) -> Dict[str, Any]:
    name = str(slots.get("name") or "我的页面").strip()
    feature = str(slots.get("feature") or name).strip()
    html = (
        '<!doctype html>\n<html lang="zh-CN">\n<head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>%s</title><style>body{font:16px system-ui;margin:40px auto;max-width:720px;line-height:1.7}'
        'h1{margin-bottom:8px}</style></head>\n<body><h1>%s</h1><p>%s</p></body>\n</html>\n'
    ) % (name, name, feature)
    return {"files": {"index.html": html}, "entry": "index.html", "kind": "静态网页"}


def _build_py_script(slots: Dict[str, Any]) -> Dict[str, Any]:
    name = str(slots.get("name") or "my_tool").strip()
    feature = str(slots.get("feature") or name).strip()
    slug = _slug(name).replace("-", "_")
    code = (
        '#!/usr/bin/env python3\n"""%s"""\nimport sys\n\n'
        'def main():\n    args = sys.argv[1:]\n'
        '    print("%s: " + ", ".join(args) if args else "%s")\n\n'
        'if __name__ == "__main__":\n    main()\n'
    ) % (feature, name, feature)
    return {"files": {slug + ".py": code}, "entry": slug + ".py", "kind": "Python 脚本"}


BUILDERS = {
    "chrome_ext": _build_chrome_ext,
    "html_page": _build_html_page,
    "py_script": _build_py_script,
}


def verify_artifact(domain: str, slots: Dict[str, Any]) -> Dict[str, Any]:
    """反写死验证：两组不同参数必须生成不同且静态合法的产物；不执行生成的代码。"""
    builder = BUILDERS[domain]
    probe_a = dict(slots)
    probe_a.update({"name": "RSI验证A", "feature": "功能A示例", "ext_type": "popup_tool"})
    probe_b = dict(slots)
    probe_b.update({"name": "RSI验证B", "feature": "功能B示例", "ext_type": "tab_manager"})
    out_a = builder(probe_a)
    out_b = builder(probe_b)
    if out_a["files"] == out_b["files"]:
        raise ValueError("反写死验证失败：两组不同参数生成了相同产物")
    for out in (out_a, out_b):
        files = out["files"]
        if not files or out["entry"] not in files:
            raise ValueError("产物缺少入口文件")
        for fn, content in files.items():
            if ".." in fn or os.path.isabs(fn):
                raise ValueError("非法文件路径")
            if len(content) > 20000:
                raise ValueError("单个产物文件过大")
            if any(bad in content for bad in ("eval(", "new Function(", "os.system(", "subprocess.")):
                raise ValueError("产物包含禁止的动态执行调用")
            if fn.endswith(".json"):
                obj = json.loads(content)
                if fn == "manifest.json" and (obj.get("manifest_version") != 3 or not obj.get("name")):
                    raise ValueError("manifest.json 缺少 MV3 必填字段")
            if fn.endswith(".js") and not _balanced(content):
                raise ValueError("JS 括号不配对：" + fn)
    return {"verified": True, "probes": 2, "files": len(out_a["files"]), "kind": out_a["kind"]}


class TaskAnalyzer:
    """纯代码任务解析：只在明确的「开发/生成某类产物」语句上触发，不劫持闲聊。"""

    @staticmethod
    def analyze(text: str) -> Optional[Dict[str, Any]]:
        t = (text or "").strip()
        low = t.lower()
        if not t or len(t) > 200:
            return None
        has_verb = any(v in low for v in CREATE_VERBS)
        domain = None
        matched = ""
        for key, words in ARTIFACT_RULES:
            for w in words:
                if w in low and len(w) >= len(matched):
                    domain, matched = key, w
        if not domain or not has_verb:
            return None
        slots: Dict[str, Any] = {"domain": domain, "orig": t}
        # 名称：优先引号内，其次「叫/名为/名称」
        m = re.search(r"[「『\"'《]([^」』\"'》]{1,40})[」』\"'》]", t)
        if m:
            slots["name"] = m.group(1).strip()
        else:
            m = re.search(r"(?:叫|名为|名称[是为]?)\s*([^\s，,。；;]{1,30})", t)
            if m:
                slots["name"] = m.group(1).strip()
        for et in EXT_TYPES:
            kw = {"popup_tool": ("弹出", "popup", "面板"), "page_note": ("笔记", "备注"),
                  "tab_manager": ("标签", "tab"), "quick_search": ("搜索", "选中"),
                  "content_blocker": ("广告", "拦截", "隐藏")}[et["value"]]
            if any(k in low for k in kw):
                slots["ext_type"] = et["value"]
                break
        m = re.search(r"(?:功能[是为]?|实现|用来)\s*([^，,。；;]{2,60})", t)
        if m:
            slots["feature"] = m.group(1).strip()
        m = re.search(r"(?:保存到|输出到|放在|目录[是为]?)\s*([^\s，,。；;]+)", t)
        if m:
            slots["dir"] = m.group(1).strip()
        return slots


class RecursiveSelfImprover:
    def __init__(self, evolver, tools, settings=None):
        self.evolver = evolver
        self.tools = tools
        self.settings = settings
        self._lock = threading.RLock()
        self.pending: Dict[str, Any] = {}
        self.meta = self._load_meta()
        self._register_build_tool()

    # ---------- 元状态持久化 ----------

    def _load_meta(self) -> Dict[str, Any]:
        os.makedirs(DATA_DIR, exist_ok=True)
        try:
            with open(META_FILE, "r", encoding="utf-8") as f:
                m = json.load(f)
            if not isinstance(m, dict):
                raise ValueError("bad meta")
        except Exception:
            m = {}
        m.setdefault("generation", 0)
        m.setdefault("learner", dict(DEFAULT_LEARNER))
        for k, v in DEFAULT_LEARNER.items():
            m["learner"].setdefault(k, v)
        m.setdefault("operators", {})
        m.setdefault("composed", [])
        m.setdefault("history", [])
        return m

    def _save_meta(self) -> None:
        with open(META_FILE, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

    def _append_history(self, rec: Dict[str, Any]) -> None:
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "generation": self.meta["generation"],
                "learner": dict(self.meta["learner"]),
                "operators": dict(self.meta["operators"]),
                "composed_rules": len(self.meta["composed"]),
                "history_count": len(self.meta["history"]),
                "recent_history": self.meta["history"][-5:],
                "offline_only": True,
                "external_agents": False,
                "external_api": False,
            }

    # ---------- 注册受控写产物工具（走审批） ----------

    def _register_build_tool(self):
        if self.tools is None or "rsi_build" in self.tools.tools:
            return
        def _write_artifacts(args: Dict[str, Any]) -> Dict[str, Any]:
            d = _safe_dir(str(args.get("dir") or DEFAULT_OUT_DIR))
            files = args.get("files") or {}
            if not isinstance(files, dict) or not files:
                raise ValueError("没有可写入的产物文件")
            os.makedirs(d, exist_ok=True)
            written = []
            for fn, content in files.items():
                if ".." in fn or os.path.isabs(fn) or len(str(content)) > 20000:
                    raise ValueError("非法产物文件：" + str(fn))
                fp = os.path.join(d, fn)
                with open(fp, "w", encoding="utf-8") as f:
                    f.write(str(content))
                written.append(fp)
            return {"ok": True, "dir": d, "files": written, "count": len(written),
                    "kind": args.get("kind") or "本地产物",
                    "name": args.get("name") or args.get("kind") or "本地产物",
                    "entry": args.get("entry")}

        self.tools._reg("rsi_build", "RSI 自合成产物：在审批通过后写入本地文件",
                        ["dir", "files", "kind"], True, _write_artifacts, category="rsi")

    # ---------- 需求访谈与路由 ----------

    def has_pending(self, sid: Optional[str]) -> bool:
        return bool(sid and self.pending.get(sid))

    @staticmethod
    def _missing_slots(domain: str, slots: Dict[str, Any]) -> List[str]:
        needed = (["ext_type", "name", "feature"] if domain == "chrome_ext"
                  else ["name", "feature"])
        return [k for k in needed if not slots.get(k)]

    # 「不要一直问我」时的兜底默认值（纯代码内置，不联网猜测）
    _DEFAULT_FEATURES = {
        "chrome_ext": ("我的Chrome插件", "工具栏弹出面板：展示名称与说明，提供一个可直接点击的基础交互按钮"),
        "html_page": ("我的网页", "单文件网页：浏览器直接打开即可使用，界面简洁、带基本交互与使用说明"),
        "py_script": ("我的脚本", "单文件脚本：命令行直接运行并输出结果"),
    }

    @classmethod
    def _apply_defaults(cls, domain: str, slots: Dict[str, Any]) -> None:
        name, feature = cls._DEFAULT_FEATURES.get(domain, ("我的产物", "按最常见的用法实现基础功能"))
        slots.setdefault("name", name)
        slots.setdefault("feature", feature)
        if domain == "chrome_ext":
            slots.setdefault("ext_type", "popup_tool")

    def _ask_slot(self, sid: str, slot: str, slots: Dict[str, Any]) -> Dict[str, Any]:
        question, options = SLOT_QUESTIONS[slot]
        self.pending[sid] = {"slots": slots, "slot": slot, "at": time.time()}
        text = question + ("\n可选：" + "；".join("%s %s" % (i + 1, o["label"])
                                            for i, o in enumerate(options)) if options else "")
        text += "\n回复「取消」放弃。"
        return {"status": "clarify", "session_id": sid, "reply": text,
                "decision": {"intent": "tool", "tool": "rsi_build", "template": "none",
                             "source": "rsi_clarify", "rsi_slot": slot}}

    def route(self, text: str, sid: Optional[str], loop=None) -> Optional[Dict[str, Any]]:
        """返回 None 表示不接管；否则返回要发给会话的响应字典。"""
        with self._lock:
            if sid and self.pending.get(sid):
                return self._answer_pending(text, sid, loop)
            slots = TaskAnalyzer.analyze(text)
            if slots is None:
                return None
            return self._route_or_defaults(slots, sid, loop, text=text)

    def _route_or_defaults(self, slots: Dict[str, Any], sid: Optional[str], loop=None,
                           text: str = "") -> Dict[str, Any]:
        """缺槽位时：会话开了「不要问我」→ 用内置默认值直接合成；否则逐项追问。"""
        domain = slots["domain"]
        missing = self._missing_slots(domain, slots)
        if missing:
            no_ask = bool(loop is not None and getattr(loop, "sctx", None)
                          and sid and loop.sctx.no_ask(sid))
            if no_ask:
                self._apply_defaults(domain, slots)
                cand = self._name_from_text(text)
                if cand:
                    slots["name"] = cand
            else:
                return self._ask_slot(sid or "", missing[0], slots)
        return self._synthesize(slots, sid, loop)

    @staticmethod
    def _name_from_text(text: str) -> str:
        """「不要一直问我，直接帮我生成一个贪吃蛇网页小游戏」→「贪吃蛇网页小游戏」。"""
        t = str(text or "")
        t = re.sub(r"不要[^，。,！!？?]{0,8}问[^，。,！!？?]*|别[^，。,！!？?]{0,6}问[^，。,！!？?]*"
                   r"|不用(再)?问|少问(点)?|参考类似作品|参考别的|你看着办|看着办|自己决定", "，", t)
        t = re.sub(r"直接(帮我|帮忙|做|生成|写|开发|创建|搞)?", "", t)
        t = re.sub(r"(?:请|帮我|帮忙)", "", t)
        t = t.strip(" ，,。.！!？?：:、")
        t = re.sub(r"^(?:生成一个|开发一个|创建一个|写一个|做一个|搞一个|做个|写个|生成|开发|创建|做|写|搞|来一个)+", "", t)
        t = re.sub(r"^(?:一个|一款|个|款)", "", t)
        t = t.strip(" ，,。.！!？?：:、")
        if 2 <= len(t) <= 16:
            return t
        return ""

    def _answer_pending(self, text: str, sid: str, loop=None) -> Dict[str, Any]:
        p = self.pending.get(sid)
        if time.time() - p.get("at", 0) > 1200:
            self.pending.pop(sid, None)
            return None
        t = (text or "").strip()
        if t in ("取消", "算了", "不要了", "cancel"):
            self.pending.pop(sid, None)
            return {"status": "ok", "session_id": sid, "reply": "好的，已取消本次产物生成。",
                    "decision": {"intent": "chat", "tool": "none", "template": "none", "source": "rsi_cancel"}}
        slot = p["slot"]
        slots = dict(p["slots"])
        # 会话内说过「不要问我」→ 不再逐项追问，缺的槽位用内置默认值直接合成
        no_ask = bool(loop is not None and getattr(loop, "sctx", None)
                      and (loop.sctx.no_ask(sid) or loop.sctx.detect_no_ask(text)))
        if no_ask:
            self.pending.pop(sid, None)
            self._apply_defaults(slots["domain"], slots)
            return self._synthesize(slots, sid, loop)
        options = SLOT_QUESTIONS[slot][1]
        if options:
            picked = None
            if t.isdigit() and 1 <= int(t) <= len(options):
                picked = options[int(t) - 1]["value"]
            else:
                kwmap = {"popup_tool": ("弹出", "popup", "面板"), "page_note": ("笔记", "备注"),
                         "tab_manager": ("标签", "tab"), "quick_search": ("搜索", "选中"),
                         "content_blocker": ("广告", "拦截", "隐藏")}
                for o in options:
                    if o["value"] in t or any(k in t.lower() for k in kwmap[o["value"]]):
                        picked = o["value"]
                        break
            if picked is None:
                return self._ask_slot(sid, slot, slots)
            slots[slot] = picked
        else:
            val = re.sub(r"^(?:叫|名为|名称[是为]?|保存到|输出到|放在|目录[是为]?)\s*", "", t).strip("「」『』\"'")
            if not val or len(val) > 60:
                return self._ask_slot(sid, slot, slots)
            slots[slot] = val
        self.pending.pop(sid, None)
        missing = self._missing_slots(slots["domain"], slots)
        if missing:
            return self._ask_slot(sid, missing[0], slots)
        return self._synthesize(slots, sid, loop)

    # ---------- 合成 → 验证 → 自训练 → 元改进 → 审批执行 ----------

    def _synthesize(self, slots: Dict[str, Any], sid: Optional[str], loop=None) -> Dict[str, Any]:
        domain = slots["domain"]
        try:
            v = verify_artifact(domain, slots)
        except Exception as e:
            return {"status": "ok", "session_id": sid,
                    "reply": "反写死验证未通过，未写入技能也未生成文件：%s" % e,
                    "decision": {"intent": "tool", "tool": "rsi_build", "template": "none",
                                 "source": "rsi_verify_failed"}}
        out = BUILDERS[domain](slots)
        target_dir = _safe_dir(slots.get("dir") or DEFAULT_OUT_DIR)
        # 记录自合成算子
        op_key = domain + (":" + str(slots.get("ext_type")) if domain == "chrome_ext" else "")
        ops = self.meta["operators"]
        ops.setdefault(op_key, {"uses": 0, "success": 0})
        ops[op_key]["uses"] += 1

        # 1) 纯代码自训练：把这次自合成的新技能写进最小 LLM 的 tool 头
        tool_label = "skill_rsi_" + domain
        templates = (
            ["开发谷歌浏览器插件", "开发Chrome插件", "帮我写一个浏览器插件",
             "生成一个Chrome扩展", "创建一个谷歌插件", "做个浏览器插件"]
            if domain == "chrome_ext" else
            ["生成一个%s" % domain, "帮我写一个%s" % domain, "创建%s" % domain]
        )
        train_texts = list(templates)
        if slots.get("orig"):
            train_texts.append(slots["orig"])
        train_texts = [x for x in dict.fromkeys(train_texts) if x.strip()]
        holdout_texts = ["请帮我开发一个%s" % ("Chrome 插件" if domain == "chrome_ext" else domain),
                         "写一个%s给我" % ("浏览器扩展" if domain == "chrome_ext" else domain)]
        learner = dict(self.meta["learner"])
        train_rep = self.evolver.evolve_model(tool_label, train_texts, holdout_texts,
                                              persist_replay=True, learner=learner)
        spec = {
            "tool_name": tool_label, "description": "RSI 自合成的%s生成技能" % out["kind"],
            "blueprint_id": "rsi_composed_" + domain, "param_kind": "rsi_artifact",
            "default_args": {"domain": domain}, "test_args": [{"domain": domain}],
            "cache_ttl": 0, "keywords": ["插件", "扩展", "网页", "脚本", "开发", "生成"],
            "exclude_any": [], "pipeline": [], "verify": {},
            "requires_approval": True, "local_first": False, "resource": "pure_code",
            "required_args": [], "override_tools": [], "slot_pool": [],
            "train_texts": train_texts, "holdout_texts": holdout_texts,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rsi_generation": self.meta["generation"],
        }
        self.evolver.skills[tool_label] = spec
        self.evolver._save_skill(spec)

        # 2) 元改进：用验证反馈改进自己的训练超参（递归层）
        meta_rep = self.meta_improve(train_texts, holdout_texts)
        if train_rep.get("status") == "committed":
            ops[op_key]["success"] += 1
        self.meta["composed"].append({
            "at": time.strftime("%Y-%m-%d %H:%M:%S"), "operator": op_key,
            "slots": {k: v for k, v in slots.items() if k != "orig"},
            "train_status": train_rep.get("status"), "verify": v,
        })
        self.meta["composed"] = self.meta["composed"][-40:]
        self._save_meta()

        prefix = (
            "RSI 第 %d 代：纯代码自合成「%s」规则（%s），反写死验证 %d 组通过；"
            "增量训练 %s，元学习超参 %s。\n"
        ) % (self.meta["generation"], out["kind"], op_key, v["probes"],
             train_rep.get("status"), meta_rep.get("note", "保持"))

        # 3) 走统一审批队列执行文件写入
        args = {"dir": target_dir, "files": out["files"], "kind": out["kind"],
                "name": slots.get("name") or out["kind"], "entry": out.get("entry")}
        if loop is not None:
            ap = loop.approvals.create(
                "rsi_build", args, sid,
                "RSI 已自合成 %s，将写入 %d 个文件到 %s" % (out["kind"], len(out["files"]), target_dir),
                {"session_id": sid,
                 "decision": {"intent": "tool", "tool": "rsi_build", "template": "none", "source": "rsi"},
                 "slots": args, "args": args, "tool": "rsi_build", "prefix": prefix},
            )
            decided = loop.maybe_auto_approve(ap, "rsi_build")
            if decided:
                return {"status": "auto_approved", "session_id": sid, "approval": decided,
                        "decision": {"intent": "tool", "tool": "rsi_build", "template": "none", "source": "rsi"}}
            return {"status": "pending_approval", "session_id": sid, "approval": ap,
                    "decision": {"intent": "tool", "tool": "rsi_build", "template": "none", "source": "rsi"}}
        return {"status": "ok", "session_id": sid, "reply": prefix + "需审批后写入。",
                "decision": {"intent": "tool", "tool": "rsi_build", "template": "none", "source": "rsi"}}

    def meta_improve(self, train_texts: Optional[List[str]] = None,
                     holdout_texts: Optional[List[str]] = None) -> Dict[str, Any]:
        """纯代码元学习：在留出泛化集与基础语料上搜索更好的训练超参并采纳。"""
        try:
            import numpy as np
            from train.corpus import build_corpus
        except Exception as e:
            return {"improved": False, "note": "元学习数据不可用：%s" % e}
        inf = self.evolver.inference
        base = build_corpus()
        # 以当前已学技能样本 + 基础语料做留出评估，纯本地内存计算
        eval_texts = list(holdout_texts or [])
        for s in self.evolver.skills.values():
            eval_texts.extend(list(s.get("holdout_texts") or [])[:2])
        if not eval_texts:
            return {"improved": False, "note": "暂无留出样本，保持当前超参"}
        labels = inf.idx2label
        old_idx = labels["tool"]
        X = inf.tok.encode_batch([s["text"] for s in base])
        y = {k: np.array([{v: i for i, v in enumerate(labels[k])}.get(s[k], 0)
                          for s in base], dtype=np.int64) for k in labels}
        cur = self.meta["learner"]
        base_score = self._score_config(inf, X, y, cur, eval_texts)
        candidates = []
        for dlr, dep, dwd in [(-0.0004, -10, 0.0), (-0.0004, 10, 0.0008),
                              (0.0004, -10, -0.0008), (0.0004, 10, 0.0),
                              (0.0, 0, -0.0008), (0.0, 0, 0.0008)]:
            c = dict(cur)
            c["lr"] = round(max(0.0008, min(0.005, c["lr"] + dlr)), 5)
            c["epochs"] = max(20, min(70, c["epochs"] + dep))
            c["weight_decay"] = round(max(0.0004, min(0.006, c["weight_decay"] + dwd)), 5)
            candidates.append(c)
        best_cfg, best_score = cur, base_score
        for c in candidates:
            sc = self._score_config(inf, X, y, c, eval_texts)
            if sc > best_score + 0.002:
                best_cfg, best_score = c, sc
        improved = best_cfg is not cur
        before = dict(cur)
        if improved:
            self.meta["generation"] += 1
            self.meta["learner"] = best_cfg
            self._save_meta()
        rec = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "generation": self.meta["generation"],
               "improved": improved, "before": before, "after": dict(self.meta["learner"]),
               "score_before": round(base_score, 4), "score_after": round(best_score, 4),
               "holdout_samples": len(eval_texts)}
        self.meta["history"].append(rec)
        self.meta["history"] = self.meta["history"][-40:]
        self._save_meta()
        self._append_history(rec)
        return {"improved": improved, "generation": self.meta["generation"],
                "score_before": round(base_score, 4), "score_after": round(best_score, 4),
                "note": "已自改进训练超参" if improved else "当前超参已最优，保持不变"}

    @staticmethod
    def _score_config(inf, X, y, cfg, eval_texts) -> float:
        """在副本上试训并评分：基础不退化 + 留出新句式的工具意图置信度，绝不改动线上权重。"""
        import numpy as np
        net = inf.net.clone()
        net.fit(X, y, epochs=int(cfg["epochs"]), batch_size=32,
                lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]), verbose=False)
        base_acc = float(np.mean(np.argmax(net.forward(X)["tool"], axis=1) == y["tool"]))
        ex = inf.tok.encode_batch(eval_texts)
        pr = net.forward(ex)["intent"]
        tool_idx = inf.idx2label["intent"].index("tool")
        tool_conf = float(np.mean(pr[:, tool_idx]))
        return 0.8 * base_acc + 0.2 * tool_conf
