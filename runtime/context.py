"""会话上下文记忆与指代消解（纯代码，零网络、零外部模型）。

解决两类问题：
1. 上下文不关联：把每轮真实执行过的实体（城市/主题/应用/网址/算式/文件）
   与 RSI 自合成产物记进会话状态，后续短句、代词（它/那个/刚才生成的）
   可以按最近实体解析改写后再决策；
2. 产物续聊：刚生成的贪吃蛇说「打开一下游戏」「好了没有」不再当成本机
   应用去扫描，而是直接命中刚写入的产物文件。

所有状态只保存在进程内存，随「清空会话」一并清除。
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional

# 代词 / 回指表达式
_PRON_RE = re.compile(
    r"它(们|俩)?|他们|她们|它们|那个|这个|此(前|前)?|上述|"
    r"刚才(说|提到|查|问|做|写|生成|学的)?(的|那个)?|刚刚(说|提到|生成|写)?(的)?|"
    r"前面(提到|说)?的|上面(提到|说)?的"
)
# 打开/运行类动词（判定「打开一下游戏」指向产物）
_OPEN_VERB_RE = re.compile(
    r"打开|运行|启动|拉起|玩(一?下|一下)?|跑(一?下|起来)?|试试|open|run|play|launch", re.I)
# 「别再问我，直接做」类指令
_NO_ASK_RE = re.compile(
    r"不要(一直|再|老)问|别(一直|再|老)问|不用(再)?问|不要问我|别再问我|"
    r"自己决定|你看着办|看着办|直接做|直接生成|直接写|直接开发|"
    r"自己想|自己查|参考类似|参考别的|别啰嗦|少问(点)?")
# 「好了吗 / 完成了没有」类进度追问
_DONE_Q_RE = re.compile(
    r"好了吗|好了没有|写完了吗|写好了吗|完成了(吗|没有)?|做完了吗|做完没有|"
    r"生成好了吗|生成完了吗|怎么样了|进度")
# 具体产物词：用户话里出现这些词时必须与产物名对得上，不能拿最近产物冒名顶替
_CONCRETE_ART_WORDS = (
    "贪吃蛇", "贪食蛇", "打砖块", "弹球", "砖块", "躲避", "跑酷", "射击", "打飞机",
    "飞机大战", "太空射击", "snake", "breakout", "shooter", "插件", "网站", "网页",
    "脚本", "GUI", "工具",
)


def _bigram_overlap(name: str, text: str) -> bool:
    """产物名与用户话的 2 字片段重叠（「贪吃蛇小游戏」×「打开一下游戏」→ 命中「游戏」）。"""
    s = re.sub(r"\s+", "", str(name or ""))
    if len(s) < 2:
        return bool(s) and bool(s) in (text or "")
    grams = {s[i:i + 2] for i in range(len(s) - 1)}
    return any(g and g in (text or "") for g in grams)


class SessionContextStore:
    """每个会话保存最近实体、最近自合成产物与「不要问我」开关。"""

    def __init__(self):
        self._st: Dict[str, Dict[str, Any]] = {}

    def state(self, sid: str) -> Dict[str, Any]:
        if sid not in self._st:
            self._st[sid] = {"entities": [], "artifact": None, "no_ask": False}
        return self._st[sid]

    def clear(self, sid: str) -> None:
        self._st.pop(sid, None)

    # ---------- 记录 ----------
    def record(self, sid: str, kind: str, value: Any) -> None:
        if value is None:
            return
        value = str(value).strip()
        if not value or len(value) > 80:
            return
        st = self.state(sid)
        st["entities"] = [e for e in st["entities"] if e[1] != value] + [(kind, value)]
        del st["entities"][:-8]

    def record_tool_args(self, sid: str, tool: str, args: Optional[Dict[str, Any]]) -> None:
        """真实执行成功后，把工具参数里的实体记入上下文。"""
        a = args or {}
        for k, kind in (("city", "city"), ("topic", "topic"), ("app", "app"),
                        ("url", "url"), ("expression", "expression"), ("path", "file")):
            v = a.get(k)
            if isinstance(v, str) and v.strip() and not v.startswith("~/."):
                self.record(sid, kind, v)

    def record_artifact(self, sid: str, res: Any) -> None:
        """rsi_build 执行成功后，记录产物供「打开一下游戏 / 好了没有」续聊。"""
        if not isinstance(res, dict):
            return
        st = self.state(sid)
        files = [f for f in (res.get("files") or []) if isinstance(f, str)]
        art = {
            "dir": res.get("dir"),
            "files": files,
            "main": os.path.join(str(res.get("dir") or ""), str(res.get("entry") or ""))
            if res.get("entry") else (files[0] if files else None),
            "kind": str(res.get("kind") or "产物"),
            "name": str(res.get("name") or res.get("kind") or "产物"),
        }
        st["artifact"] = art
        self.record(sid, "artifact", art["name"])
        self.record(sid, "artifact_kind", art["kind"])

    def set_no_ask(self, sid: str, flag: bool = True) -> None:
        self.state(sid)["no_ask"] = bool(flag)

    def no_ask(self, sid: str) -> bool:
        return bool(self.state(sid).get("no_ask"))

    @staticmethod
    def detect_no_ask(text: str) -> bool:
        return bool(_NO_ASK_RE.search(text or ""))

    # ---------- 查询 ----------
    def artifact_status(self, sid: str, text: str) -> Optional[Dict[str, Any]]:
        """「好了没有 / 完成了吗」→ 返回最近产物（用于状态汇报）。"""
        art = self.state(sid).get("artifact")
        if art and _DONE_Q_RE.search(text or ""):
            return art
        return None

    def artifact_open(self, sid: str, text: str) -> Optional[Dict[str, Any]]:
        """「打开一下游戏 / 运行那个贪吃蛇」→ 命中产物；名字对不上则 None（不冒名顶替）。"""
        art = self.state(sid).get("artifact")
        if not art:
            return None
        t = (text or "").strip()
        if not _OPEN_VERB_RE.search(t):
            return None
        # 具体玩法/产物词（射击、贪吃蛇、插件……）必须与产物名对得上：
        # 「打开一下射击游戏」不能把最近的打砖块产物冒名打开
        for w in _CONCRETE_ART_WORDS:
            if w in t and not (_bigram_overlap(w, art.get("name") or "")
                               or _bigram_overlap(w, art.get("kind") or "")):
                return None
        generic = bool(re.search(r"它|那个|刚才|刚生成|刚写|刚做|产物|游戏|网页|页面|插件|脚本", t))
        kw_hit = (_bigram_overlap(art.get("name"), t) or _bigram_overlap(art.get("kind"), t)
                  or any(_bigram_overlap(os.path.splitext(os.path.basename(f))[0], t)
                         for f in art.get("files") or []))
        if not (generic or kw_hit):
            return None
        return art

    def resolve_pronoun(self, sid: str, text: str) -> Optional[Dict[str, Any]]:
        """把「它 / 那个 / 刚才查的」按最近实体改写；解析不了返回 None（不猜）。"""
        t = (text or "").strip()
        if not t or not _PRON_RE.search(t):
            return None
        ents = self.state(sid).get("entities") or []
        if not ents:
            return None
        kind, value = ents[-1]
        rewritten = _PRON_RE.sub(value, t)
        rewritten = re.sub(r"^(?:那|那么|还有|另外|再|帮我|帮忙)\s*", "", rewritten).strip(" ，,。.？?！!")
        if not rewritten or rewritten == t or rewritten == value:
            return None
        return {"kind": kind, "value": value, "text": rewritten}
