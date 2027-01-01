"""会话与线程存储（本地 JSONL，单一运行时权威状态源）。

支持：新建 / 列表 / 读取 / 清空上下文 / 压缩上下文（纯代码抽取式归纳，原消息归档）/ 删除会话。
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSIONS_DIR = os.path.join(BASE, "data", "sessions")

_CMD_RE = re.compile(
    r"(清空会话|清空上下文|清除上下文|清空对话|清空当前会话|重置对话|重新开始|新建会话|clear session|"
    r"压缩上下文|压缩会话|压缩对话|压缩一下上下文|总结上下文|摘要上下文|compact)"
)
_POLITE_RE = re.compile(r"^(?:请|帮我|帮忙|麻烦|麻烦你|给我|请问|能不能|可以|你)\s*")


class SessionStore:
    def __init__(self):
        self._lock = threading.RLock()
        os.makedirs(SESSIONS_DIR, exist_ok=True)

    def _path(self, sid: str) -> str:
        # sid 由 uuid 生成，做一次字符白名单防止路径穿越
        safe = "".join(c for c in sid if c.isalnum() or c in "-_")
        return os.path.join(SESSIONS_DIR, safe + ".jsonl")

    def _archive_path(self, sid: str) -> str:
        return self._path(sid)[:-6] + ".archive.json"

    def create(self, title: str = "新会话") -> Dict[str, Any]:
        with self._lock:
            sid = "s_" + uuid.uuid4().hex[:10]
            meta = {
                "id": sid,
                "title": title,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(self._path(sid), "w", encoding="utf-8") as f:
                f.write(json.dumps({"type": "meta", **meta}, ensure_ascii=False) + "\n")
            return meta

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            for fn in sorted(os.listdir(SESSIONS_DIR), reverse=True):
                if not fn.endswith(".jsonl"):
                    continue
                p = os.path.join(SESSIONS_DIR, fn)
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        first = f.readline()
                    d = json.loads(first)
                    if d.get("type") == "meta":
                        rec = {k: v for k, v in d.items() if k != "type"}
                        # 用文件修改时间作为最近活动时间，保证列表按最近对话排序
                        mt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p)))
                        if mt > (rec.get("updated_at") or ""):
                            rec["updated_at"] = mt
                        out.append(rec)
                except Exception:
                    pass
            out.sort(key=lambda s: s.get("updated_at") or s.get("created_at") or "", reverse=True)
            return out

    def messages(self, sid: str) -> List[Dict[str, Any]]:
        with self._lock:
            p = self._path(sid)
            if not os.path.exists(p):
                return []
            out = []
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    if d.get("type") == "message":
                        out.append({k: v for k, v in d.items() if k != "type"})
            return out

    def append(self, sid: str, role: str, content: str,
               meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            p = self._path(sid)
            if not os.path.exists(p):
                # 会话文件不存在时按当前 sid 补建（不另起新 id，避免出现无 meta 的孤儿文件）
                now = time.strftime("%Y-%m-%d %H:%M:%S")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(json.dumps({"type": "meta", "id": sid, "title": "新会话",
                                        "created_at": now, "updated_at": now}, ensure_ascii=False) + "\n")
            msg = {
                "type": "message",
                "id": "m_" + uuid.uuid4().hex[:8],
                "role": role,
                "content": content,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "meta": meta or {},
            }
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(msg, ensure_ascii=False) + "\n")
            return {k: v for k, v in msg.items() if k != "type"}

    def _rewrite(self, sid: str, keep_msgs: List[Dict[str, Any]], title: Optional[str] = None):
        p = self._path(sid)
        meta_line = ""
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                first = f.readline().strip()
            try:
                m = json.loads(first)
                if m.get("type") == "meta":
                    meta_line = json.dumps(m, ensure_ascii=False)
            except Exception:
                meta_line = ""
        if not meta_line:
            meta_line = json.dumps({"type": "meta", "id": sid, "title": title or "新会话",
                                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False)
        else:
            try:
                m = json.loads(meta_line)
                m["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                if title:
                    m["title"] = title
                meta_line = json.dumps(m, ensure_ascii=False)
            except Exception:
                pass
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(meta_line + "\n")
            for msg in keep_msgs:
                rec = {"type": "message", **{k: v for k, v in msg.items() if k != "type"}}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, p)

    def clear(self, sid: str) -> bool:
        """清空当前会话上下文（保留会话本身）。"""
        with self._lock:
            p = self._path(sid)
            if not os.path.exists(p):
                return False
            self._rewrite(sid, [])
            return True

    def delete(self, sid: str) -> bool:
        """删除整个会话（含归档文件）。"""
        with self._lock:
            p = self._path(sid)
            existed = os.path.exists(p)
            for fp in (p, self._archive_path(sid)):
                try:
                    if os.path.exists(fp):
                        os.remove(fp)
                except OSError:
                    pass
            return existed

    def exists(self, sid: str) -> bool:
        return os.path.exists(self._path(sid))

    # ---------- 上下文压缩：纯代码抽取式归纳（不调用任何大模型） ----------
    @staticmethod
    def _clip(text: str, n: int) -> str:
        t = re.sub(r"\s+", " ", (text or "").strip())
        return t if len(t) <= n else t[: n - 1] + "…"

    def _summarize(self, msgs: List[Dict[str, Any]]) -> Dict[str, Any]:
        users: List[str] = []
        assistants: List[Dict[str, Any]] = []
        for m in msgs:
            if m.get("role") == "user":
                c = (m.get("content") or "").strip()
                if c and not _CMD_RE.search(c):
                    users.append(c)
            elif m.get("role") == "assistant":
                assistants.append(m)

        topics: List[str] = []
        for u in users:
            t = _POLITE_RE.sub("", u).strip(" 。！!？?，,：:")
            t = self._clip(t, 24)
            if t and t not in topics:
                topics.append(t)
        topics = topics[-5:]

        tools: List[str] = []
        for m in assistants:
            tn = (m.get("meta") or {}).get("tool")
            if tn and tn not in ("none",) and not tn.startswith("local_knowledge"):
                if tn not in tools:
                    tools.append(tn)
        tool_counts: Dict[str, int] = {}
        for m in assistants:
            tn = (m.get("meta") or {}).get("tool")
            if tn and tn not in ("none",):
                tool_counts[tn] = tool_counts.get(tn, 0) + 1
        tool_str = "、".join("%s×%d" % (k, v) for k, v in list(tool_counts.items())[:6])

        results: List[str] = []
        for m in reversed(assistants):
            if not (m.get("meta") or {}).get("tool"):
                continue
            first = next((ln.strip() for ln in (m.get("content") or "").splitlines() if ln.strip()), "")
            if first and not first.startswith(("✅", "已按「自动审批」", "工具执行失败")):
                first = self._clip(first, 46)
                if first not in results:
                    results.append(first)
            if len(results) >= 3:
                break
        results.reverse()

        last_ans = ""
        for m in reversed(assistants):
            c = (m.get("content") or "").strip()
            if c:
                last_ans = self._clip(next((ln.strip() for ln in c.splitlines() if ln.strip()), c), 90)
                break

        last_tool = ""
        for m in reversed(assistants):
            tn = (m.get("meta") or {}).get("tool")
            if tn and tn not in ("none",) and not tn.startswith("local_knowledge"):
                last_tool = tn
                break

        n_user = sum(1 for m in msgs if m.get("role") == "user")
        n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
        lines = ["【上下文已压缩】已将之前 %d 条消息（你 %d 条 / 助手 %d 条）归纳为以下摘要，后续对话以此摘要作为上下文："
                 % (len(msgs), n_user, n_asst)]
        if topics:
            lines.append("· 讨论主题：%s" % "；".join(topics))
        if tool_str:
            lines.append("· 用过的技能/工具：%s" % tool_str)
        if results:
            lines.append("· 关键结果：")
            for r in results:
                lines.append("  - %s" % r)
        if last_ans:
            lines.append("· 最近回答：%s" % last_ans)
        if not (topics or results or last_ans):
            lines.append("· 之前没有可归纳的有效对话内容。")
        lines.append("· 原始消息已归档到本地 data/sessions/ 归档文件（不再占用当前上下文）；可继续直接提问。")
        text = "\n".join(lines)
        return {"text": text, "topics": topics, "tools": tools, "last_tool": last_tool,
                "from_messages": len(msgs)}

    def compress(self, sid: str, exclude_ids: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """把当前会话的历史消息归纳成一条摘要消息，替换原上下文；原始消息追加归档。
        exclude_ids：不参与归纳的消息 id（例如「压缩上下文」这条命令本身）。"""
        with self._lock:
            if not self.exists(sid):
                return None
            msgs = self.messages(sid)
            if exclude_ids:
                ex = set(exclude_ids)
                msgs = [m for m in msgs if m.get("id") not in ex]
            if not msgs:
                return None
            info = self._summarize(msgs)
            # 归档原始消息（最多保留最近 5 次归档）
            try:
                ap = self._archive_path(sid)
                arch: List[Any] = []
                if os.path.exists(ap):
                    with open(ap, "r", encoding="utf-8") as f:
                        arch = json.load(f) or []
                arch.append({"archived_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                             "count": len(msgs), "messages": msgs})
                with open(ap, "w", encoding="utf-8") as f:
                    json.dump(arch[-5:], f, ensure_ascii=False)
            except Exception:
                pass
            meta: Dict[str, Any] = {"compressed": True, "source": "compress",
                                    "from_messages": info["from_messages"],
                                    "topics": info["topics"]}
            if info["last_tool"]:
                meta["tool"] = info["last_tool"]  # 保留最近用过的技能，压缩后仍支持「北京呢」这类续问
            smsg = {
                "type": "message",
                "id": "m_" + uuid.uuid4().hex[:8],
                "role": "assistant",
                "content": info["text"],
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "meta": meta,
            }
            self._rewrite(sid, [smsg])
            return {k: v for k, v in smsg.items() if k != "type"}
