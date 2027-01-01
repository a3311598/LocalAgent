"""GUI 型 Agent 的辅助功能（AX）执行通道（针对 Muse 实测校准）。

可靠流程：
1. 用 CoreGraphics window-id 精确定位主聊天窗口（排除 Welcome / Log in 等子窗口）；
2. 将应用与主窗口切到前台（窗口可见时 Chromium 才会刷新画面，避免拿到过期截图）；
3. 点击输入框聚焦 → 清空草稿 → 前台粘贴；
4. 通过「实时 AX 树中出现 Send 按钮」或 OCR 确认输入框已有文字（AX 树不受遮挡重绘影响）；
5. AXPress 点击 Send（或回车）→ OCR 确认右侧出现新用户气泡；
6. 等待 `is working` 与 `•••` 打字占位消失，稳定读回左侧助手回复。

任何一步核验失败都会如实报错，绝不假报「已执行」。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional

PEEKABOO = "/opt/homebrew/bin/peekaboo"

AX_PROFILES: Dict[str, Dict[str, str]] = {
    "muse": {"app": "Muse", "window_title": "Muse", "input_label": "Message"},
}

CHROME_NOISE = (
    "Search", "Main chat", "Side chats", "Call", "Invite", "Notifications",
    "Message", "Space", "Feed", "Ideas", "Start a finance goal",
)


def available() -> bool:
    return os.path.isfile(PEEKABOO) and os.access(PEEKABOO, os.X_OK)


def profile_for(agent_id: str) -> Optional[Dict[str, str]]:
    key = str(agent_id or "").lower().replace(" ", "_")
    return AX_PROFILES.get(key)


def _peekaboo(*args: str, timeout: int = 35, strict: bool = True) -> Dict[str, Any]:
    cp = subprocess.run([PEEKABOO, *args, "--json"], capture_output=True, text=True,
                        timeout=timeout, check=False)
    try:
        d = json.loads(cp.stdout)
    except Exception:
        if not strict:
            return {}
        raise RuntimeError("peekaboo %s 失败: %s" % (args[0], (cp.stderr or cp.stdout or "")[:300]))
    if strict and d.get("success") is False:
        raise RuntimeError("peekaboo %s: %s" % (
            args[0], json.dumps(d.get("data") or d.get("error"), ensure_ascii=False)[:300]))
    return d


def _find_main_window_id(app: str, window_title: str) -> Optional[str]:
    """精确匹配主聊天窗口（优先完全同名且面积最大），避开 Welcome / Log in / 无标题窗口。"""
    try:
        d = _peekaboo("window", "list", "--app", app, timeout=15, strict=False)
    except Exception:
        return None
    wins = [w for w in (((d.get("data") or {}).get("windows")) or [])
            if w.get("is_on_screen", True) and (w.get("bounds") or {}).get("width", 0) >= 400]
    if not wins:
        wins = [w for w in (((d.get("data") or {}).get("windows")) or [])
                if (w.get("bounds") or {}).get("width", 0) >= 400]
    exact = [w for w in wins if str(w.get("window_title", "")).strip().lower() == window_title.lower()]
    pool = exact or [w for w in wins if window_title.lower() in str(w.get("window_title", "")).lower()]
    if not pool:
        return None
    pool.sort(key=lambda w: (w.get("bounds") or {}).get("width", 0) * (w.get("bounds") or {}).get("height", 0),
              reverse=True)
    return str(pool[0]["window_id"])


def _ensure_window(app: str, window_title: str, timeout: int = 15) -> Optional[str]:
    wid = _find_main_window_id(app, window_title)
    if wid:
        return wid
    subprocess.run(["open", "-a", app], capture_output=True, text=True, timeout=20, check=False)
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(1.0)
        wid = _find_main_window_id(app, window_title)
        if wid:
            return wid
    return None


def _bring_to_front(app: str, wid: str) -> None:
    """确保目标主窗口真正可见置前，保证 Chromium 绘制最新画面。"""
    subprocess.run(["open", "-a", app], capture_output=True, text=True, timeout=15, check=False)
    _peekaboo("app", "switch", "--to", app, timeout=15, strict=False)
    _peekaboo("window", "focus", "--window-id", wid, timeout=15, strict=False)
    time.sleep(0.6)


def _snapshot_win(app: str, wid: str, image_path: str) -> Dict[str, Any]:
    d = _peekaboo("see", "--app", app, "--window-id", str(wid), "--path", image_path, timeout=35)
    return d.get("data") or {}


def _find_input(elements: List[Dict[str, Any]], label_hint: str) -> Optional[Dict[str, Any]]:
    hint = (label_hint or "").lower()
    fields = [e for e in elements
              if str(e.get("role", "")).lower() in ("textfield", "textarea")
              and (e.get("bounds") or {}).get("width", 9999) < 1200]
    for e in fields:
        text = ("%s %s %s" % (e.get("label"), e.get("title"), e.get("description"))).lower()
        if hint and hint in text:
            return e
    if fields:
        fields.sort(key=lambda e: (e.get("bounds") or {}).get("width", 0), reverse=True)
        return fields[0]
    return None


def _find_send(elements: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for e in elements:
        if str(e.get("role", "")).lower() == "button":
            lab = ("%s %s %s" % (e.get("label"), e.get("title"), e.get("description"))).lower().strip()
            if lab in ("send", "发送"):
                return e
    return None


def _ocr(image_path: str) -> List[Dict[str, Any]]:
    js = r'''
ObjC.import("Vision"); ObjC.import("AppKit");
var url = $.NSURL.fileURLWithPath(%s);
var req = $.VNRecognizeTextRequest.alloc.init;
req.recognitionLanguages = $(["zh-Hans","en-US"]);
req.recognitionLevel = $.VNRequestTextRecognitionLevelAccurate;
var handler = $.VNImageRequestHandler.alloc.initWithURLOptions(url, $.NSDictionary.dictionary);
handler.performRequestsError($([req]), null);
var res = req.results; var out=[];
if (res) { for (var i=0;i<res.count;i++) {
  var o=res.objectAtIndex(i); var b=o.boundingBox; var c=o.topCandidates(1);
  if (c.count>0) out.push({text:ObjC.unwrap(c.objectAtIndex(0).string),
    x:Math.round(b.origin.x*1000)/1000,
    y:Math.round((1-b.origin.y-b.size.height)*1000)/1000});
}}
JSON.stringify(out);
''' % json.dumps(image_path)
    cp = subprocess.run(["osascript", "-l", "JavaScript", "-e", js],
                        capture_output=True, text=True, timeout=30, check=False)
    if cp.returncode != 0:
        return []
    try:
        return json.loads(cp.stdout.strip())
    except Exception:
        return []


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "")).lower()


def _footer_y(lines: List[Dict[str, Any]]) -> float:
    cands = [ln["y"] for ln in lines
             if 0.25 < ln["x"] < 0.55 and ln["y"] > 0.85
             and "message" in ln["text"].lower()]
    return (min(cands) - 0.035) if cands else 0.89


def _text_landed(lines: List[Dict[str, Any]], task: str) -> bool:
    fy = _footer_y(lines)
    raw = _clean_text(" ".join(ln["text"] for ln in sorted(lines, key=lambda z: z["y"])
                               if 0.25 < ln["x"] < 0.85 and fy <= ln["y"] < 0.98))
    cleaned = _clean_text(task)
    if not cleaned:
        return False
    probe = cleaned[:min(10, len(cleaned))]
    stripped = raw.replace("message", "").lstrip("+").strip()
    return bool(stripped) and (probe in raw or cleaned in raw)


def _find_user_bubble(lines: List[Dict[str, Any]], task: str) -> Optional[Dict[str, Any]]:
    fy = _footer_y(lines)
    key = _clean_text(task)
    best = None
    for ln in lines:
        if ln["x"] <= 0.5 or not (0.05 < ln["y"] < fy - 0.01):
            continue
        t = _clean_text(ln["text"])
        ok = (t == key or key in t) if len(key) <= 4 else (
            key[:min(8, len(key))] in t or key[-min(8, len(key)):] in t)
        if ok and (best is None or ln["y"] > best["y"]):
            best = ln
    return best


def _is_busy(lines: List[Dict[str, Any]], user_y: float, fy: float) -> bool:
    for ln in lines:
        low = ln["text"].lower()
        if "is working" in low or "is responding" in low:
            return True
    for ln in lines:
        t = ln["text"].strip()
        if (user_y + 0.005 < ln["y"] < fy and 0.28 < ln["x"] < 0.65
                and t and not re.search(r"[0-9a-zA-Z\u4e00-\u9fff]", t)
                and re.fullmatch(r"[.\s•·…\-]+", t)):
            return True
    return False


def _extract_reply(lines: List[Dict[str, Any]], task: str) -> str:
    user = _find_user_bubble(lines, task)
    if not user:
        return ""
    fy = _footer_y(lines)
    if _is_busy(lines, user["y"], fy):
        return ""
    picked = []
    for ln in sorted(lines, key=lambda z: z["y"]):
        t = ln["text"].strip()
        if not (user["y"] + 0.012 < ln["y"] < fy - 0.01 and 0.28 <= ln["x"] < 0.65):
            continue
        if not re.search(r"[0-9a-zA-Z\u4e00-\u9fff]", t):
            continue
        if len(t) < 20 and any(n.lower() == t.lower() for n in CHROME_NOISE):
            continue
        picked.append(t)
    return "\n".join(picked).strip()


def _result(status: str, output: str, t0: float, **extra: Any) -> Dict[str, Any]:
    return {"status": status, "run_mode": "ax", "output": output,
            "elapsed_ms": round((time.time() - t0) * 1000, 1), **extra}


def run_via_ax(rec: Dict[str, Any], task: str, params: Optional[Dict[str, Any]] = None,
               timeout: Optional[int] = None) -> Dict[str, Any]:
    t0 = time.time()
    task = (task or "").strip()
    params = params or {}
    if not task:
        return _result("error", "任务内容为空", t0)
    aid = str(rec.get("id") or "")
    prof = profile_for(aid)
    if not prof:
        return _result("error", "未配置该应用的 AX 执行参数", t0)
    if not available():
        return _result("error", "未安装 peekaboo，无法执行 GUI 输入", t0)
    try:
        raw_t = int(params.get("timeout") or 0)
    except (ValueError, TypeError):
        raw_t = 0
    timeout = min(300, max(15, raw_t)) if raw_t > 0 else int(timeout or 90)

    app, title, label = prof["app"], prof["window_title"], prof["input_label"]
    tmp_before = os.path.join(tempfile.gettempdir(), "localagent_ax_before_%s.png" % os.getpid())
    tmp_after = os.path.join(tempfile.gettempdir(), "localagent_ax_after_%s.png" % os.getpid())

    try:
        wid = _ensure_window(app, title)
        if not wid:
            return _result("error", "未能找到 %s 的主聊天窗口（仅找到 Welcome/Log in 或未登录）" % app, t0)

        landed = False
        for attempt in range(3):
            _bring_to_front(app, wid)
            wid2 = _find_main_window_id(app, title) or wid
            wid = wid2
            snap = _snapshot_win(app, wid, tmp_before)
            elem = _find_input(snap.get("ui_elements") or [], label)
            if not elem:
                time.sleep(1.0)
                continue
            r = _peekaboo("click", "--app", app, "--window-id", wid,
                          "--on", elem["id"], "--foreground", timeout=20, strict=False)
            if not (r.get("data") or {}).get("success"):
                b = elem.get("bounds") or {}
                cx, cy = int(b.get("x", 0) + b.get("width", 0) / 2), int(b.get("y", 0) + b.get("height", 0) / 2)
                _peekaboo("click", "--app", app, "--window-id", wid,
                          "--coords", "%d,%d" % (cx, cy), "--global-coords",
                          "--foreground", timeout=20, strict=False)
            time.sleep(0.4)
            _peekaboo("hotkey", "--keys", "cmd,a", "--app", app, "--foreground",
                      timeout=10, strict=False)
            time.sleep(0.1)
            _peekaboo("paste", "--app", app, "--window-id", wid,
                      "--text", task, "--foreground", timeout=20)
            time.sleep(0.8)
            snap = _snapshot_win(app, wid, tmp_before)
            # 实时 AX 树里的 Send 按钮在输入框非空时才渲染，不受遮挡截图缓存影响
            if _find_send(snap.get("ui_elements") or []) or _text_landed(_ocr(tmp_before), task):
                landed = True
                break

        if not landed:
            return _result("error", "任务文本未能输入到 %s 输入框（已尝试 3 次），请确认窗口已解锁并登录" % app, t0)

        send = _find_send(snap.get("ui_elements") or [])
        clicked_send = False
        if send:
            rr = _peekaboo("perform-action", "--on", send["id"], "--action", "AXPress",
                           timeout=20, strict=False)
            clicked_send = bool((rr.get("data") or {}).get("success", True))
        if not clicked_send:
            _peekaboo("press", "--app", app, "--window-id", wid,
                      "--key", "Return", "--foreground", timeout=20, strict=False)

        delivered = False
        verify_deadline = time.time() + 12
        while time.time() < verify_deadline:
            time.sleep(1.5)
            try:
                vsnap = _snapshot_win(app, wid, tmp_after)
                vlines = _ocr(tmp_after)
            except Exception:
                continue
            # 新用户气泡出现，且输入框已清空（Send 按钮消失），避免把历史同名气泡当成刚发的
            if _find_user_bubble(vlines, task) and not _find_send(vsnap.get("ui_elements") or []):
                delivered = True
                break

        if not delivered:
            return _result("error", "已点击发送，但未在 %s 对话区确认到新消息气泡（可能未真正提交）" % app,
                           t0, submitted=False)

        last_reply, stable = "", 0
        deadline = time.time() + max(15, timeout)
        while time.time() < deadline:
            time.sleep(2.5)
            try:
                _snapshot_win(app, wid, tmp_after)
                lines = _ocr(tmp_after)
            except Exception:
                continue
            rep = _extract_reply(lines, task)
            if rep:
                if rep == last_reply:
                    stable += 1
                else:
                    stable = 0
                    last_reply = rep
                if stable >= 1 and time.time() - t0 > 4:
                    return _result("ok", rep, t0, submitted=True, readback=True)
        return _result("ok", "已确认消息成功发送到 %s 对话，但在等待期内未能自动读回完整回复，请在 %s 应用内查看。" % (app, app),
                       t0, submitted=True, readback=False)
    except Exception as e:
        return _result("error", "AX 调用异常: %s" % str(e)[:1500], t0)
    finally:
        for p in (tmp_before, tmp_after):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass
