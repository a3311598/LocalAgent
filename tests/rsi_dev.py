"""RSI 本地开发能力端到端测试：小游戏 / 网站 / GUI 工具 / 插件 / 网页 / 脚本。

约束校验：整条链路只依赖 LocalAgent 自身（自训练小模型决策 + 纯代码模板组合），
不调用任何本地模型（Ollama 等）、不发起任何外部 API、不借助其它智能体。

用法：LOCALAGENT_BASE=http://127.0.0.1:8765 /usr/bin/python3 tests/rsi_dev.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("LOCALAGENT_BASE", "http://127.0.0.1:8765")
OUT_ROOT = os.environ.get("LOCALAGENT_RSI_OUT", "")  # 留空则由服务端决定（rsi_output/）


def api(path: str, method: str = "GET", body: dict | None = None, timeout: int = 180) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def check(label: str, cond: bool, detail: str = "") -> None:
    print(("  [OK] " if cond else "  [FAIL] ") + label + (" | " + detail if detail else ""))
    if not cond:
        raise AssertionError(label)


# (指令, 期望 kind 关键字, 入口文件名, 入口内容必须包含的标记, 期望的额外文件)
CASES = [
    ("不要问我，直接帮我开发一个贪吃蛇网页小游戏，保存到 rsi_output/dev_snake", "小游戏", "index.html",
     ["<canvas", "ArrowUp", "setInterval", "重新开始"], []),
    ("不要问我，直接帮我做一个打砖块网页游戏，保存到 rsi_output/dev_breakout", "小游戏", "index.html",
     ["<canvas", "ArrowLeft", "bricks"], []),
    # 目录名故意含 breakout：验证「保存到 xxx」子句不会污染玩法判定（曾致射击被做成打砖块）
    ("不要问我，直接帮我做一个射击网页游戏，保存到 rsi_output/dev_shooter", "射击", "index.html",
     ["<canvas", "ArrowLeft", "ship", "bullets"], []),
    ("不要问我，直接帮我搭建一个个人网站，保存到 rsi_output/dev_site", "网站", "index.html",
     ["<nav", "css/style.css", "js/main.js"], ["about.html", "css/style.css", "js/main.js"]),
    ("不要问我，直接帮我开发一个GUI工具，功能是批量整理文件清单，保存到 rsi_output/dev_gui", "GUI", None,
     ["tkinter", "mainloop"], []),
    ("不要问我，直接帮我开发一个谷歌浏览器插件，保存到 rsi_output/dev_ext", "插件", "manifest.json",
     ["manifest_version"], ["popup.html", "popup.js"]),
    ("不要问我，直接帮我写一个python脚本小工具，保存到 rsi_output/dev_py", "脚本", None,
     ["#!/usr/bin/env python3"], []),
    # 机制组合：点名模板库之外的玩法，但描述了机制 → 组合规则脚本 + 模拟验证后生成
    ("不要问我，直接帮我做一个植物大战僵尸网页游戏，僵尸从右边走过来，植物自动发射子弹打僵尸，"
     "僵尸碰到植物或走到最左边游戏结束，保存到 rsi_output/dev_pvz", "机制组合", "index.html",
     ['"march"', '僵尸', '"toward"', '"left"'], []),
    # 三消机制族：家族名即可命中机制族（曾因缺此机制族把消消乐做成掉落收集冒名——已修）
    ("不要问我，直接帮我做一个消消乐三消小游戏，保存到 rsi_output/dev_match3", "三消", "index.html",
     ['"mode":"match3"', "findRuns", "applyGravity"], []),
]


def main() -> None:
    info = api("/v1/runtime/info")
    check("运行时信息（local_only / external_api=false）",
          info["local_only"] is True and info["external_api"] is False)

    sess = api("/v1/sessions", "POST", {"title": "RSI 本地开发测试"})["id"]
    out_dir = None
    for ci, (text, kind_kw, entry, must_have, extra_files) in enumerate(CASES):
        label = text.replace("不要问我，直接帮我", "")
        r = api("/v1/chat", "POST", {"message": text, "session_id": sess})
        check("%s：跳过追问直接进入审批（source=rsi）" % label,
              r.get("status") in ("pending_approval", "auto_approved")
              and (r.get("decision") or {}).get("source") == "rsi",
              "status=%s src=%s reply=%s" % (r.get("status"),
                                             (r.get("decision") or {}).get("source"),
                                             (r.get("reply") or "")[:80]))
        if r.get("approval"):
            api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": True})
            time.sleep(1.2)
        msgs = api("/v1/sessions/" + sess + "/messages")["messages"]
        final = ""
        for m in reversed(msgs):
            if m.get("role") == "assistant" and "RSI 自合成产物已写入" in (m.get("content") or ""):
                final = m["content"]
                break
        check("%s：审批后产物真实写入" % label, bool(final), final[:100].replace("\n", " | "))
        # 从回复中取产物目录
        d = ""
        for line in final.splitlines():
            if "RSI 自合成产物已写入" in line:
                d = line.split("已写入")[-1].split("，")[0].strip()
        check("%s：解析产物目录" % label, bool(d) and os.path.isdir(d), d)
        out_dir = d
        files = sorted(os.listdir(d))
        # kind 校验
        check("%s：产物类型=%s" % (label, kind_kw), kind_kw in final, final.splitlines()[0][:80])
        # 入口文件内容标记
        entry_name = entry or next((f for f in files if f.endswith((".py", ".json"))), "")
        path = os.path.join(d, entry_name)
        check("%s：入口文件 %s 存在" % (label, entry_name), os.path.isfile(path))
        if os.path.isfile(path):
            content = open(path, encoding="utf-8").read()
            missing = [k for k in must_have if k not in content]
            check("%s：入口内容包含关键标记 %s" % (label, must_have), not missing,
                  "缺失=%s" % missing)
        for extra in extra_files:
            check("%s：包含文件 %s" % (label, extra), os.path.isfile(os.path.join(d, extra)))

        # 第一个用例（贪吃蛇）紧跟产物打开续聊：最近产物就是贪吃蛇，
        # 同时验证「打开一下射击游戏」不会冒名打开贪吃蛇（名字对不上要拒绝）
        if ci == 0:
            r = api("/v1/chat", "POST", {"message": "打开一下贪吃蛇游戏", "session_id": sess})
            check("产物打开续聊：命中 open_artifact 审批",
                  r.get("status") in ("pending_approval", "auto_approved")
                  and (r.get("decision") or {}).get("tool") == "open_artifact",
                  "status=%s tool=%s" % (r.get("status"), (r.get("decision") or {}).get("tool")))
            if r.get("approval"):
                api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": False})

    # 最后产物（脚本）的进度问答；此时「打开一下贪吃蛇游戏」因名字与最近产物不符，
    # 不应再命中产物打开（反冒名顶替护栏），应转交其它路径而非误开脚本
    r = api("/v1/chat", "POST", {"message": "好了没有", "session_id": sess})
    check("产物进度续聊：汇报最近产物", "已经生成好了" in (r.get("reply") or ""), (r.get("reply") or "")[:80])
    r = api("/v1/chat", "POST", {"message": "打开一下贪吃蛇游戏", "session_id": sess})
    check("反冒名护栏：名字不符不冒名打开最近产物",
          (r.get("decision") or {}).get("tool") != "open_artifact",
          "tool=%s" % (r.get("decision") or {}).get("tool"))

    # 现场学习复用：植物大战僵尸的定义在上一用例已沉淀，这次不带机制描述也应本地直接命中
    r = api("/v1/chat", "POST", {"message": "不要问我，直接帮我做一个植物大战僵尸网页游戏，保存到 rsi_output/dev_pvz2",
                                 "session_id": sess})
    check("现场学习复用：本地已学定义直接合成（不依赖描述）",
          r.get("status") in ("pending_approval", "auto_approved")
          and (r.get("decision") or {}).get("source") == "rsi",
          "status=%s src=%s" % (r.get("status"), (r.get("decision") or {}).get("source")))
    if r.get("approval"):
        api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": True})
        time.sleep(1.2)
    msgs = api("/v1/sessions/" + sess + "/messages")["messages"]
    check("现场学习复用：产物真实写入",
          any("RSI 自合成产物已写入" in (m.get("content") or "") for m in msgs[-4:]),
          "")

    # 三消家族跨名字泛化：换个家族名（对对碰，本地无该名定义）→ 机制族直接命中，产物是真三消
    r = api("/v1/chat", "POST", {"message": "不要问我，直接帮我做一个对对碰网页游戏，保存到 rsi_output/dev_match3b",
                                 "session_id": sess})
    check("三消家族泛化：对对碰直接合成（机制族命中，不靠名字沉淀）",
          r.get("status") in ("pending_approval", "auto_approved")
          and (r.get("decision") or {}).get("source") == "rsi",
          "status=%s src=%s" % (r.get("status"), (r.get("decision") or {}).get("source")))
    if r.get("approval"):
        api("/v1/approvals/" + r["approval"]["id"] + "/decide", "POST", {"approved": True})
        time.sleep(1.2)
    p = os.path.join(OUT_ROOT or "rsi_output", "dev_match3b", "index.html")
    check("三消家族泛化：产物为真三消引擎（网格交换消除，非掉落收集冒名）",
          os.path.isfile(p) and '"mode":"match3"' in open(p, encoding="utf-8").read(), p)

    # 诚实拒绝：本地无定义 + 联网关闭 → 明说做不出来，不冒名顶替、不静默套模板
    orig_web = api("/v1/settings").get("web_search_enabled", True)
    api("/v1/settings", "POST", {"web_search_enabled": False})
    try:
        r = api("/v1/chat", "POST", {"message": "不要问我，直接帮我做一个英雄联盟网页游戏", "session_id": sess})
        check("诚实拒绝：本地学不到且联网关闭时明说做不出来",
              (r.get("decision") or {}).get("source") == "honest"
              and "做不出来" in (r.get("reply") or ""),
              "src=%s" % (r.get("decision") or {}).get("source"))
        check("诚实拒绝：未生成任何产物",
              r.get("approval") is None and "RSI 自合成产物已写入" not in (r.get("reply") or ""), "")
        # 家族门槛：俄罗斯方块已登记家族但核心机制（下落旋转满行消除）引擎没有 →
        # 诚实拒绝并明说缺什么，绝不拿掉落/收集玩法挂名冒充（消消乐事故的同类防线）
        r = api("/v1/chat", "POST", {"message": "不要问我，直接帮我做一个俄罗斯方块网页游戏", "session_id": sess})
        reply = r.get("reply") or ""
        check("家族门槛：俄罗斯方块核心机制缺失时诚实拒绝",
              (r.get("decision") or {}).get("source") == "honest" and "做不出来" in reply
              and ("冒充" in reply or "冒名" in reply) and "满行消除" in reply,
              "src=%s" % (r.get("decision") or {}).get("source"))
        check("家族门槛：未生成任何产物",
              r.get("approval") is None and "RSI 自合成产物已写入" not in reply, "")
    finally:
        api("/v1/settings", "POST", {"web_search_enabled": bool(orig_web)})

    print("=== RSI 本地开发端到端测试全部通过（全程纯本地，未调用任何外部模型/API/智能体） ===")


if __name__ == "__main__":
    main()
