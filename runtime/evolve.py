"""纯代码逻辑自进化引擎（不依赖 Ollama、Hermes 或任何外部大模型）。

三层真实机制：
1. 技能合成（数据驱动算子流水线，非写死逻辑）
   - 技能本体是 JSON 流水线，只由固定白名单通用算子组成：
     http_json / pick / require / map_table / classify_num / zip_rows / map_template / join / mul / render
   - 全程无 exec/eval，不执行任何生成 Python 代码，不跑 shell，不写业务文件，天然沙箱。
   - 入库前用两组以上不同参数实测并做「反写死」校验（换城市坐标与结果必须对应变化、换币种汇率必须不同、金额必须成比例）。

2. 训练数据自生成 + 自建小模型在线增量训练
   - 句式模板 x 槽位组合生成大量训练样本，并留出未见句式模板做验证。
   - MiniNet.tool 头动态扩神经元；训练集 = 基础语料回放 + 已学技能历史样本回放 + 新样本（防遗忘）。
   - 训练前自动备份 model/weights.npz，达到门禁才原子替换并热加载到 InferenceEngine，否则回滚。

3. 双层缓存
   - 技能定义缓存：data/skills/<tool>.json，跨重启复用。
   - 结果临时缓存（TTL）：同技能同参数 TTL 内直接复用并标注缓存年龄；用户说「刷新」或过期时重查。
"""
from __future__ import annotations

import html as html_lib
import ipaddress
import json
import os
import plistlib
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from train.corpus import build_corpus

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILL_DIR = os.path.join(BASE, "data", "skills")
GEO_CACHE_FILE = os.path.join(BASE, "data", "geo_cache.json")
BACKUP_DIR = os.path.join(BASE, "model", "backups")
EVO_LOG = os.path.join(BASE, "model", "evolution_log.json")
REPLAY_FILE = os.path.join(BASE, "data", "replay_extra.json")
RESULT_CACHE_FILE = os.path.join(BASE, "data", "result_cache.json")
DIALOGUE_LOG = os.path.join(BASE, "data", "dialogue_log.jsonl")
PENDING_FILE = os.path.join(BASE, "data", "pending_clarify.json")

# 本地资料检索目录（只读、限量扫描）：默认桌面/文稿/下载，可用环境变量覆盖
_env_dirs = os.environ.get("LOCALAGENT_LOCAL_DIRS", "").strip()
LOCAL_SEARCH_ROOTS = [os.path.expanduser(p) for p in _env_dirs.split(":") if p.strip()] if _env_dirs else [
    os.path.expanduser("~/Desktop"),
    os.path.expanduser("~/Documents"),
    os.path.expanduser("~/Downloads"),
]
LOCAL_TEXT_EXTS = {".md", ".markdown", ".txt", ".rst", ".json", ".csv", ".log", ".yaml", ".yml", ".ini", ".toml"}
LOCAL_SENSITIVE = (".ssh", ".aws", ".gnupg", "keychains", "cookies", ".env", "id_rsa", ".kube", "password", "passwd", "token")

WMO_TABLE = {
    "0": "晴", "1": "大部晴朗", "2": "局部多云", "3": "阴",
    "45": "雾", "48": "雾凇", "51": "小毛毛雨", "53": "毛毛雨", "55": "大毛毛雨",
    "56": "冻毛毛雨", "57": "强冻毛毛雨", "61": "小雨", "63": "中雨", "65": "大雨",
    "66": "冻雨", "67": "强冻雨", "71": "小雪", "73": "中雪", "75": "大雪", "77": "雪粒",
    "80": "小阵雨", "81": "阵雨", "82": "强阵雨", "85": "小阵雪", "86": "大阵雪",
    "95": "雷暴", "96": "雷暴伴小冰雹", "99": "雷暴伴冰雹",
}

CURRENCY_ALIAS = {
    "美元": "USD", "美金": "USD", "usd": "USD",
    "人民币": "CNY", "rmb": "CNY", "元": "CNY", "cny": "CNY",
    "欧元": "EUR", "eur": "EUR", "英镑": "GBP", "gbp": "GBP",
    "日元": "JPY", "jpy": "JPY", "港币": "HKD", "港元": "HKD", "hkd": "HKD",
    "澳元": "AUD", "aud": "AUD", "加元": "CAD", "cad": "CAD",
}

CITIES_POOL = [
    "北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安", "南京", "重庆",
    "苏州", "天津", "长沙", "青岛", "厦门", "昆明", "哈尔滨", "沈阳", "大连", "三亚",
    "宁波", "合肥", "福州", "济南", "郑州", "佛山", "东莞", "珠海", "海口", "贵阳",
]

# 省级行政区 -> 省会/主要城市。只用于把「广东」这类省级说法落到一个明确城市并如实标注，
# 不是城市白名单（具体城市仍由地理编码接口现场解析）。
PROVINCE_CAPITAL = {
    "北京": "北京", "上海": "上海", "天津": "天津", "重庆": "重庆",
    "河北": "石家庄", "山西": "太原", "辽宁": "沈阳", "吉林": "长春", "黑龙江": "哈尔滨",
    "江苏": "南京", "浙江": "杭州", "安徽": "合肥", "福建": "福州", "江西": "南昌",
    "山东": "济南", "河南": "郑州", "湖北": "武汉", "湖南": "长沙", "广东": "广州",
    "海南": "海口", "四川": "成都", "贵州": "贵阳", "云南": "昆明", "陕西": "西安",
    "甘肃": "兰州", "青海": "西宁", "台湾": "台北", "内蒙古": "呼和浩特", "广西": "南宁",
    "西藏": "拉萨", "宁夏": "银川", "新疆": "乌鲁木齐", "香港": "香港", "澳门": "澳门",
}
_MUNICIPALITIES = {"北京", "上海", "天津", "重庆", "香港", "澳门"}
_PROVINCE_KEYS = sorted(PROVINCE_CAPITAL.keys(), key=lambda s: -len(s))

# 各省/地区最常被点名的几个城市（按体量/知名度排序）：只用于「只说省名时列前 N 项让用户挑」，
# 不是完整行政区划表；没选第一项时仍由地理编码接口现场解析。
PROVINCE_CITIES = {
    "河北": ["石家庄", "唐山", "保定", "邯郸", "秦皇岛"], "山西": ["太原", "大同", "运城", "长治", "晋中"],
    "辽宁": ["沈阳", "大连", "鞍山", "锦州", "丹东"], "吉林": ["长春", "吉林", "延吉", "四平", "通化"],
    "黑龙江": ["哈尔滨", "齐齐哈尔", "大庆", "牡丹江", "佳木斯"], "江苏": ["南京", "苏州", "无锡", "常州", "徐州"],
    "浙江": ["杭州", "宁波", "温州", "绍兴", "金华"], "安徽": ["合肥", "芜湖", "蚌埠", "黄山", "安庆"],
    "福建": ["福州", "厦门", "泉州", "漳州", "莆田"], "江西": ["南昌", "赣州", "九江", "景德镇", "上饶"],
    "山东": ["济南", "青岛", "烟台", "威海", "潍坊"], "河南": ["郑州", "洛阳", "开封", "南阳", "新乡"],
    "湖北": ["武汉", "宜昌", "襄阳", "荆州", "恩施"], "湖南": ["长沙", "株洲", "湘潭", "岳阳", "张家界"],
    "广东": ["广州", "深圳", "珠海", "佛山", "汕头", "东莞", "惠州", "中山", "湛江", "梅州"],
    "海南": ["海口", "三亚", "儋州", "琼海", "万宁"], "四川": ["成都", "绵阳", "乐山", "宜宾", "九寨沟"],
    "贵州": ["贵阳", "遵义", "六盘水", "安顺", "凯里"], "云南": ["昆明", "大理", "丽江", "西双版纳", "香格里拉"],
    "陕西": ["西安", "咸阳", "宝鸡", "延安", "汉中"], "甘肃": ["兰州", "天水", "敦煌", "嘉峪关", "张掖"],
    "青海": ["西宁", "海东", "格尔木", "玉树", "德令哈"], "台湾": ["台北", "高雄", "台中", "台南", "花莲"],
    "内蒙古": ["呼和浩特", "包头", "鄂尔多斯", "赤峰", "呼伦贝尔"], "广西": ["南宁", "桂林", "柳州", "北海", "崇左"],
    "西藏": ["拉萨", "日喀则", "林芝", "昌都", "山南"], "宁夏": ["银川", "石嘴山", "吴忠", "固原", "中卫"],
    "新疆": ["乌鲁木齐", "喀什", "吐鲁番", "伊宁", "阿勒泰"], "香港": ["香港"], "澳门": ["澳门"],
}

# ---------- 本机已安装应用索引（运行时现场扫描，不写死应用清单） ----------

APP_ROOTS = [
    "/Applications",
    os.path.expanduser("~/Applications"),
    "/System/Applications",
    "/System/Applications/Utilities",
]
# 仅作「常用中文叫法 -> 应用标识片段」的别名提示：只有对应应用真的安装时才会生效
APP_ALIASES = {
    "微信": ["wechat"],
    "企业微信": ["wework"],
    "qq": ["com.tencent.qq"],
    "钉钉": ["dingtalk"],
    "飞书": ["lark", "feishu"],
    "谷歌浏览器": ["google chrome"],
    "chrome": ["google chrome"],
    "终端": ["com.apple.terminal"],
    "系统设置": ["com.apple.systempreferences"],
    "百度网盘": ["baidunetdisk"],
    "腾讯会议": ["tencentmeeting", "wemeet", "voov"],
    "网易云音乐": ["neteasemusic", "music.163"],
    "抖音": ["douyin"],
    "哔哩哔哩": ["bilibili"],
    "支付宝": ["alipay"],
    "淘宝": ["taobao"],
    "高德地图": ["amap"],
    "计算器": ["com.apple.calculator"],
    "日历": ["com.apple.ical"],
    "备忘录": ["com.apple.notes"],
    "邮件": ["com.apple.mail"],
    "音乐": ["com.apple.music"],
    "照片": ["com.apple.photos"],
    "提醒事项": ["com.apple.reminders"],
    "系统信息": ["com.apple.systemprofiler"],
    "活动监视器": ["com.apple.activitymonitor"],
    "文本编辑": ["com.apple.textedit"],
    "预览": ["com.apple.preview"],
    "天气": ["com.apple.weather"],
    "时钟": ["com.apple.clock"],
    "快捷指令": ["com.apple.shortcuts"],
    "vscode": ["visual studio code"],
    "vs code": ["visual studio code"],
    "word": ["microsoft word"],
    "excel": ["microsoft excel"],
    "powerpoint": ["microsoft powerpoint"],
    "wps": ["wpsoffice"],
}

_APP_INDEX: Optional[List[Dict[str, Any]]] = None
_APP_INDEX_AT = 0.0
_APP_LOCK = threading.Lock()


def _scan_apps(force: bool = False) -> List[Dict[str, Any]]:
    """现场扫描本机 .app 包并解析 Info.plist，生成「别名 -> 应用」索引。"""
    global _APP_INDEX, _APP_INDEX_AT
    with _APP_LOCK:
        now = time.time()
        if not force and _APP_INDEX is not None and now - _APP_INDEX_AT < 30:
            return _APP_INDEX
        apps: List[Dict[str, Any]] = []
        seen = set()
        for root in APP_ROOTS:
            if not os.path.isdir(root):
                continue
            try:
                names_in_root = sorted(os.listdir(root))
            except OSError:
                continue
            for fn in names_in_root:
                if not fn.endswith(".app"):
                    continue
                path = os.path.join(root, fn)
                if path in seen or not os.path.isdir(path):
                    continue
                seen.add(path)
                stem = fn[:-4]
                disp = name = bid = None
                try:
                    with open(os.path.join(path, "Contents", "Info.plist"), "rb") as f:
                        info = plistlib.load(f)
                    disp, name, bid = (info.get("CFBundleDisplayName"), info.get("CFBundleName"),
                                       info.get("CFBundleIdentifier"))
                except Exception:
                    pass
                aliases = []
                for x in (stem, disp, name):
                    x = str(x).strip() if x else ""
                    if x and x not in aliases:
                        aliases.append(x)
                if not aliases:
                    aliases = [stem]
                apps.append({
                    "name": str(disp or name or stem).strip(),
                    "path": path,
                    "bundle_id": str(bid or ""),
                    "aliases": aliases,
                })
        for app in apps:
            keys = [a.lower() for a in app["aliases"]] + [app["bundle_id"].lower()]
            for alias, targets in APP_ALIASES.items():
                if alias in app["aliases"]:
                    continue
                if any(t.lower() in k for t in targets for k in keys if k):
                    app["aliases"].append(alias)
            app["aliases"] = sorted(set(app["aliases"]), key=lambda s: (-len(s), s.lower()))
        _APP_INDEX = apps
        _APP_INDEX_AT = now
        return apps


def _alias_in_text(alias: str, text: str) -> bool:
    """中文别名按子串匹配；英文/数字别名要求词边界，避免 code 命中 vscode。"""
    a = (alias or "").strip().lower()
    t = (text or "").lower()
    if not a or not t:
        return False
    if a == t:
        return True
    if re.fullmatch(r"[a-z0-9 ._\-]+", a):
        return re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", t) is not None
    return a in t


def _clean_app_query(text: str) -> str:
    q = (text or "").strip()
    q = re.sub(r"^(?:请|帮我|帮忙|麻烦|麻烦你|给我|能不能|可以|你)?\s*", "", q)
    q = re.sub(r"^(?:打开|启动|开启|开一下|运行|open|launch|start)\s*", "", q, flags=re.I)
    q = q.strip(" 一下吧啊呀呢。！!？?，,：:、\"'“”「」『』")
    q = re.sub(r"(?:这个|那个)?(?:应用|软件|app|程序)$", "", q, flags=re.I).strip()
    return q


def find_app(query: str) -> Optional[Dict[str, Any]]:
    """把用户口语（应用名/别名）解析为本机已安装应用；找不到返回 None。"""
    q = _clean_app_query(query)
    if not q:
        return None
    apps = _scan_apps()
    ql = q.lower()
    for app in apps:
        for al in app["aliases"]:
            if al.lower() == ql:
                return app
    best = None
    best_len = 0
    for app in apps:
        for al in app["aliases"]:
            if len(al) >= 2 and _alias_in_text(al, q) and len(al) > best_len:
                best, best_len = app, len(al)
    return best


# ---------------- 文件查找算子（只读，找最佳匹配文件） ----------------
_FILE_SKIP_DIRS = {"node_modules", ".git", "Library", "Applications", "__pycache__", ".Trash",
                   "venv", ".venv", "dist", "build", ".cache", "Photos Library.photoslibrary"}


def _human_size(n: Any) -> str:
    try:
        v = float(n or 0)
    except Exception:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if v < 1024 or unit == "GB":
            return ("%d %s" % (v, unit)) if unit == "B" else ("%.1f %s" % (v, unit))
        v /= 1024.0
    return "?"


def _file_score(query: str, name: str) -> float:
    """文件名与查询的匹配分：完全同名 > 同主名 > 前缀 > 包含 > 分词包含 > 字符顺序包含。"""
    ql = re.sub(r"\s+", "", (query or "").lower())
    nl = (name or "").lower()
    if not ql or not nl:
        return 0.0
    stem = os.path.splitext(nl)[0]
    q_stem = os.path.splitext(ql)[0]
    if nl == ql:
        return 100.0
    if stem == ql or stem == q_stem:
        return 94.0
    if nl.startswith(ql):
        return 78.0
    if q_stem and stem.startswith(q_stem):
        return 72.0
    if ql in nl:
        return 62.0
    if q_stem and q_stem in stem:
        return 56.0
    tokens = [t for t in re.split(r"[\s_\-]+", (query or "").lower()) if t]
    if len(tokens) > 1 and all(t in nl for t in tokens):
        return 52.0
    if len(ql) >= 2:
        it = iter(nl)
        if all(ch in it for ch in ql):
            return 30.0
    return 0.0


def _op_find_file(query: str, limit: int = 3, budget_s: float = 2.0, max_files: int = 4000) -> Dict[str, Any]:
    """只读查找文件：先扫项目目录 + 桌面/文稿/下载（或 LOCALAGENT_LOCAL_DIRS），不足时用 macOS Spotlight(mdfind) 兜底。"""
    q = (query or "").strip().strip("\"'“”‘’「」『』")
    if not q:
        raise SkillExecError("没识别到要查找的文件名或关键词，例如「帮我找一下简历文件」")
    # 澄清候选中用户直接选定了完整路径：精确命中该文件，不再重新按关键词猜测
    if os.path.isabs(q) and os.path.isfile(q):
        st = os.stat(q)
        best = {"name": os.path.basename(q), "path": q, "dir": os.path.dirname(q), "score": 999.0,
                "size": st.st_size, "size_h": _human_size(st.st_size),
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))}
        return {"query": q, "found": True, "best": best, "others": [], "others_text": "",
                "count": 1, "scanned": 1, "searched": []}
    roots: List[str] = []
    for r in [BASE] + list(LOCAL_SEARCH_ROOTS):
        r = os.path.abspath(os.path.expanduser(r))
        if os.path.isdir(r) and r not in roots:
            roots.append(r)
    found: Dict[str, Dict[str, Any]] = {}
    state = {"scanned": 0}
    t0 = time.time()

    def consider(fp: str):
        try:
            name = os.path.basename(fp)
            if not name or name.startswith("."):
                return
            if any(s in fp.lower() for s in LOCAL_SENSITIVE):
                return
            sc = _file_score(q, name)
            if sc <= 0 or not os.path.isfile(fp):
                return
            if fp.startswith(BASE + os.sep):
                sc += 4.0  # 同分时优先当前项目目录内的文件
            st = os.stat(fp)
            cur = found.get(fp)
            if cur is None or sc > cur["score"]:
                found[fp] = {"name": name, "path": fp, "dir": os.path.dirname(fp), "score": sc,
                             "size": st.st_size, "size_h": _human_size(st.st_size),
                             "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))}
        except OSError:
            return

    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in _FILE_SKIP_DIRS]
            if dirpath[len(root):].count(os.sep) >= 5:
                dirnames[:] = []
            for fn in filenames:
                state["scanned"] += 1
                if state["scanned"] > max_files or time.time() - t0 > budget_s:
                    break
                consider(os.path.join(dirpath, fn))
            if state["scanned"] > max_files or time.time() - t0 > budget_s:
                break
        if state["scanned"] > max_files or time.time() - t0 > budget_s:
            break

    if len(found) < limit and sys.platform == "darwin" and os.path.exists("/usr/bin/mdfind"):
        try:
            res = subprocess.run(["/usr/bin/mdfind", "-name", q], capture_output=True, text=True, timeout=4)
            home = os.path.expanduser("~")
            for fp in (res.stdout or "").splitlines()[:200]:
                fp = fp.strip()
                if not fp or not fp.startswith(home) or "/Library/" in fp or fp.startswith("/System/"):
                    continue
                consider(fp)
        except Exception:
            pass

    if not found:
        dirs_txt = "、".join(os.path.basename(r) or r for r in roots[:4]) or "当前目录"
        raise SkillExecError(
            "没有找到匹配「%s」的文件。已只读搜索：%s 等目录（未修改任何文件）；如果是在找应用，可以说「打开 %s」。" % (q, dirs_txt, q))
    ranked = sorted(found.values(), key=lambda x: (-x["score"], len(x["path"]), x["path"]))
    best = ranked[0]
    others = ranked[1:limit]
    others_text = ""
    if others:
        others_text = "其他候选：" + "；".join("%s（%s）" % (o["name"], o["dir"]) for o in others) + "\n"
    return {"query": q, "found": True, "best": best, "others": others, "others_text": others_text,
            "count": len(ranked), "scanned": state["scanned"], "searched": roots[:6]}


def _open_app_blueprint() -> Optional[Dict[str, Any]]:
    apps = _scan_apps()
    if len(apps) < 2:
        return None
    pool: List[str] = []
    for app in apps:
        for al in app["aliases"]:
            if len(al) >= 2 and al not in pool:
                pool.append(al)
    test_apps = [apps[0], apps[1]]
    return {
        "blueprint_id": "bp_open_app",
        "tool_name": "skill_open_app",
        "description": "现场学会的桌面动作技能：按应用名打开本机已安装的任意应用（运行时扫描 /Applications 等目录，不写死应用清单）",
        "param_kind": "app",
        "default_args": {},
        "test_args": [{"app": test_apps[0]["name"]}, {"app": test_apps[1]["name"]}],
        "cache_ttl": 0,
        "requires_approval": True,
        "match_any": ["打开", "启动", "开启", "开一下", "运行", "open", "launch", "start"],
        "exclude_any": [
            "文件", "文件夹", "目录", "网址", "链接", "网页", "网站", "http://", "https://", "www.",
            "健康", "体检", "检查", "状态", "日志", "记录", "文档", "图片", "邮件内容",
            ".txt", ".md", ".json", ".py", ".js", ".html", ".pdf", ".doc", ".docx",
            ".xls", ".xlsx", ".csv", ".log", ".yaml", ".yml", ".toml", ".ini", ".sh", ".png", ".jpg", ".zip",
        ],
        "override_tools": ["calculator", "echo", "read_file", "enable_agent", "list_dir"],
        "resource": "app",
        "slot_pool": pool,
        "train_templates": [
            "打开{app}", "帮我打开{app}", "启动{app}", "开启{app}", "运行{app}", "把{app}打开",
            "帮我启动{app}", "打开一下{app}", "{app}打开一下", "打开{app}应用", "启动一下{app}",
            "帮我开一下{app}", "open {app}", "launch {app}", "把{app}启动起来", "给我打开{app}",
            "运行一下{app}", "启动{app}吧", "打开{app}软件", "能不能帮我打开{app}", "麻烦打开{app}",
            "现在打开{app}", "我要打开{app}", "打开我的{app}",
        ],
        "holdout_templates": [
            "能否帮我启动{app}", "麻烦把{app}打开一下", "现在把{app}运行起来",
            "{app}帮我打开", "打开电脑上的{app}",
        ],
        "pipeline": [
            {"op": "resolve_app", "as": "app", "args": {"name": "$args.app"}},
            {"op": "require", "as": "app", "args": {"value": "$app", "message": "本机未找到该应用"}},
            {"op": "open_app", "as": "opened", "args": {"path": "$app.path"}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "已打开应用「{app.name}」（{args.app}）。\n"
                    "· 应用路径：{app.path}\n"
                    "· 启动方式：系统 open 命令直接拉起已安装应用，不经过 shell、不拼接命令参数。"
                ),
                "extra": {"app": "$app.name", "path": "$app.path", "launched": "$opened.opened"},
            }},
        ],
        "verify": {"kind": "app_distinct", "desc": "两个不同应用名解析到两个不同且真实存在的 .app 路径（应用名未写死）"},
    }


def _open_url_blueprint() -> Dict[str, Any]:
    return {
        "blueprint_id": "bp_open_url",
        "tool_name": "skill_open_url",
        "description": "现场学会的桌面动作技能：用默认浏览器打开任意 http/https 网址",
        "param_kind": "url",
        "default_args": {},
        "test_args": [{"url": "https://example.com"}, {"url": "https://www.baidu.com"}],
        "cache_ttl": 0,
        "requires_approval": True,
        "match_any": ["http://", "https://", "www.", "网址", "链接", "网页", "网站", "url"],
        "exclude_any": [".txt", ".md", ".json", ".py", ".js", ".csv", ".log", ".yaml", ".yml", ".toml", ".ini", ".sh"],
        "override_tools": ["calculator", "echo", "read_file", "enable_agent", "list_dir"],
        "resource": "url",
        "train_templates": [
            "打开{url}", "帮我打开{url}", "访问{url}", "打开网址{url}", "在浏览器里打开{url}",
            "浏览{url}", "open {url}", "打开网页{url}", "帮我访问{url}", "能不能打开{url}",
        ],
        "holdout_templates": ["麻烦打开网址{url}", "用浏览器打开{url}", "帮我看看网页{url}"],
        "pipeline": [
            {"op": "open_url", "as": "opened", "args": {"url": "$args.url"}},
            {"op": "render", "as": "final", "args": {
                "template": "已在默认浏览器打开网址：{args.url}\n· 启动方式：系统 open 命令，仅接受 http/https 链接。",
                "extra": {"url": "$args.url", "opened": "$opened.opened"},
            }},
        ],
        "verify": {"kind": "url_distinct", "desc": "两个不同网址均通过 http/https 结构校验（网址未写死）"},
    }


def _find_file_blueprint() -> Dict[str, Any]:
    return {
        "blueprint_id": "bp_find_file",
        "tool_name": "skill_find_file",
        "description": "现场学会的文件查找动作：按文件名/关键词在本机（项目目录、桌面、文稿、下载等）只读查找，返回最佳匹配文件",
        "param_kind": "file",
        "default_args": {},
        "test_args": [{"query": "README.md"}, {"query": "run.command"}],
        "cache_ttl": 0,
        "requires_approval": False,
        "match_any": ["找一下", "找一找", "找找", "查找", "寻找", "找文件", "搜索文件", "搜文件",
                      "文件在哪", "文件在哪里", "放哪了", "放在哪", "在哪个目录", "在哪个文件夹",
                      "帮我找", "帮我搜索", "find ", "locate "],
        "exclude_any": ["是什么", "什么是", "是谁", "介绍一下", "百科", "什么意思", "搜索一下", "搜一下",
                        "联网", "网上查", "查一下", "打开", "启动", "运行", "应用", "app", "天气", "空气质量",
                        "汇率", "系统健康", "体检", "agent", "智能体", "网页", "网址", "http", "翻译", "计算"],
        "override_tools": ["list_dir", "read_file", "calculator", "echo", "enable_agent"],
        "slot_pool": ["README.md", "config.json", "我的简历", "会议纪要", "笔记", "报告", "发票", "照片",
                      "run.command", "settings.json", "工资表", "论文", "合同", "待办清单", "周报"],
        "train_templates": [
            "帮我找一下{q}文件", "查找{q}", "找一下{q}", "帮我查找{q}文件", "找找{q}在哪",
            "{q}文件在哪", "查找一下{q}", "帮我找找{q}文件", "找一下叫{q}的文件", "在电脑上找{q}文件",
            "搜索一下{q}文件", "帮我找到{q}文件", "找一找{q}文件", "找找看有没有{q}文件", "查找{q}文件的位置",
            "{q}文件在哪里", "帮我搜一下{q}文件", "find {q}", "locate {q}", "找一下我的{q}文件",
            "找一找我的{q}文件", "帮我找{q}文件", "找一下{q}在哪", "帮我寻找{q}文件", "查找文件{q}",
            "找一下{q}这个文件", "我的{q}文件放哪了", "{q}在哪个目录", "帮我找找看{q}文件", "搜索{q}文件",
        ],
        "holdout_templates": [
            "能不能帮我找一下{q}文件", "麻烦找找{q}在哪", "电脑里{q}文件放哪了",
            "帮我搜索{q}文件", "请问{q}文件在哪个目录",
        ],
        "pipeline": [
            {"op": "find_file", "as": "ff", "args": {"query": "$args.query", "limit": 3}},
            {"op": "require", "as": "ff_ok", "args": {"value": "$ff.best", "message": "没有找到匹配的文件"}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "【查找文件：{args.query}】\n"
                    "最佳匹配：{ff.best.name}\n"
                    "路径：{ff.best.path}\n"
                    "信息：{ff.best.size_h} · 修改于 {ff.best.mtime}\n"
                    "{ff.others_text}"
                    "· 说明：只读查找，不修改任何文件。"
                ),
                "extra": {"query": "$args.query", "best": "$ff.best.path", "count": "$ff.count"},
            }},
        ],
        "verify": {"kind": "file_distinct", "desc": "两个不同文件名解析到两个不同且真实存在的文件路径（文件名未写死）"},
    }


def _web_search_blueprint() -> Dict[str, Any]:
    return {
        "blueprint_id": "bp_web_search",
        "tool_name": "skill_web_search",
        "description": "现场学会的开放域知识查询技能：先查本地资料/缓存，本地走不通才联网检索公开网页，并归纳为「最佳结果摘要」",
        "param_kind": "topic",
        "default_args": {},
        "test_args": [{"topic": "人工智能"}, {"topic": "长城"}],
        "cache_ttl": 21600,
        "requires_approval": False,
        "match_any": ["是什么", "什么是", "是谁", "介绍一下", "介绍下", "百科", "什么意思", "什么叫做",
                      "什么叫", "的定义", "含义", "是谁发明", "哪一年", "哪个国家", "搜一下", "搜索一下",
                      "联网查", "网上查", "查查", "what is", "who is"],
        "exclude_any": ["你是什么", "你是谁", "你是哪", "什么模型", "你叫什么", "你是人", "你能做", "你怎么",
                        "你好", "帮助", "几点了", "什么时候", "今天几号", "天气", "气温", "空气质量", "汇率",
                        "换多少", "打开", "启动", "扫描", "列出", "回显", "重复", "系统健康",
                        "体检", "系统信息", "列目录", "读一下", "多少人民币", "美元", "欧元"],
        "override_tools": ["calculator", "echo", "read_file", "list_dir", "enable_agent"],
        "local_first": True,
        "slot_pool": [
            "人工智能", "量子计算", "长城", "故宫", "唐朝", "黑洞", "光合作用", "区块链", "碳中和",
            "嫦娥六号", "特斯拉", "马拉松", "咖啡因", "维生素C", "莫言", "贝多芬", "相对论",
            "DNA", "珠穆朗玛峰", "丝绸之路", "指南针", "京剧", "端午节", "长江", "黄河",
        ],
        "train_templates": [
            "{t}是什么", "什么是{t}", "介绍一下{t}", "介绍下{t}", "查一下{t}是什么",
            "{t}是什么意思", "{t}是谁", "说说{t}", "讲讲{t}", "科普一下{t}", "搜索一下{t}", "搜一下{t}",
            "我想知道{t}是什么", "告诉我{t}是什么", "{t}是什么东西", "关于{t}的介绍", "网上查一下{t}",
            "联网查一下{t}", "查查{t}是什么", "能不能介绍一下{t}", "请介绍一下{t}", "{t}的定义是什么",
        ],
        "holdout_templates": ["能否给我讲讲{t}", "麻烦科普一下{t}是什么", "帮我搜一下{t}的资料", "关于{t}能介绍一下吗"],
        "pipeline": [
            {"op": "web_search", "as": "ws", "args": {"query": "$args.topic", "limit": 4}},
            {"op": "require", "as": "ws_ok", "args": {"value": "$ws.results", "message": "联网检索没有返回结果"}},
            {"op": "summarize", "as": "sum", "args": {"topic": "$args.topic", "results": "$ws.results", "max_points": 2}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "【{args.topic}】\n"
                    "{sum.summary}{sum.points_block}\n"
                    "来源：{sum.source_title}（{sum.source_url}）\n"
                    "· 已归纳为最佳结果摘要并写入本地缓存（TTL 内再问不联网；说「刷新」可强制重新联网）。"
                ),
                "extra": {"topic": "$args.topic", "summary": "$sum.summary", "points": "$sum.points",
                          "source_title": "$sum.source_title", "source_url": "$sum.source_url",
                          "results": "$ws.results"},
            }},
        ],
        "verify": {"kind": "web_distinct", "desc": "两个不同主题联网检索都取到真实结果并归纳出不同摘要（查询词未写死）"},
    }


# ---------- 联网检索（多引擎）：Bing 为主，360 搜索补充；按与主题的相关性挑最相关的一组 ----------
_STOP_SUFFIX_RE = re.compile(r"(有哪些|有什么|是什么|怎么样|怎么做|怎么读|怎么弄|怎么|如何|好吃吗|好玩吗|值得去吗|推荐一下|推荐|好吗|呢|吗|啊|呀)$")


def _topic_core(query: str) -> str:
    q = re.sub(r"[\s，,。！？?、]+", "", query or "")
    for _ in range(3):
        nq = _STOP_SUFFIX_RE.sub("", q)
        if nq == q or len(nq) < 2:
            break
        q = nq
    return q


def _search_relevance(query: str, res: List[Dict[str, str]]) -> float:
    core = _topic_core(query).lower()
    best = 0.0
    for x in res:
        t = (x.get("title") or "").lower().replace(" ", "")
        s = (x.get("snippet") or "").lower().replace(" ", "")
        v = 0.0
        if core and len(core) >= 2 and (core in t or core in s):
            v += 1.0
        elif core:
            bigr = {core[i:i + 2] for i in range(len(core) - 1)}
            hit = sum(1 for b in bigr if b in t or b in s)
            v += 0.6 * hit / max(1, len(bigr))
        if core and core in t:
            v += 0.5
        if s:
            v += 0.2
        best = max(best, v)
    return best


def _bing_search(q: str, limit: int = 6) -> List[Dict[str, str]]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    url = "https://www.bing.com/search?" + urllib.parse.urlencode(
        {"q": q, "setlang": "zh-Hans", "cc": "CN", "count": str(limit)})
    _check_public_url(url)
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            body = r.read().decode("utf-8", "replace")
    except Exception as e:
        raise SkillExecError("联网检索失败（Bing）：%s" % e)
    out: List[Dict[str, str]] = []
    for block in re.findall(r'<li class="b_algo".*?</li>', body, flags=re.S):
        m = re.search(r'<h2[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, flags=re.S)
        if not m:
            continue
        title = html_lib.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
        p = re.search(r'<p[^>]*>(.*?)</p>', block, flags=re.S)
        snippet = html_lib.unescape(re.sub(r"<[^>]+>", "", p.group(1))).strip() if p else ""
        if title or snippet:
            out.append({"title": title, "snippet": snippet, "url": m.group(1)})
        if len(out) >= limit:
            break
    return out


def _so360_search(q: str, limit: int = 6) -> List[Dict[str, str]]:
    """360 搜索（www.so.com）：纯 HTML 结果页，按 <h3 class="res-title"> 切块解析标题与摘要。
    对中文长尾词（菜名、小吃、旅游）切词通常更贴近用户原意；被限流/结构变化时返回空，由 Bing 兜底。"""
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    url = "https://www.so.com/s?" + urllib.parse.urlencode({"q": q})
    try:
        _check_public_url(url)
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as r:
            body = r.read().decode("utf-8", "replace")
    except Exception:
        return []
    out: List[Dict[str, str]] = []
    marks = [m for m in re.finditer(r'<h3[^>]*class="res-title[^"]*"[^>]*>(.*?)</h3>', body, flags=re.S)]
    for k, m in enumerate(marks):
        block = body[m.end(): marks[k + 1].start() if k + 1 < len(marks) else min(len(body), m.end() + 6000)]
        title = re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", "", m.group(1)))).strip()
        if not title or title in ("其他人还搜了", "相关搜索") or title.startswith("相关搜索"):
            continue
        h = re.search(r'<a[^>]*href="([^"]+)"', m.group(1))
        href = html_lib.unescape(h.group(1)) if h else ""
        if href.startswith("/"):
            href = "https://www.so.com" + href
        snip = ""
        for pat in (r'class="(?:res-desc|res-comm-con|summary-text|mh-detail|res-rich)[^"]*"[^>]*>(.*?)</(?:div|p|span)>',):
            mm = re.search(pat, block, flags=re.S)
            if mm:
                snip = re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", "", mm.group(1)))).strip()
                break
        if not snip:
            mm = re.search(r"<p[^>]*>(.*?)</p>", block, flags=re.S)
            if mm:
                snip = re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", "", mm.group(1)))).strip()
        snip = re.sub(r"^\d{4}年\d{1,2}月\d{1,2}日\s*-\s*", "", snip).strip()
        if title and (snip or len(title) >= 6):
            out.append({"title": title, "snippet": snip[:300], "url": href})
        if len(out) >= limit:
            break
    return out


def _web_search_best(topic: str, limit: int = 6):
    """多引擎检索并选「最相关的一组」。返回 (results, engine, used_query)。"""
    t = (topic or "").strip()
    if not t:
        raise SkillExecError("联网检索关键词为空")
    core = _topic_core(t)
    variants: List[str] = [t]
    last_err: Optional[Exception] = None
    for v in variants:
        try:
            res = _bing_search(v, limit)
        except SkillExecError as e:
            last_err = e
            res = []
        if res:
            rel = _search_relevance(t, res)
            if rel >= 1.0:
                return res, "Bing 搜索", v
    # Bing 结果与主题不相关或失败：试 360 搜索
    so: List[Dict[str, str]] = []
    try:
        so = _so360_search(t, limit)
    except Exception:
        so = []
    so_rel = _search_relevance(t, so) if so else 0.0
    if so and so_rel >= 0.9:
        return so, "360 搜索", t
    # 追问式问法
    more: List[str] = []
    if core and core != t:
        more.append(core)
    if core and len(core) <= 8 and not re.search(r"(是什么|怎么做|天气|汇率|空气质量)", t):
        more.append(core + " 是什么")
    for v in more:
        try:
            res = _bing_search(v, limit)
        except SkillExecError as e:
            last_err = e
            res = []
        if res:
            rel = _search_relevance(t, res)
            if rel >= 1.0:
                return res, "Bing 搜索", v
            if so and so_rel >= rel - 0.05 and so_rel >= 0.5:
                return so, "360 搜索", t
            if rel >= 0.5:
                return res, "Bing 搜索", v
    if so:
        return so, "360 搜索", t
    try:
        res = _bing_search(t, limit)
    except SkillExecError as e:
        last_err = e
        res = []
    if res:
        return res, "Bing 搜索", t
    raise last_err or SkillExecError("联网检索未返回可用结果（可能被搜索站点限流或网络不可用）")


def _op_web_search(a: Dict[str, Any]) -> Dict[str, Any]:
    """通用联网检索算子：只读 GET 公开搜索页，解析前几条结果（标题/摘要/链接）。
    搜索引擎对中文长词有时会错误切词（例如「人工智能」只按「人工」搜），
    这里对结果做相关性检查，不相关时自动换问法或换引擎重试并取最相关的一组。"""
    query = str(a.get("query") or "").strip()
    if not query:
        raise SkillExecError("联网检索关键词为空")
    limit = int(a.get("limit") or 3)
    results, engine, used_query = _web_search_best(query, limit=max(limit, 6))
    results = results[:max(limit, 6)]
    lines = []
    for i, x in enumerate(results, 1):
        lines.append("%d. %s" % (i, x["title"]))
        if x["snippet"]:
            lines.append("   %s" % x["snippet"][:240])
        lines.append("   链接：%s" % x["url"])
    return {"engine": engine, "query": query, "used_query": used_query,
            "results": results, "text": "\n".join(lines)}


# ---------- 归纳算子：从检索结果里抽取式归纳出「最佳结果 + 摘要 + 要点」（纯代码，不调用大模型） ----------
_SITE_SUFFIX_RE = re.compile(r"(?:_百度百科|_维基百科|_知乎|_新浪.{0,6}|_搜狐.{0,6}| - 知乎| - 百度百科| - 维基百科| - 微博| \| .{1,16})$")
_NOISE_SENT_RE = re.compile(
    r"(点击|登录|注册|下载\s*APP|扫码|广告|关注我们|版权声明|转载请注明|转载|原标题|在本篇|你将会看到|"
    r"百度百科是一部|百科全书，旨在|本词条|以上内容由|免责声明|相关推荐|延伸阅读|为您提供|版权归|本文由|责任编辑|"
    r"回答过这个问题|这个问题|如何看待|是怎样的体验|是一种怎样的体验)")


def _clean_title(t: str) -> str:
    t = re.sub(r"\s+", " ", html_lib.unescape(t or "")).strip()
    t = _SITE_SUFFIX_RE.sub("", t).strip(" -_|·")
    t = re.sub(r"(?:\s*\.{2,}|\s*…+)$", "", t).strip(" -_|·")
    return t[:60]


def _split_sentences(snippet: str) -> List[str]:
    """把摘要片段切成完整句子：去掉时间前缀、修补被省略号截断的半句、过滤噪声句。"""
    s = html_lib.unescape(snippet or "").strip()
    s = re.sub(r"^\s*\d{4}年\d{1,2}月\d{1,2}日\s*·\s*", "", s)
    s = re.sub(r"^\s*\d+\s*(?:天|小时|分钟|秒)(?:之)?前\s*·\s*", "", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t\u3000]+", " ", s)
    out: List[str] = []
    for p in re.split(r"(?<=[。！？!?；;])\s*|(?<=[A-Za-z])\.\s+|\n+", s):
        p = p.strip()
        if not p:
            continue
        if re.search(r"(…{1,}|\.{3,})\s*$", p):
            p = re.sub(r"(…{1,}|\.{3,})\s*$", "", p).strip()
            marks = list(re.finditer(r"[，,、；;：:]", p))
            if marks and len(p) - marks[-1].end() < 12:
                p = p[: marks[-1].start()].strip()
        p = p.strip(" ·-—，,、；;：:")
        if len(p) < 10 or _NOISE_SENT_RE.search(p):
            continue
        if not re.search(r"[。！？!?；;.]$", p):
            p += "." if re.search(r"[A-Za-z0-9]$", p) else "。"
        out.append(p)
    return out


# ---------- 数学计算算子：安全解析（不 eval 任意代码）算术/中文运算词/数列求和/上轮结果续算 ----------
class MathClarify(Exception):
    """计算题信息不全或有歧义：交给澄清机制向用户列选项确认。"""

    def __init__(self, question: str, options: List[Dict[str, Any]], reason: str = "", missing: str = "expression"):
        super().__init__(question)
        self.question, self.options, self.reason, self.missing = question, options, reason, missing


_NUM = r"\d+(?:\.\d+)?"
_CN_NUM = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _fmtnum(v: Any) -> str:
    """数值格式化：整数不带小数点，小数去掉浮点误差尾巴。"""
    try:
        f = float(v)
    except Exception:
        return str(v)
    if abs(f - round(f)) < 1e-9:
        return str(int(round(f)))
    if abs(f) >= 1e15:
        return "%.6e" % f
    return ("%.10f" % f).rstrip("0").rstrip(".")


class _MathExpr:
    """只有 + - * / % ** 与括号的极简递归下降求值器（无 Python eval，表达式长度受限）。"""

    def __init__(self, tokens: List[str]):
        self.toks = tokens[:200]
        self.i = 0

    def peek(self) -> Optional[str]:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self) -> str:
        t = self.toks[self.i]
        self.i += 1
        return t

    def expr(self) -> float:
        v = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            r = self.term()
            v = v + r if op == "+" else v - r
        return v

    def term(self) -> float:
        v = self.power()
        while self.peek() in ("*", "/", "%"):
            op = self.take()
            r = self.power()
            if op == "*":
                v = v * r
            elif op == "/":
                if r == 0:
                    raise MathClarify("除数不能为 0，请换一个被除数或除数。", [], "计算无法进行。", "expression")
                v = v / r
            else:
                if r == 0:
                    raise MathClarify("取余的除数不能为 0。", [], "计算无法进行。", "expression")
                v = v % r
        return v

    def power(self) -> float:
        v = self.unary()
        if self.peek() == "**":
            self.take()
            e = self.power()
            if abs(e) > 10000:
                raise ValueError("指数过大")
            v = v ** e
        return v

    def unary(self) -> float:
        if self.peek() == "-":
            self.take()
            return -self.unary()
        if self.peek() == "+":
            self.take()
            return self.unary()
        return self.primary()

    def primary(self) -> float:
        t = self.peek()
        if t is None:
            raise ValueError("表达式不完整")
        if t == "(":
            self.take()
            v = self.expr()
            if self.peek() != ")":
                raise ValueError("括号不配对")
            self.take()
            return v
        self.take()
        return float(t)


def _math_normalize(s: str) -> str:
    """把中文运算词/全角符号规范成 ASCII 算式片段。"""
    s = (s or "").replace("，", ",").replace("？", "?").replace("。", ".").replace("！", "!")
    s = re.sub(r"\s+", "", s)
    s = s.replace("＋", "+").replace("－", "-").replace("×", "*").replace("÷", "/").replace("✖", "*")
    s = s.replace("（", "(").replace("）", ")").replace("^", "**")
    s = re.sub(r"(%s)的?平方" % _NUM, r"\1**2", s)
    s = re.sub(r"(%s)的?立方" % _NUM, r"\1**3", s)
    s = re.sub(r"(%s)的(%s)次方" % (_NUM, _NUM), r"\1**\2", s)
    s = re.sub(r"(%s)的?次方" % _NUM, r"\1", s)
    s = s.replace("加上", "+").replace("加", "+").replace("减去", "-").replace("减", "-")
    s = s.replace("乘以", "*").replace("乘", "*").replace("除以", "/").replace("除", "/")
    return s


def _eval_math_expr(expr: str) -> Dict[str, Any]:
    s = _math_normalize(expr)
    tokens: List[str] = []
    i = 0
    while i < len(s):
        m = re.match(r"\d+(?:\.\d+)?", s[i:])
        if m:
            tokens.append(m.group(0))
            i += len(m.group(0))
            continue
        if s[i:i + 2] == "**":
            tokens.append("**")
            i += 2
            continue
        if s[i] in "+-*/%()":
            tokens.append(s[i])
            i += 1
            continue
        raise ValueError("不支持的字符：%s" % s[i])
    if not tokens or not re.match(r"\d", tokens[-1]):
        raise ValueError("算式不完整")
    if tokens[0] in ("*", "/", "%", "**"):
        raise ValueError("算式开头缺少数字")
    try:
        val = _MathExpr(tokens).expr()
    except MathClarify:
        raise
    except (ValueError, IndexError, OverflowError, ZeroDivisionError) as e:
        raise ValueError("算式无法解析：%s" % e)
    if isinstance(val, complex):
        raise ValueError("复数结果不支持")
    compact = re.sub(r"\s+", "", s)
    disp = compact.replace("**", "^").replace("*", "×").replace("/", "÷")
    return {"expr": compact, "display": disp, "value": val}


def _cont_math(lead: str, opw: str, num_s: str, memory: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """「再乘以2」「然后加10」这类接着上一轮结果续算；没有上一轮结果时退回普通算式。"""
    opmap = {"乘以": "*", "乘": "*", "除以": "/", "除": "/", "加上": "+", "加": "+", "减去": "-", "减": "-"}
    op = opmap[opw]
    if memory and memory.get("value") is not None:
        prev = _fmtnum(float(memory["value"]))
        prev_expr = memory.get("display") or memory["expr"]
        if "..." in prev_expr or "…" in prev_expr:
            prev_expr = None  # 数列求和没有可续算的普通表达式，改用数值继续算
        if prev_expr and re.fullmatch(r"[\d.+\-*/%()^ ]+", prev_expr):
            r = _eval_math_expr("(%s)%s%s" % (prev_expr, op, num_s))
        else:
            r = _eval_math_expr("(%s)%s%s" % (_fmtnum(float(memory["value"])), op, num_s))  # 上一步是数列/特殊结果：直接按数值续算
        prev_expr = prev_expr or _fmtnum(float(memory["value"]))
        r["steps"] = "在上一步结果 %s 的基础上：%s %s %s = %s" % (prev, prev, op.replace("*", "×").replace("/", "÷"), num_s, _fmtnum(r["value"]))
        r["display"] = "%s %s %s" % (prev, op.replace("*", "×").replace("/", "÷"), num_s)
        r["expr"] = "(%s)%s%s" % (prev_expr, op, num_s)
        return r
    if lead in ("再", "然后", "接着", "继续", "最后"):
        raise MathClarify("还没算过上一步，%s%s%s 没法续算。你想用哪个数%s%s？" % (lead, opw, num_s, opw, num_s), [
            {"label": "示例：先算 12+3，再乘以 %s" % num_s if opw in ("乘以", "乘") else "示例：从 12 开始%s %s" % (opw, num_s), "value": "__cancel__"},
            {"label": "取消", "value": "__cancel__"},
        ], "没有上一轮的计算结果可以接着算。")
    return _eval_math_expr("%s%s" % (num_s, op))


def _parse_math_text(text: str, memory: Dict[str, Any]) -> Dict[str, Any]:
    """从自然语言里解析出可计算的算式。返回 {expr, display, value, steps}；信息不全抛 MathClarify。"""
    raw = (text or "").strip()
    # 「再乘以2」「然后加10」这类续算：原文里「X乘以Y」的顺序要保留下来（_math_normalize 会把「乘以」换成「*」导致顺序丢失）
    _cont = re.match(r"^(再|然后|接着|继续|最后)?(?:把(?:它|结果|那个结果|上面的结果)?)?(乘以|乘|除以|除|加上|加|减去|减)上?(%s)$" % _NUM, raw)
    if _cont:
        # 续算单独处理：不看 memory 也能得到「再乘以2」的结构，再由下面第 1 步决定是否接上一轮结果
        return _cont_math(_cont.group(1) or "", _cont.group(2), _cont.group(3), memory)
    t = _math_normalize(raw)
    # 中文数字简单算式先识别（避免被「加/减/乘/除」归一化破坏）
    m_cn = re.fullmatch(r"(?:那|那么)?([零一二两三四五六七八九十]{1,3})(加上|加|乘以|乘|减去|减|除以|除)([零一二两三四五六七八九十]{1,3})(?:等于多少|等于几|是多少|呢)?", t)
    if m_cn:
        a, b = _cn_to_int(m_cn.group(1)), _cn_to_int(m_cn.group(3))
        if a is not None and b is not None:
            return _eval_math_expr("%d%s%d" % (a, {"加上": "+", "加": "+", "乘以": "*", "乘": "*", "减去": "-", "减": "-", "除以": "/", "除": "/"}[m_cn.group(2)], b))
    # 去掉「你能/帮我/请问…计算/算一下…吗」外壳
    t = re.sub(r"^(?:请问|请|麻烦你|麻烦|帮我|帮忙|给我)?(?:你能不能|能不能|你能|你会|你会不会|可以|可不可以)?", "", t)
    t = re.sub(r"^(?:计算|算一算|算一下|算下|算|求|求解)(?:一下)?", "", t)
    t = re.sub(r"(?:的结果)?(?:结果是多少|等于多少|等于几|是多少|是几|等于|得多少|多少|结果)?(?:呢|吗|啊|呀)?[？?！!。.]*$", "", t)
    t = t.strip("？?！!。.：:，,")
    # 口语里的「那……呢」「把上面结果……」
    t = re.sub(r"^(?:那|那么|还有|再问一下|顺便)", "", t)
    t = re.sub(r"^把(?:它|结果|那个结果|上面的结果|前面(?:的)?结果)?", "", t)
    if not re.match(r"^(?:再|然后|接着|继续|最后)?(?:把(?:它|结果|那个结果|上面的结果)?)?(?:乘以|乘|除以|除|加上|加|减去|减)上?%s$" % _NUM, t):
        t = re.sub(r"^(?:再|然后|接着|继续|最后)", "", t)  # 「再乘以2」的前缀不能删，下面的续算正则要靠它
    opmap = {"乘以": "*", "乘": "*", "除以": "/", "除": "/", "加上": "+", "加": "+", "减去": "-", "减": "-"}

    # 1) 「那 1+3+...+100 呢」「再乘以2」「然后加10」这类接着上一轮结果续算
    m = re.fullmatch(r"(?:再|然后|接着|继续|最后)?(?:把(?:它|结果|那个结果|上面的结果)?)?(乘以|乘|除以|除|加上|加|减去|减)上?(%s)" % _NUM, t)
    if m and memory and memory.get("value") is not None and not re.search(r"\d\s*[+\-*/]\s*$", t):
        prev = _fmtnum(float(memory["value"]))
        r = _eval_math_expr("(%s)%s%s" % (memory["expr"], opmap[m.group(1)], m.group(2)))
        r["steps"] = "在上一步结果 %s 的基础上：%s %s %s = %s" % (prev, prev, r["display"][len("(%s)" % memory["expr"]):].split(m.group(2), 1)[0] or opmap[m.group(1)].replace("*", "×").replace("/", "÷"), m.group(2), _fmtnum(r["value"]))
        r["display"] = "%s %s %s" % (prev, opmap[m.group(1)].replace("*", "×").replace("/", "÷"), m.group(2))
        return r
    m = re.fullmatch(r"(%s)\s*(乘以|乘|除以|除|加上|加|减去|减)\s*(%s)" % (_NUM, _NUM), t)
    if m:
        return _eval_math_expr("%s%s%s" % (m.group(1), opmap[m.group(2)], m.group(3)))
    m = re.fullmatch(r"(%s)([+\-*/])(%s)" % (_NUM, _NUM), t)
    if m:
        return _eval_math_expr(m.group(0))
    # 中文数字简单算式（归一化后只剩 ASCII 运算符）
    m = re.fullmatch(r"([零一二两三四五六七八九十]{1,3})([+\-*/])([零一二两三四五六七八九十]{1,3})", t)
    if m:
        a, b = _cn_to_int(m.group(1)), _cn_to_int(m.group(3))
        if a is not None and b is not None:
            return _eval_math_expr("%d%s%d" % (a, m.group(2), b))

    # 2) 数列求和：1+2+3+...+100 / 1+3+5+…+99 / 1加到100 / 从2加到100 / 1到100的和
    seq = re.search(r"(%s)([+])(%s)(?:[+](%s))*[+](\.{3,}|…+)[+](%s)(\+)?$" % (_NUM, _NUM, _NUM, _NUM), t)
    seq2 = re.search(r"(?:从)?(%s)(?:连续)?(?:加到|\+到|到)(%s)(?:的和|相加|之和|求和|加起来|的总和|和)?" % (_NUM, _NUM), t)
    if seq:
        head = re.findall(_NUM, seq.group(0)[: seq.start(5) - seq.start(0)])
        a, nxt, last = float(head[0]), float(head[1]), float(seq.group(6))
        step = nxt - a
        third = float(head[2]) if len(head) > 2 else a + 2 * step
        n = (last - a) / step + 1
        if abs(n - round(n)) > 1e-6 or n <= 0:
            raise MathClarify("末项 %s 与前面的规律（从 %s 起、每次加 %s）对不上，无法求和。" % (seq.group(6), head[0], _fmtnum(step)), [
                {"label": "按公差 %s 算到最后一项能落到的最大项（如 %s）" % (_fmtnum(step), _fmtnum(a + int((last - a) / step) * step)), "value": "__snap__"},
                {"label": "取消", "value": "__cancel__"},
            ], "数列末项与规律不匹配，我不知道你是想算到哪一项。", "seq")
        n_i = int(round(n))
        total = n_i * (a + last) / 2.0
        return {"expr": "等差数列求和", "display": "%s+%s+%s+...+%s" % (head[0], head[1], _fmtnum(third), seq.group(6)),
                "value": total,
                "steps": "这是等差数列：首项 %s，公差 %s，末项 %s，共 %d 项。\n和 = 项数 ×（首项 + 末项）÷ 2 = %d ×（%s + %s）÷ 2 = %s"
                         % (head[0], _fmtnum(step), seq.group(6), n_i, n_i, _fmtnum(a), _fmtnum(last), _fmtnum(total))}
    if seq2:
        a, b = float(seq2.group(1)), float(seq2.group(2))
        step = 1.0 if b >= a else -1.0
        n_i = int(round((b - a) / step)) + 1
        total = n_i * (a + b) / 2.0
        return {"expr": "等差数列求和", "display": "%s+%s+%s+...+%s" % (_fmtnum(a), _fmtnum(a + step), _fmtnum(a + 2 * step), _fmtnum(b)),
                "value": total,
                "steps": "这是等差数列：首项 %s，公差 %s，末项 %s，共 %d 项。\n和 = 项数 ×（首项 + 末项）÷ 2 = %d ×（%s + %s）÷ 2 = %s"
                         % (_fmtnum(a), _fmtnum(step), _fmtnum(b), n_i, n_i, _fmtnum(a), _fmtnum(b), _fmtnum(total))}

    # 3) 一般算式：取出连续的数字/运算符片段（含省略号、残缺情况做判断）
    mm = re.search(r"[0-9(][0-9+\-*/%()^.**]*(?:\.{2,3}|…+)?[0-9+\-*/%()^.*]*", t)
    if mm:
        frag = mm.group(0)
        if re.search(r"\.{2,}|…", frag):
            _heads = re.findall(_NUM, frag[: frag.find(".") if "." in frag else frag.find("…")])
            _hint = ""
            if len(_heads) >= 2:
                _hint = "（首项 %s、次项 %s → 公差 %s）" % (_heads[0], _heads[1], _fmtnum(float(_heads[1]) - float(_heads[0])))
            raise MathClarify("算式里有省略号，我不确定中间省略了哪些数：%s" % frag, [
                {"label": "这是等差数列：首项+次项+…+末项，按公差自动补全%s" % _hint, "value": "__series__"},
                {"label": "取消", "value": "__cancel__"},
            ], "省略号的含义需要确认。", "seq")
        if re.search(r"[+\-*/]", frag) and re.search(r"\d$", frag):
            try:
                return _eval_math_expr(frag)
            except ValueError:
                pass

    # 4) 信息不全：不硬猜，列前 N 项问用户
    if re.search(r"(?:%s)\s*(?:[+\-*/]|\+|加|减|乘|除)\s*(?:多少|几|\?|？|$)" % _NUM, t) or re.search(r"(?:加|减|乘|除)\s*(?:多少|几|\?|？|$)", t):
        raise MathClarify("算式没写完整：%s 后面的数是多少？" % t, [
            {"label": "直接补上这个数（例如回复 100，我会算 %s100）" % t, "value": "__free__"},
            {"label": "不要算了，取消", "value": "__cancel__"},
        ], "我只看到了算式的一部分，不清楚要算的数字。")
    raise MathClarify("没识别到要计算的算式，请写下完整算式，或从下面选一个示例：", [
        {"label": "示例：1+2+3+...+100 的和", "value": "1+2+3+...+100"},
        {"label": "示例：12×3+5", "value": "12×3+5"},
        {"label": "示例：2 的 10 次方", "value": "2的10次方"},
        {"label": "取消", "value": "__cancel__"},
    ], "我没看清要算什么。")


def _cn_to_int(s: str) -> Optional[int]:
    s = (s or "").strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if all(c in _CN_NUM for c in s) and len(s) == 1:
        return _CN_NUM[s]
    if s == "十":
        return 10
    if len(s) == 2 and s[0] == "十" and s[1] in _CN_NUM:
        return 10 + _CN_NUM[s[1]]
    if len(s) == 2 and s[0] in _CN_NUM and s[1] == "十":
        return _CN_NUM[s[0]] * 10
    if len(s) == 3 and s[0] in _CN_NUM and s[1] == "十" and s[2] in _CN_NUM:
        return _CN_NUM[s[0]] * 10 + _CN_NUM[s[2]]
    return None


def _extract_expr_frag(text: str, memory: Optional[Dict[str, Any]] = None) -> str:
    """从自然语言里取出算式片段：如「算一下 12+100」「帮我算一下 2的10次方」「那 1+3+...+99 呢」「再乘以2」。"""
    raw = (text or "").strip()
    # 0) 先看续算（「再乘以2」「然后加10」）：必须在替换中文运算词之前判断，保留运算词交给 _parse_math_text 接上一轮结果
    if memory and memory.get("value") is not None and re.fullmatch(r"(?:再|然后|接着|继续|最后)(?:把(?:它|结果|那个结果|上面的结果)?)?(?:乘以|乘|除以|除|加上|加|减去|减)上?%s" % _NUM, raw):
        return raw
    # 1) 去掉常见外壳/语气词（长词在前，避免误删）
    s = re.sub(r"^(?:请问|请|麻烦你|麻烦|帮我|帮忙|给我)?(?:你能不能|能不能|你能|你会|你会不会|可以|可不可以)?", "", raw)
    s = re.sub(r"^(?:计算一下|计算|算一算|算一下|算下|算|求一下|求|求解)", "", s)
    s = re.sub(r"(?:的结果)?(?:结果是多少|等于多少|等于几|是多少|是几|等于|得多少|多少|结果)?(?:呢|吗|啊|呀)?[？?！!。.]*$", "", s)
    s = re.sub(r"^(?:那|那么|还有|再问一下|顺便)", "", s)
    s = re.sub(r"^把(?:它|结果|那个结果|上面的结果|前面(?:的)?结果)?", "", s)
    s = re.sub(r"^(?:再|然后|接着|继续|最后)", "", s)
    s = s.replace("＋", "+").replace("－", "-").replace("×", "*").replace("÷", "/").replace("（", "(").replace("）", ")")
    # 2) 「2的10次方」「5的平方」这类保留中文运算词；其余把中文运算词换成 ASCII
    if re.search(r"的.*(?:次方|平方|立方)", s) or re.search(r"\d\s*(?:加|减|乘|除)\s*\d", s):
        return s.strip()
    s = s.replace("乘以", "*").replace("除以", "/").replace("加上", "+").replace("减去", "-")
    if re.search(r"\d", s) and re.search(r"\.{2,}|…", s):
        return s.strip()
    if re.fullmatch(r"[\d+\-*/%().^ ]+", s.strip()) and re.search(r"\d", s):
        return s.strip()
    mm = re.search(r"[0-9(][0-9+\-*/%()^.**]*(?:\.{2,3}|…+)?[0-9+\-*/%()^.*]*", s)
    return mm.group(0).strip() if mm else s.strip()


def _op_math_eval(a: Dict[str, Any], memory: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    memory = memory if memory is not None else {}
    text = str(a.get("expr") or a.get("text") or "").strip()
    text = _extract_expr_frag(text, memory) or text
    res = _parse_math_text(text, memory)
    val = res["value"]
    memory["expr"] = res["expr"]
    memory["value"] = val
    memory["display"] = res.get("display") or res["expr"]  # 续算时展示上一步算式，而不是「等差数列求和」这类概括名
    memory["at"] = time.time()
    res["display"] = res.get("display") or res.get("expr")
    res["value"] = _fmtnum(val)  # 整数不带小数点、大数转科学计数，避免 1e+100 这类难读格式
    res["steps_block"] = ("\n· 过程：" + res["steps"].replace("\n", " ")) if res.get("steps") else ""
    return res


def _op_web_explain(a: Dict[str, Any], memory: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """解释类问答（为什么/原因/怎么样/值得吗/怎么读）：多引擎联网检索，归纳成摘要。"""
    topic = str(a.get("topic") or "").strip()
    if not topic:
        raise SkillExecError("没识别到要解释的问题")
    res, engine, used = _web_search_best(topic, limit=6)
    sm = _op_summarize({"topic": used or topic, "results": res, "max_points": 3})
    if not sm["summary"] and not sm["points"]:
        raise SkillExecError("联网检索没有归纳出可用的答案")
    sm["engine"] = engine
    # 带上实际取到的结果条目（来源标题/链接），验证与追溯时据此核对「确实取到了真实结果」
    sm["results"] = [{"title": x.get("title") or "", "url": x.get("url") or "", "snippet": (x.get("snippet") or "")[:120]}
                     for x in (res or [])[:6] if isinstance(x, dict)]
    return sm


def _result_score(r: Dict[str, Any], topic: str) -> float:
    tl = topic.lower()
    title = _clean_title(r.get("title") or "")
    hay = (title + " " + (r.get("snippet") or "")).lower()
    all_low = (r.get("title") or "") + " " + (r.get("url") or "")
    all_low = all_low.lower()
    sc = 0.0
    if tl and tl in title.lower():
        sc += 3.0
    if tl and tl in hay:
        sc += 1.5
    if tl and title.lower().startswith(tl):
        sc += 1.2
    if re.search(r"(百科|维基|wikipedia|baike)", all_low):
        sc += 1.6
    elif re.search(r"(gov|edu|新华|人民网|中国科学院|科学|教程|docs|ibm|runoob|zhihu)", all_low):
        sc += 0.6
    if re.search(r"(官网|官方网站|商城|购买|下载|旗舰店)", title.lower()):
        sc -= 0.8
    if len(r.get("snippet") or "") >= 40:
        sc += 0.6
    return sc


def _sentence_score(sent: str, topic: str, title: str, idx: int) -> float:
    tl = topic.lower()
    low = sent.lower()
    sc = 0.0
    if tl and tl in low:
        sc += 3.0
    if tl and tl in title.lower():
        sc += 1.0
    if re.search(r"(百科|维基)", title):
        sc += 0.5
    head = sent[: max(14, len(topic) + 4)]
    if re.search(r"(是指|是一种|是研究|是由|是|指|称为|叫做|属于|用于|利用)", head):
        sc += 1.6
    elif "是" in sent[:60]:
        sc += 1.2
    if re.search(r"(是一种|是指|称为|定义为|叫做)", sent):
        sc += 1.2
    L = len(sent)
    if 16 <= L <= 95:
        sc += 1.5
    elif L > 120:
        sc -= 1.0
    if idx == 0:
        sc += 0.8
    if re.search(r"[？?]$", sent):
        sc -= 2.0
    # 影视/书籍条目式的「《XX》是由…联合出品」、演职员表句式不适合当知识摘要
    if sent.startswith("《") or re.search(r"(联合出品|执导|主演|上映|出品公司)", sent):
        sc -= 1.8
    return sc


def _op_summarize(a: Dict[str, Any]) -> Dict[str, Any]:
    topic = str(a.get("topic") or "").strip()
    results = a.get("results") or []
    max_points = int(a.get("max_points") or 2)
    if not results:
        raise SkillExecError("没有可供归纳的检索结果")
    ranked = sorted(results, key=lambda r: -_result_score(r, topic))
    best = ranked[0]
    best_title = _clean_title(best.get("title") or "")
    cands: List[Dict[str, Any]] = []
    for ri, r in enumerate(ranked[:4]):
        title = _clean_title(r.get("title") or "")
        raw_all = ((r.get("title") or "") + " " + (r.get("url") or "")).lower()
        if re.search(r"(百科|维基|wikipedia|baike)", raw_all):
            bonus = 0.8
        elif re.search(r"(官网|官方网站|商城|旗舰店)", title.lower()):
            bonus = -1.2
        else:
            bonus = 0.0
        for si, sent in enumerate(_split_sentences(r.get("snippet") or "")):
            cands.append({"text": sent, "ri": ri, "si": si,
                          "score": _sentence_score(sent, topic, title, si) + bonus + (1.5 if ri == 0 else 0.0) + (0.3 if ri == 1 else 0.0)})
    cands.sort(key=lambda c: -c["score"])
    uniq: List[Dict[str, Any]] = []
    seen = set()
    for c in cands:
        key = re.sub(r"\W+", "", c["text"])[:12]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    if uniq:
        main = uniq[0]["text"]
        main = re.sub(r"^[^，。]{2,12}?的定义[:：\s]+", "", main).strip()
        used = {uniq[0]["ri"]}
        src_res = ranked[uniq[0]["ri"]] if uniq[0]["ri"] < len(ranked) else best
    else:
        main = _clean_title(best.get("snippet") or "")[:120]
        used = {0}
        src_res = best
    src_title = _clean_title(src_res.get("title") or "")
    summary = main
    points: List[str] = []
    total = len(summary)
    tl = topic.lower()
    for c in uniq[1:]:
        if c["ri"] in used:
            continue
        if c["text"] in summary or summary in c["text"]:
            continue
        if c["text"].endswith(("？", "?")):
            continue
        if tl and tl not in c["text"].lower():
            continue  # 要点必须与主题直接相关
        pt = re.sub(r"^[^，。]{2,12}?的定义[:：\s]+", "", c["text"]).strip()
        if not pt or total + len(pt) > 190:
            continue
        points.append(pt)
        used.add(c["ri"])
        total += len(pt)
        if len(points) >= max_points:
            break
    if not points:
        for c in uniq[1:]:
            if c["text"] in summary or summary in c["text"]:
                continue
            if c["text"].endswith(("？", "?")):
                continue
            if tl and tl not in c["text"].lower():
                continue
            pt = re.sub(r"^[^，。]{2,12}?的定义[:：\s]+", "", c["text"]).strip()
            if pt:
                points.append(pt)
                break
    pts = [p.rstrip("。；;. ").strip() for p in points]
    pts = [p for p in pts if p]
    points_block = ("\n· 要点：" + "；".join(pts) + "。") if pts else ""
    return {"topic": topic, "headline": best_title, "summary": summary, "points": points,
            "points_block": points_block, "source_title": src_title or best_title,
            "source_url": src_res.get("url") or best.get("url") or "", "used_results": len(ranked)}


# ---------- 新技能蓝图：跟着对话现场学会，不写死领域 ----------

def _blueprint_for_bp(bp_id: str) -> Optional[Dict[str, Any]]:
    return next((b for b in all_blueprints() if b.get("blueprint_id") == bp_id), None)


def _math_blueprint() -> Dict[str, Any]:
    return {
        "blueprint_id": "bp_math_eval",
        "tool_name": "skill_math_expr",
        "description": "现场学会的计算技能：安全解析算术表达式、中文运算词、等差数列/省略号求和，并能接着上一轮结果续算（纯代码求值，不用 eval）",
        "param_kind": "expr",
        "default_args": {},
        "test_args": [{"expr": "1+2+3+...+100"}, {"expr": "12*3+5"}, {"expr": "2的10次方"}],
        "cache_ttl": 0,
        "requires_approval": False,
        "override_tools": ["calculator", "echo"],
        "match_any": ["计算", "算一下", "算一算", "算算", "求一下", "求和", "加起来", "加", "减", "乘以", "乘", "除以",
                      "次方", "平方", "立方", "等于多少", "等于几", "...", "…", "calculate", "+", "-", "*", "/"],
        "exclude_any": ["天气", "空气质量", "汇率", "换多少", "打开", "启动", "文件", "目录", "agent", "系统", "健康", "体检"],
        "slot_pool": ["1+2+3+...+100", "12*3+5", "2的10次方", "25乘以4", "(12+8)*3", "1减去3", "100除以7", "2的平方"],
        "train_templates": [
            "{e}等于多少", "算一下{e}", "计算{e}", "帮我算{e}", "请问{e}是多少", "算一算{e}", "{e}是多少",
            "帮我计算一下{e}", "{e}等于几", "你能计算{e}吗", "求{e}", "计算一下{e}", "算算{e}", "{e}得多少", "那{e}呢",
        ],
        "holdout_templates": ["能不能帮我算一下{e}", "麻烦告诉我{e}的结果", "你知道{e}等于多少吗", "帮我求一下{e}"],
        "pipeline": [
            {"op": "math_eval", "as": "r", "args": {"expr": "$args.expr"}},
            {"op": "render", "as": "final", "args": {
                "template": "【计算】{r.display} = {r.value}{r.steps_block}",
                "extra": {"expr": "$r.expr", "value": "$r.value", "display": "$r.display"},
            }},
        ],
        "verify": {"kind": "math_distinct", "desc": "三个不同算式得到三个不同且正确的结果（1+2+3+...+100=5050、12*3+5=41、2的10次方=1024），表达式未写死"},
    }


def _count_blueprint() -> Dict[str, Any]:
    return {
        "blueprint_id": "bp_desktop_count",
        "tool_name": "skill_count_dir",
        "description": "现场学会的统计技能：数一数某个目录（默认桌面）里有多少个文件/文件夹（只读，不修改任何文件）",
        "param_kind": "count",
        "default_args": {"path": "~/Desktop", "kind": "files"},
        "test_args": [{"path": os.path.join(BASE, "runtime"), "kind": "files"},
                      {"path": os.path.join(BASE, "train"), "kind": "files"}],
        "cache_ttl": 0,
        "requires_approval": False,
        "override_tools": ["list_dir", "read_file", "calculator", "echo"],
        "match_any": ["多少个文件", "几个文件", "多少文件", "文件数量", "文件总数", "有多少个文件夹", "几个文件夹",
                      "多少个文件夹", "有多少个东西", "有多少东西", "多少个项目", "共有多少文件", "有多少项", "数量是多少"],
        "exclude_any": ["天气", "空气质量", "汇率", "agent", "系统"],
        "train_templates": [
            "我桌面有多少个文件", "桌面上有多少个文件", "桌面里有几个文件", "帮我数一下桌面有多少个文件",
            "我桌面上文件有多少", "计算机桌面有多少个文件", "桌面文件数量是多少", "我桌面有多少个文件夹",
            "桌面上有几个文件夹", "桌面有多少个东西", "帮我看看桌面有多少文件", "我桌面上一共有多少个文件",
            "桌面里一共有几个文件", "我的桌面有多少个文件", "数数桌面上有多少个文件", "桌面有多少项",
        ],
        "holdout_templates": ["能否告诉我桌面上有多少个文件", "帮我统计一下桌面文件的数量", "我电脑桌面上总共几个文件"],
        "pipeline": [
            {"op": "a_count", "as": "c", "args": {"path": "$args.path", "kind": "$args.kind"}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "【{c.dir_name} 统计】\n"
                    "· 目录：{c.path}\n"
                    "· 文件 {c.files} 个，文件夹 {c.dirs} 个（未计入 {c.hidden} 个隐藏项）\n"
                    "· 前 10 项：{c.preview}\n"
                    "· 说明：只读统计，不修改任何文件。"
                ),
                "extra": {"path": "$c.path", "count": "$c.count", "files": "$c.files", "dirs": "$c.dirs"},
            }},
        ],
        "verify": {"kind": "count_distinct", "desc": "两个不同目录的文件数由实际目录内容决定（与 os.listdir 实数一致，数量未写死）"},
    }


def _kb_qa_blueprint() -> Dict[str, Any]:
    return {
        "blueprint_id": "bp_kb_qa",
        "tool_name": "skill_kb_qa",
        "description": "现场学会的开放域问答技能：推荐/攻略/做法/含义类问题先查本地知识缓存与本地资料，再联网（Bing/360 多引擎取最相关结果），归纳成摘要和要点",
        "param_kind": "topic",
        "default_args": {},
        "test_args": [{"topic": "汕头美食有哪些"}, {"topic": "红烧肉的做法"}],
        "cache_ttl": 43200,
        "requires_approval": False,
        "override_tools": ["calculator", "echo", "read_file", "list_dir", "enable_agent", "system_health", "system_info"],
        "local_first": True,
        "match_any": ["有哪些", "有什么好吃", "有什么好玩的", "有什么好玩", "好吃的", "好吃吗", "推荐一下", "推荐", "美食",
                      "小吃", "好玩的地方", "值得去吗", "值得一去", "好玩吗", "做法", "怎么做", "怎么做好吃", "怎么读",
                      "怎么念", "怎么发音", "读音", "是什么意思", "什么梗", "原理", "功效", "作用", "好吃", "好吃吗"],
        "exclude_any": ["你是什么", "你是谁", "你是哪", "什么模型", "你叫什么", "你是人", "你能做", "你怎么", "你好", "帮助",
                        "几点了", "什么时间", "什么时候", "今天几号", "天气", "气温", "空气质量", "汇率", "换多少", "多少人民币",
                        "美元", "欧元", "打开", "启动", "扫描", "列出", "回显", "重复", "系统健康", "体检", "系统信息",
                        "列目录", "读一下", "agent", "智能体", "桌面", "文件", "目录", "算一下", "计算"],
        "slot_pool": ["汕头美食有哪些", "汕头有什么好吃的", "汕头好玩的地方", "西红柿炒鸡蛋怎么做", "红烧肉的做法",
                      "汕头香辣鸡腿饭", "香辣鸡腿饭", "Python怎么读", "汕头美食推荐", "潮汕牛肉丸好吃吗",
                      "牛肉丸怎么做", "咖啡因的作用", "碳中和是什么意思", "光合作用的原理", "端午节有哪些习俗",
                      "汕头有什么特色小吃", "白切鸡怎么做", "Java怎么读", "推荐一下汕头美食", "汕头值得去吗"],
        "train_templates": [
            "{t}有哪些", "{t}有什么推荐", "{t}怎么做", "{t}的做法", "{t}怎么读", "{t}是什么意思", "{t}有什么好吃的",
            "推荐一下{t}", "介绍一下{t}好吃吗", "{t}好吃吗", "{t}好玩吗", "{t}值得去吗", "{t}的功效", "{t}的作用",
            "{t}的原理", "{t}有什么好玩的", "请问{t}", "{t}怎么做好吃", "{t}有什么特色", "推荐{t}", "{t}有什么",
            "听说{t}不错", "{t}怎么样", "我想了解{t}", "{t}怎么念",
        ],
        "holdout_templates": ["能不能推荐一下{t}", "麻烦说说{t}", "你知道{t}吗", "想问问{t}怎么样", "{t}到底好不好"],
        "pipeline": [
            {"op": "a_kb_fill", "as": "kb", "args": {"topic": "$args.topic", "max_points": 3, "refresh": "$args.refresh"}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "【{kb.topic}】\n"
                    "{kb.summary}{kb.points_block}\n"
                    "来源：{kb.source_title}（{kb.source_url}）\n"
                    "· 已归纳为摘要与要点并写入本地知识缓存（{kb.origin_label}）；说「刷新」可强制重新联网。"
                ),
                "extra": {"topic": "$kb.topic", "summary": "$kb.summary", "points": "$kb.points",
                          "source_title": "$kb.source_title", "source_url": "$kb.source_url", "origin": "$kb.origin",
                          "engine": "$kb.engine", "options": "$kb.options", "results": "$kb.results"},
            }},
        ],
        "verify": {"kind": "kb_distinct", "desc": "两个不同生活类问题都取到真实结果并归纳出不同摘要与来源（查询词未写死）"},
    }


def _web_explain_blueprint() -> Dict[str, Any]:
    return {
        "blueprint_id": "bp_web_explain",
        "tool_name": "skill_web_explain",
        "description": "现场学会的解释类问答技能：为什么/原因/怎么样/有什么区别类问题多引擎联网检索并归纳",
        "param_kind": "topic",
        "default_args": {},
        "test_args": [{"topic": "为什么天空是蓝色的"}, {"topic": "为什么会有四季"}],
        "cache_ttl": 43200,
        "requires_approval": False,
        "override_tools": ["calculator", "echo", "read_file", "list_dir", "enable_agent", "system_health", "system_info"],
        "local_first": True,
        "match_any": ["为什么", "为啥", "为什么会有", "的原因", "原因是什么", "有什么区别", "区别是什么", "怎么回事", "的原理"],
        "exclude_any": ["你是什么", "你是谁", "你是哪", "什么模型", "你叫什么", "什么时间", "什么时候", "今天几号", "天气",
                        "空气质量", "汇率", "系统", "健康", "体检", "agent", "文件"],
        "slot_pool": ["为什么天空是蓝色的", "为什么会有四季", "为什么海水是咸的", "为什么星星会眨眼", "为什么会有彩虹",
                      "为什么人会打哈欠", "为什么叶子是绿色的", "为什么月亮有阴晴圆缺", "为什么飞机能飞",
                      "咖啡为什么能提神", "为什么冬天会下雪", "为什么猫喜欢晒太阳"],
        "train_templates": [
            "{t}", "{t}呢", "{t}是怎么回事", "请问{t}", "帮我查查{t}", "解释一下{t}", "{t}的原因是什么", "我想知道{t}",
            "知道{t}吗", "给我讲讲{t}", "为什么{t}", "{t}有啥原因", "问问{t}", "说说{t}的原因", "好奇心：{t}",
        ],
        "holdout_templates": ["能不能解释一下{t}", "麻烦讲讲{t}", "你知道{t}的原因吗", "{t}到底是怎么一回事"],
        "pipeline": [
            {"op": "web_explain", "as": "ex", "args": {"topic": "$args.topic", "max_points": 3}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "【{args.topic}】\n"
                    "{ex.summary}{ex.points_block}\n"
                    "来源：{ex.source_title}（{ex.source_url}）\n"
                    "· 已归纳为最佳结果摘要并写入本地缓存（TTL 内再问不联网；说「刷新」可强制重新联网）。"
                ),
                "extra": {"topic": "$args.topic", "summary": "$ex.summary", "points": "$ex.points",
                          "source_title": "$ex.source_title", "source_url": "$ex.source_url", "options": "$ex.options",
                          "results": "$ex.results"},
            }},
        ],
        "verify": {"kind": "web_distinct", "desc": "两个不同问题联网检索都取到真实结果并归纳出不同摘要（问题未写死）"},
    }


def _open_app_clarify_blueprint() -> Dict[str, Any]:
    return {
        "blueprint_id": "bp_open_app_clarify",
        "tool_name": "skill_open_app_choices",
        "description": "现场学会的桌面动作技能：应用名不确定时先列前 N 个相近/已装应用让用户选，确认后再打开（不硬猜）",
        "param_kind": "app_choices",
        "default_args": {"round": 0},
        "test_args": [{"query": "Muse"}, {"query": "Safari"}],
        "cache_ttl": 0,
        "requires_approval": True,
        "override_tools": ["calculator", "echo", "read_file", "list_dir", "enable_agent"],
        "match_any": ["打开", "启动", "开启", "开一下", "运行", "open", "launch", "start"],
        "exclude_any": ["文件", "文件夹", "目录", "网址", "链接", "网页", "网站", "http://", "https://", "www.",
                        "健康", "体检", "检查", "状态", "日志", "记录", "文档", "图片", "邮件内容", "天气", "空气质量",
                        "汇率", "agent", "智能体", ".txt", ".md", ".json", ".py", ".js", ".html", ".pdf", ".doc",
                        ".xls", ".csv", ".log", ".png", ".jpg", ".zip"],
        "resource": "app_clarify",
        "slot_pool": ["Safari", "Calculator", "TextEdit", "Mail", "Calendar", "Notes", "Music", "Terminal", "System Settings", "Preview"],
        "train_templates": [
            "打开{app}", "帮我打开{app}", "启动{app}", "开启{app}", "运行{app}", "把{app}打开", "帮我启动{app}",
            "打开一下{app}", "{app}打开一下", "打开{app}应用", "启动一下{app}", "帮我开一下{app}", "把{app}启动起来",
            "给我打开{app}", "运行一下{app}", "启动{app}吧", "打开{app}软件", "麻烦打开{app}", "我要打开{app}",
        ],
        "holdout_templates": ["能否帮我启动{app}", "麻烦把{app}打开一下", "{app}帮我打开", "现在把{app}运行起来"],
        "pipeline": [
            {"op": "a_open_next", "as": "nx", "args": {"query": "$args.query", "rest": "$args.rest", "round": "$args.round"}},
            {"op": "render", "as": "final", "args": {"template": "{nx.name}", "extra": {"name": "$nx.name", "path": "$nx.path"}}},
        ],
        "verify": {"kind": "app_choices_distinct", "desc": "两个不同应用名都能解析到候选并带出后续候选（应用名未写死）"},
    }


def _open_app_multi_blueprint() -> Optional[Dict[str, Any]]:
    """澄清里用户回复「1和3 / 都要」→ 一次确认并打开多个应用（仍走审批、逐个真实启动，绝不伪造）。"""
    apps = _scan_apps()
    if len(apps) < 2:
        return None
    pool: List[str] = []
    for app in apps:
        for al in app["aliases"]:
            if len(al) >= 2 and al not in pool:
                pool.append(al)
    return {
        "blueprint_id": "bp_open_app_multi",
        "tool_name": "skill_open_app_multi",
        "description": "现场学会的桌面动作技能：一次打开多个本机已安装的应用（用户多选时用；运行时逐个确认存在并真实启动）",
        "param_kind": "app_multi",
        "default_args": {},
        "test_args": [{"names": [apps[0]["name"], apps[1]["name"]]},
                      {"names": [apps[min(2, len(apps) - 1)]["name"], apps[min(3, len(apps) - 1)]["name"]]}],
        "cache_ttl": 0,
        "requires_approval": True,
        "match_any": ["一起打开", "都打开", "全部打开", "同时打开", "一起启动", "都启动", "全部启动", "都要打开", "一并打开"],
        "exclude_any": ["文件", "文件夹", "目录", "网址", "链接", "网页", "网站", "http://", "https://", "www.", "健康", "体检",
                        "日志", "记录", "文档", "图片", "天气", "空气质量", "汇率", "agent", "智能体", "标签页", "窗口", "进程"],
        "override_tools": ["calculator", "echo", "read_file", "enable_agent", "list_dir"],
        "resource": "app_multi",
        "slot_pool": pool,
        "train_templates": [
            "打开{app}", "帮我打开{app}", "启动{app}", "开启{app}", "运行{app}", "把{app}打开", "帮我启动{app}",
            "打开一下{app}", "启动一下{app}", "帮我开一下{app}", "给我打开{app}", "运行一下{app}", "我要打开{app}",
            "打开{app}和{app}", "把{app}、{app}都打开",
        ],
        "holdout_templates": ["能否帮我启动{app}", "麻烦把{app}打开一下", "现在把{app}运行起来", "{app}帮我打开"],
        "pipeline": [
            {"op": "app_list", "as": "apps", "args": {"names": "$args.names"}},
            {"op": "open_app", "as": "opened1", "args": {"path": "$apps.first"}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "已按你的多选逐个启动 {apps.count} 个应用：{apps.summary}。\n"
                    "· 已确认存在：\n{apps.out}\n"
                    "· 启动方式：系统 open 命令直接拉起已安装应用窗口（逐个真实启动，不经过 shell、不拼接命令参数）；需要确认的应用已逐一经过审批。"
                ),
                "extra": {"names": "$apps.names", "resolved": "$apps.resolved", "count": "$apps.count",
                          "first": "$apps.first"},
            }},
        ],
        "verify": {"kind": "app_list_distinct", "desc": "两组不同的多个应用名都逐个解析到真实存在且互不重复的 .app 路径（应用名未写死）"},
    }


def all_blueprints() -> List[Dict[str, Any]]:
    """蓝图骨架顺序即匹配优先级：
    1) 计算 / 目录统计 先于联网类（避免「1+2+3+...+100」被当成知识查询）；
    2) 预置数据查询（天气/空气/汇率）→ 文件查找 → 开放域知识（本地优先，Bing+360 多引擎）→ 解释类 → 打开网址 / 打开应用。"""
    bps = [_math_blueprint(), _count_blueprint()]
    bps.extend(BLUEPRINTS)
    bps.append(_find_file_blueprint())
    bps.append(_kb_qa_blueprint())
    bps.append(_web_explain_blueprint())
    bps.append(_web_search_blueprint())
    bps.append(_open_url_blueprint())
    multi_bp = _open_app_multi_blueprint()
    if multi_bp:
        bps.append(multi_bp)
    app_bp = _open_app_blueprint()
    if app_bp:
        bps.append(app_bp)
    return bps



class SkillExecError(Exception):
    pass


def _lookup(obj: Any, path: str, default: Any = None) -> Any:
    if not path:
        return obj
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return default
            cur = cur[part]
        elif isinstance(cur, (list, tuple)):
            try:
                idx = int(part)
            except ValueError:
                return default
            cur = cur[idx] if 0 <= idx < len(cur) else default
        else:
            return default
    return cur


def _resolve(val: Any, ns: Dict[str, Any]) -> Any:
    """解析参数引用：{"$": "path", "default": ...} 或精确字符串 "$path"。"""
    if isinstance(val, dict):
        if "$" in val and len(val) <= 2:
            return _lookup(ns, str(val["$"]), val.get("default"))
        return {k: _resolve(v, ns) for k, v in val.items()}
    if isinstance(val, list):
        return [_resolve(x, ns) for x in val]
    if isinstance(val, str) and re.match(r"^\$[A-Za-z0-9_.]+$", val):
        return _lookup(ns, val[1:])
    return val


def _render(template: str, scope: Any) -> str:
    def rep(m):
        key = m.group(1).strip()
        v = _lookup(scope, key, "")
        if isinstance(v, float):
            s = ("%.4f" % v).rstrip("0").rstrip(".")
            return s or "0"
        return "" if v is None else str(v)
    return re.sub(r"\{([^{}]+)\}", rep, template or "")


def _check_public_url(url: str) -> None:
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise SkillExecError("不允许的请求地址: %s" % url)
    try:
        infos = socket.getaddrinfo(u.hostname, None, socket.AF_INET)
    except socket.gaierror as e:
        raise SkillExecError("域名解析失败 %s: %s" % (u.hostname, e))
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise SkillExecError("已拦截内网/本机地址请求（防 SSRF）: %s" % ip)


# ---------------- 通用安全算子流水线解释器 ----------------

class PipelineRunner:
    def __init__(self, http_cache: Dict[str, Tuple[float, Any]],
                 app_resolver: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
                 app_opener: Optional[Callable[[str], Dict[str, Any]]] = None,
                 memory: Optional[Dict[str, Any]] = None):
        self.http_cache = http_cache
        self.app_resolver = app_resolver
        self.app_opener = app_opener
        self.memory: Dict[str, Any] = memory if memory is not None else {}  # 会话短期记忆：上一轮计算的表达式/结果
        self.settings = None  # 由 Runtime 注入，用于读取运行时开关

    def _cfg(self) -> Dict[str, Any]:
        return self.settings.get() if self.settings is not None else {}

    def run(self, steps: List[Dict[str, Any]], args: Dict[str, Any],
            cache_ttl: int = 600) -> Dict[str, Any]:
        ns: Dict[str, Any] = {"args": args}
        for step in steps:
            op = step["op"]
            raw_args = step.get("args") or {}
            a = {k: _resolve(v, ns) for k, v in raw_args.items()}
            if op == "http_json" and a.get("url_tpl"):
                a["url"] = _render(str(a["url_tpl"]), ns)
            if op == "pick" and a.get("path_tpl"):
                a["path"] = _render(str(a["path_tpl"]), ns)
            if op == "zip_rows":
                a = self._prep_zip(raw_args, ns)
            out = self._apply(op, a, ns, cache_ttl)
            if step.get("as"):
                ns[step["as"]] = out
        final = ns.get("final")
        if isinstance(final, str):
            return {"text": final, "data": {}}
        if isinstance(final, dict) and "text" in final:
            out = dict(final)
            out["data"] = _resolve(out.get("data") or {}, ns)
            return out
        raise SkillExecError("流水线末尾必须产出 final（含 text 字段）")

    @staticmethod
    def _prep_zip(raw_args: Dict[str, Any], ns: Dict[str, Any]) -> Dict[str, Any]:
        cols = {}
        for cname, spec in (raw_args.get("columns") or {}).items():
            if isinstance(spec, dict) and "from" in spec:
                vals = _resolve(spec["from"], ns)
                vals = vals if isinstance(vals, list) else []
                if "table" in spec:
                    tbl = spec["table"]
                    vals = [str(tbl.get(str(x), x)) for x in vals]
                cols[cname] = vals
            else:
                vals = _resolve(spec, ns)
                cols[cname] = vals if isinstance(vals, list) else []
        return {"columns": cols, "limit": raw_args.get("limit", 5)}

    def _apply(self, op: str, a: Dict[str, Any], ns: Dict[str, Any], cache_ttl: int) -> Any:
        if op == "http_json":
            url = str(a.get("url") or "")
            params = {k: v for k, v in (a.get("params") or {}).items() if v is not None}
            full_url = (url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)) if params else url
            _check_public_url(full_url)
            now = time.time()
            if full_url in self.http_cache and now - self.http_cache[full_url][0] < max(30, cache_ttl):
                return self.http_cache[full_url][1]
            timeout = min(25, max(3, int(a.get("timeout") or 15)))
            req = urllib.request.Request(full_url, headers={"User-Agent": "LocalAgent-SkillRunner/1.0"})
            obj = None
            last_err: Optional[Exception] = None
            for attempt in range(2):  # 偶发握手/连接超时：重试一次，仍失败就给出可读的错误，不让异常裸奔导致整个请求断开
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as r:
                        obj = json.loads(r.read().decode("utf-8"))
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(0.6)
            if last_err is not None:
                raise SkillExecError("联网查询失败（%s）：%s。请稍后说「刷新」重试。" % (urllib.parse.urlparse(full_url).netloc, last_err))
            self.http_cache[full_url] = (now, obj)
            return obj

        if op == "pick":
            src = a.get("from")
            path = str(a.get("path") or "")
            return _lookup(src if src is not None else a, path, a.get("default")) if path else src

        if op == "require":
            v = a.get("value")
            if v is None or v == "" or v == [] or v == {}:
                raise SkillExecError("未查到目标数据（关键字段为空），请检查输入参数")
            return v

        if op == "map_table":
            v = a.get("value")
            return (a.get("table") or {}).get(str(v), a.get("default", str(v)))

        if op == "classify_num":
            v = a.get("value")
            if v is None:
                return a.get("default", "未知")
            v = float(v)
            for band in a.get("bands") or []:
                if float(band[0]) <= v <= float(band[1]):
                    return band[2]
            return a.get("default", "未知")

        if op == "zip_rows":
            cols = a.get("columns") or {}
            limit = int(a.get("limit") or 5)
            n = min([len(v) for v in cols.values() if isinstance(v, list)] + [limit])
            return [{k: v[i] for k, v in cols.items()} for i in range(max(0, n))]

        if op == "map_template":
            return [_render(str(a.get("template") or ""), it) for it in (a.get("items") or []) if isinstance(it, dict)]

        if op == "join":
            return str(a.get("sep", "\n")).join(str(x) for x in (a.get("items") or []))

        if op == "mul":
            return float(a.get("x") or 1.0) * float(a.get("y") or 1.0)

        if op == "render":
            return {"text": _render(str(a.get("template") or ""), ns), "data": a.get("extra") or {}}

        if op == "web_search":
            if not self._cfg().get("web_search_enabled", True):
                raise SkillExecError("联网检索已在设置中关闭")
            return _op_web_search(a)

        if op == "summarize":
            return _op_summarize(a)

        if op == "find_file":
            return _op_find_file(str(a.get("query") or ""), limit=int(a.get("limit") or 3))

        if op == "math_eval":
            return _op_math_eval(a, self.memory)  # type: ignore[attr-defined]

        if op == "kb_answer":
            return _op_kb_answer(a, self.memory)  # type: ignore[attr-defined]

        if op == "web_explain":
            return _op_web_explain(a, self.memory)  # type: ignore[attr-defined]

        if op == "a_open_next":
            return self._op_a_open_next(a, ns)

        if op == "a_count":
            return self._op_a_count(a, ns)

        if op == "a_kb_fill":
            return self._op_a_kb_fill(a, ns)

        if op == "a_still_missing":
            return self._op_a_still_missing(a, ns)

        if op == "app_list":
            return self._op_app_list(a, ns)

        if op == "resolve_app":
            name = str(a.get("name") or "").strip()
            app = self.app_resolver(name) if self.app_resolver else find_app(name)
            if not app:
                raise SkillExecError("本机未找到应用「%s」（已扫描 /Applications、~/Applications、/System/Applications 等目录）" % name)
            return {"name": app["name"], "path": app["path"], "bundle_id": app.get("bundle_id", "")}

        if op == "open_app":
            path = str(a.get("path") or "")
            if not self.app_opener:
                raise SkillExecError("当前运行时不支持打开应用")
            return self.app_opener(path)

        if op == "open_url":
            url = str(a.get("url") or "").strip()
            u = urllib.parse.urlparse(url)
            if u.scheme not in ("http", "https") or not u.netloc:
                raise SkillExecError("只允许打开 http/https 网址：%s" % url)
            if sys.platform != "darwin":
                raise SkillExecError("当前系统暂不支持用 open 命令打开网址")
            res = subprocess.run(["/usr/bin/open", url], capture_output=True, text=True, timeout=10)
            if res.returncode != 0:
                raise SkillExecError("打开网址失败：%s" % ((res.stderr or res.stdout or "").strip() or res.returncode))
            return {"opened": True, "url": url}

        raise SkillExecError("未知安全算子: %s" % op)

    # ---------- 澄清/多选类算子（循环向用户列前 N 项让用户挑，不硬猜） ----------
    def _op_a_open_next(self, a: Dict[str, Any], ns: Dict[str, Any]) -> Any:
        q = str(a.get("query") or "").strip()
        rest = a.get("rest") if a.get("rest") is not None else []
        if not isinstance(rest, list):
            rest = []
        if not rest:
            # 和澄清里列给用户的候选保持完全一致：先按名称相近度取前 12 个，找不到再退到字符重叠的模糊匹配
            cands, _why = _app_candidates(q, limit=12)
            if not cands:
                cands, _why = _fuzzy_apps(q, limit=12)
            rest = [{"name": c["name"], "path": c["path"]} for c in cands]
        if not rest:
            raise SkillExecError("本机没有找到应用「%s」，已实时扫描 /Applications、~/Applications、/System/Applications 等目录。" % q)
        top = rest[:5]
        rest = rest[5:9]
        return {"name": top[0]["name"], "path": top[0]["path"], "rest": rest,
                "option": {"label": "%s（%s）" % (top[0]["name"], top[0]["path"]), "value": top[0]["name"],
                           "hint": top[0]["path"], "app": top[0]["name"]}}

    def _op_a_count(self, a: Dict[str, Any], ns: Dict[str, Any]) -> Any:
        path = os.path.expanduser(str(a.get("path") or "~/Desktop"))
        kind = str(a.get("kind") or "files")
        if not os.path.isdir(path):
            raise SkillExecError("目录不存在：%s" % path)
        try:
            names = os.listdir(path)
        except OSError as e:
            raise SkillExecError("读取目录失败：%s（%s）" % (path, e))
        files, dirs, hidden = [], [], 0
        for n in sorted(names):
            if n.startswith("."):
                hidden += 1
                continue
            (dirs if os.path.isdir(os.path.join(path, n)) else files).append(n)
        shown = {"files": files, "dirs": dirs, "all": files + dirs}.get(kind, files)
        preview = "、".join(shown[:10])
        if len(shown) > 10:
            preview += " …"
        return {"path": path, "dir_name": os.path.basename(path), "kind": kind, "count": len(shown),
                "files": len(files), "dirs": len(dirs), "hidden": hidden, "preview": preview}

    def _op_a_kb_fill(self, a: Dict[str, Any], ns: Dict[str, Any]) -> Any:
        """知识问答：本地知识缓存 → 本地资料 → 联网（Bing 主、360 辅，取最相关的一组），归纳成摘要。"""
        topic = str(a.get("topic") or "").strip()
        if not topic:
            raise SkillExecError("没识别到要查询的主题")
        max_points = int(a.get("max_points") or 3)
        refresh = bool(a.get("refresh"))
        now = time.time()
        ck = "local_knowledge|" + topic.lower()

        def _pts_block(pts: List[str]) -> str:
            ps = [str(x).rstrip("。；;. ").strip() for x in (pts or [])]
            ps = [x for x in ps if x][:3]
            return ("\n· 要点：" + "；".join(ps) + "。") if ps else ""

        cache_on = self._cfg().get("result_cache_enabled", True)
        local_on = self._cfg().get("local_first_enabled", True)
        if not refresh and cache_on:
            c = self.result_cache.get(ck)
            if c and now - c[0] < 86400 and c[1].get("answer"):
                ans = dict(c[1]["answer"])
                ans.update({"origin": "cache", "cache_age": round(now - c[0], 1),
                            "origin_label": "本地知识缓存，%.0f 分钟前学过" % ((now - c[0]) / 60.0)})
                ans.setdefault("points_block", _pts_block(ans.get("points") or []))
                ans.setdefault("results", [{"title": ans.get("source_title") or "", "url": ans.get("source_url") or ""}])
                return ans
        if not refresh and local_on and now - self._local_miss.get(topic.lower(), 0) >= 300:
            hits = self._local_lookup(topic)
            if hits:
                best = hits[0]
                raw = re.sub(r"[ \t\u3000]+", " ", best.get("snippet") or "").strip()
                sents: List[str] = []
                if raw:
                    sents = [x for x in _split_sentences(raw) if x and not x.lstrip().startswith("#")]
                    if len(sents) > 1 and not re.search(r"[。！？!?；;.…]$", raw):
                        sents = sents[:-1]
                    if not sents:
                        sents = _split_sentences(raw)
                if sents:
                    main_i = max(range(len(sents)), key=lambda i: (
                        topic.lower() in sents[i].lower(),
                        1 if re.search(r"(是|指|称为|叫做|定义|研究|利用|通过|包括|推荐|好吃|特色)", sents[i]) else 0,
                        1 if 16 <= len(sents[i]) <= 140 else 0, -i))
                    main = sents[main_i][:140]
                    pts = [x[:90] for i, x in enumerate(sents) if i != main_i][:max_points]
                else:
                    main, pts = raw[:140], []
                others = [h["name"] for h in hits[1:4] if h["name"] != best["name"]]
                ans = {"topic": topic, "summary": main, "points": pts, "points_block": _pts_block(pts),
                       "source_title": best["name"], "origin": "local", "origin_label": "本地资料，未联网",
                       "source_url": "file://" + urllib.parse.quote(best["path"]),
                       "path": best["path"], "others": others, "cache_age": 0,
                       "results": [{"title": best["name"], "url": "file://" + urllib.parse.quote(best["path"])}]}
                if cache_on:
                    self.result_cache[ck] = (now, {"text": main, "answer": ans})
                    self._save_result_cache()
                return ans
            self._local_miss[topic.lower()] = now
        if not self._cfg().get("web_search_enabled", True):
            raise SkillExecError("联网检索已在设置中关闭，且本地资料未找到相关内容")
        res, engine, used = _web_search_best(topic, limit=6)
        sm = _op_summarize({"topic": used or topic, "results": res, "max_points": max_points})
        if not sm["summary"] and not sm["points"]:
            raise SkillExecError("联网检索没有归纳出可用的答案")
        ans = {"topic": topic, "summary": sm["summary"], "points": sm["points"],
               "points_block": sm.get("points_block") or _pts_block(sm["points"]),
               "source_title": sm["source_title"], "source_url": sm["source_url"], "origin": "web",
               "origin_label": "联网检索：%s" % (engine or "搜索"), "engine": engine, "cache_age": 0,
               "results": [{"title": x.get("title") or "", "url": x.get("url") or "", "snippet": (x.get("snippet") or "")[:120]}
                           for x in (res or [])[:6] if isinstance(x, dict)]}
        if not refresh and cache_on:
            self.result_cache[ck] = (now, {"text": sm["summary"], "answer": ans})
            self._save_result_cache()
        return ans

    def _op_app_list(self, a: Dict[str, Any], ns: Dict[str, Any]) -> Any:
        """一次解析多个应用名，逐个确认都在本机真实存在（不启动），返回「应用名（路径）」列表。"""
        names = a.get("names") or []
        if isinstance(names, str):
            names = [x.strip() for x in re.split(r"[、,，;；]+", names) if x.strip()]
        resolved = []
        for n in names:
            app = self.app_resolver(str(n)) if self.app_resolver else find_app(str(n))
            if not app:
                raise SkillExecError("本机未找到应用「%s」，整批未执行（已扫描 /Applications、~/Applications、/System/Applications 等目录）" % n)
            resolved.append({"name": app["name"], "path": app["path"]})
        if not resolved:
            raise SkillExecError("没有可打开的应用")
        out = ""
        for i, r in enumerate(resolved, 1):
            out += ("\n" if out else "") + "%d. %s（%s）" % (i, r["name"], r["path"])
        return {"names": names, "resolved": resolved, "count": len(resolved), "out": out,
                "first": resolved[0]["path"], "summary": "、".join(r["name"] for r in resolved)}

    def _op_a_still_missing(self, a: Dict[str, Any], ns: Dict[str, Any]) -> Any:
        missing = self.get_missing()
        reqs = a.get("required") or []
        if isinstance(reqs, str):
            reqs = [reqs]
        still = [k for k in reqs if k in missing and missing[k].get("turn") == self._turn]
        return {"still": still, "required": list(reqs), "missing": {k: missing[k] for k in still}}


# ---------------- 参数化蓝图骨架（可被组合复用，不是对话路由 if-else） ----------------

def _geo_head() -> List[Dict[str, Any]]:
    return [
        {"op": "http_json", "as": "geo_raw", "args": {
            "url": "https://geocoding-api.open-meteo.com/v1/search",
            "params": {"name": "$args.city", "count": 1, "language": "zh", "format": "json"},
            "timeout": 10}},
        {"op": "pick", "as": "loc", "args": {"from": "$geo_raw", "path": "results.0", "default": None}},
        {"op": "require", "as": "loc", "args": {"value": "$loc", "message": "城市未找到"}},
    ]


BLUEPRINTS: List[Dict[str, Any]] = [
    {
        "blueprint_id": "bp_weather_openmeteo",
        "tool_name": "skill_weather",
        "description": "现场学会的查询技能：城市当前天气与未来三天预报（公开气象数据）",
        "param_kind": "city",
        "default_args": {"city": "北京", "_city_note": ""},
        "test_args": [{"city": "北京"}, {"city": "上海"}],
        "cache_ttl": 600,
        "match_any": ["天气", "气温", "温度多少", "下雨", "降雨", "下雪", "冷不冷", "热不热", "几度", "weather"],
        "exclude_any": ["cpu", "gpu", "显卡", "电脑温度", "处理器", "电池温度", "主板"],
        "train_templates": [
            "{c}天气", "{c}的天气", "{c}今天天气怎么样", "{c}明天天气如何", "查一下{c}天气",
            "查询{c}天气预报", "帮我看看{c}的天气", "{c}气温多少", "{c}现在多少度", "{c}冷不冷",
            "{c}热不热", "{c}会下雨吗", "想知道{c}的天气情况", "{c}天气预报查一下", "给我查下{c}天气",
            "{c}最近天气怎么样", "看看{c}气温", "{c}天气如何", "{c} weather", "weather in {c}",
            "今天{c}天气怎么样", "{c}明天下雨吗", "麻烦查下{c}气温", "{c}外面冷不冷", "{c}天气好吗",
            "了解一下{c}天气", "{c}的天气预报是什么", "告诉我{c}天气情况", "{c}今天几度", "查{c}天气",
            "{c}的天气状况", "{c}天气详情", "{c}室外气温", "{c}天气状态如何",
        ],
        "holdout_templates": [
            "{c}明天的天气状况详情如何", "能否告知{c}此刻室外气温数值",
            "{c}的天气详情怎么样", "{c}天气状态好不好",
        ],
        "pipeline": _geo_head() + [
            {"op": "http_json", "as": "wx_raw", "args": {
                "url": "https://api.open-meteo.com/v1/forecast",
                "params": {
                    "latitude": {"$": "loc.latitude"}, "longitude": {"$": "loc.longitude"},
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto", "forecast_days": 3}, "timeout": 10}},
            {"op": "pick", "as": "cur", "args": {"from": "$wx_raw", "path": "current"}},
            {"op": "map_table", "as": "cur_w", "args": {
                "value": {"$": "cur.weather_code"}, "table": WMO_TABLE, "default": "未知"}},
            {"op": "zip_rows", "as": "day_objs", "args": {
                "columns": {
                    "date": {"$": "wx_raw.daily.time"},
                    "code": {"from": {"$": "wx_raw.daily.weather_code"}, "table": WMO_TABLE},
                    "max": {"$": "wx_raw.daily.temperature_2m_max"},
                    "min": {"$": "wx_raw.daily.temperature_2m_min"},
                    "rain": {"$": "wx_raw.daily.precipitation_probability_max"},
                }, "limit": 3}},
            {"op": "map_template", "as": "day_lines", "args": {
                "items": "$day_objs", "template": "  {date}：{code}，{min}~{max}°C，降水概率 {rain}%"}},
            {"op": "join", "as": "day_text", "args": {"items": "$day_lines", "sep": "\n"}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "【{args.city}天气】{args._city_note}（来源：Open-Meteo 公开气象接口，观测时间 {cur.time}）\n"
                    "· 当前：{cur_w}，气温 {cur.temperature_2m}°C（体感 {cur.apparent_temperature}°C），"
                    "湿度 {cur.relative_humidity_2m}%，风速 {cur.wind_speed_10m} km/h\n"
                    "· 未来三天预报：\n{day_text}"
                ),
                "extra": {"resolved_name": "$loc.name", "lat": "$loc.latitude", "lon": "$loc.longitude",
                          "temp": "$cur.temperature_2m", "city_queried": "$args.city"},
            }},
        ],
        "verify": {"kind": "geo_distinct", "desc": "北京与上海返回坐标及天气各自对应（城市参数未写死）"},
    },
    {
        "blueprint_id": "bp_air_quality_openmeteo",
        "tool_name": "skill_air_quality",
        "description": "现场学会的查询技能：城市空气质量 AQI 与污染物（公开数据）",
        "param_kind": "city",
        "default_args": {"city": "北京", "_city_note": ""},
        "test_args": [{"city": "北京"}, {"city": "广州"}],
        "cache_ttl": 900,
        "match_any": ["空气质量", "aqi", "pm2.5", "pm2_5", "雾霾", "pm10"],
        "exclude_any": [],
        "train_templates": [
            "{c}空气质量", "查一下{c}空气质量", "{c}的空气质量怎么样", "{c}aqi多少", "查询{c}AQI",
            "{c}有雾霾吗", "帮我看看{c}空气质量指数", "{c}pm2.5高不高", "想知道{c}空气质量", "{c}空气好吗",
            "{c}空气污染情况", "{c}空气质量指数是多少", "今天{c}空气质量", "{c}现在空气质量如何",
            "给我查下{c}aqi", "{c}雾霾严重吗", "{c}空气质量报告", "{c} pm2.5", "{c} aqi", "{c} air quality",
        ],
        "holdout_templates": ["{c}当前空气洁净程度如何", "麻烦告知{c}的空气质量指数数值"],
        "pipeline": _geo_head() + [
            {"op": "http_json", "as": "aq_raw", "args": {
                "url": "https://air-quality-api.open-meteo.com/v1/air-quality",
                "params": {
                    "latitude": {"$": "loc.latitude"}, "longitude": {"$": "loc.longitude"},
                    "current": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,ozone,us_aqi",
                    "timezone": "auto"}, "timeout": 10}},
            {"op": "pick", "as": "cur", "args": {"from": "$aq_raw", "path": "current"}},
            {"op": "classify_num", "as": "level", "args": {
                "value": {"$": "cur.us_aqi"},
                "bands": [[0, 50, "优（一级）"], [51, 100, "良（二级）"], [101, 150, "轻度污染"],
                          [151, 200, "中度污染"], [201, 300, "重度污染"], [301, 999, "严重污染"]],
                "default": "未知"}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "【{args.city}空气质量】{args._city_note}（观测时间 {cur.time}，美标 AQI 口径）\n"
                    "· AQI：{cur.us_aqi}（{level}）\n"
                    "· PM2.5：{cur.pm2_5} μg/m³ | PM10：{cur.pm10} μg/m³\n"
                    "· 臭氧 O₃：{cur.ozone} | 二氧化氮 NO₂：{cur.nitrogen_dioxide} μg/m³"
                ),
                "extra": {"resolved_name": "$loc.name", "lat": "$loc.latitude",
                          "aqi": "$cur.us_aqi", "city_queried": "$args.city"},
            }},
        ],
        "verify": {"kind": "geo_distinct", "desc": "北京与广州返回坐标各自对应（城市参数未写死）"},
    },
    {
        "blueprint_id": "bp_currency_open",
        "tool_name": "skill_exchange_rate",
        "description": "现场学会的查询技能：货币汇率与金额换算（公开汇率数据）",
        "param_kind": "currency",
        "default_args": {"base": "USD", "target": "CNY", "amount": 1},
        "test_args": [{"base": "USD", "target": "CNY", "amount": 1},
                      {"base": "EUR", "target": "CNY", "amount": 1}],
        "cache_ttl": 1800,
        "match_any": ["汇率", "兑换", "换多少人民币", "美金换", "美元值", "兑人民币", "exchange rate"],
        "exclude_any": [],
        "train_templates": [
            "{b}汇率", "查一下{b}汇率", "{b}对{t}汇率", "1{b}等于多少{t}", "100{b}换多少{t}",
            "{b}兑{t}汇率是多少", "{b}汇率今天多少", "查询{b}兑换{t}", "{b}能换多少{t}",
            "1{b}值多少{t}", "{b}汇率实时查询", "{b}和{t}的汇率", "帮我查{b}汇率", "{b}换{t}怎么算",
        ],
        "holdout_templates": ["{b}折合{t}的参考比例是多少"],
        "pipeline": [
            {"op": "http_json", "as": "fx_raw", "args": {
                "url_tpl": "https://open.er-api.com/v6/latest/{args.base}",
                "params": {}, "timeout": 10}},
            {"op": "pick", "as": "rate", "args": {"from": "$fx_raw", "path_tpl": "rates.{args.target}"}},
            {"op": "require", "as": "rate", "args": {"value": "$rate", "message": "币种未找到"}},
            {"op": "mul", "as": "converted", "args": {"x": "$rate", "y": "$args.amount"}},
            {"op": "render", "as": "final", "args": {
                "template": (
                    "【汇率换算】（来源：open.er-api.com 公开汇率，更新时间 {fx_raw.time_last_update_utc}）\n"
                    "· 参考汇率：1 {args.base} = {rate} {args.target}\n"
                    "· {args.amount} {args.base} ≈ {converted} {args.target}"
                ),
                "extra": {"rate": "$rate", "converted": "$converted", "base": "$args.base", "target": "$args.target"},
            }},
        ],
        "verify": {"kind": "currency_distinct", "desc": "不同币种汇率不同且金额换算成比例（未写死）"},
    },
]

# 系统健康工具的训练样本（用于在线增量训练进自建模型）
HEALTH_TRAIN_TEMPLATES = [
    "查一下系统健康状况", "系统健康检查", "帮我做个系统体检", "电脑体检一下", "看看本机健康状况",
    "现在系统健康吗", "检查一下电脑状态", "机器健康状况怎么样", "给我看看系统健康报告", "运行状况健康吗",
    "电脑卡不卡帮我看看", "看看CPU占用和负载高不高", "查一下CPU占用率", "系统负载正常吗",
    "内存占用和可用内存情况", "内存压力大不大", "看看swap用了多少", "电池健康状态怎么样",
    "系统盘还剩多少空间", "检查硬盘剩余空间", "本机网络通不通", "电脑体检评分多少",
    "本地服务端口都在监听吗", "看看整机运行健康度", "做个全面系统健康检查", "电脑运行状态检查",
    "system health check", "check system health", "电脑现在状态还好吗", "帮我检查一下系统",
]


class SkillEvolver:
    def __init__(self, inference, tool_registry=None):
        self.inference = inference
        self.tools = tool_registry  # ToolRegistry 实例（用于动态注册已学工具）
        self._lock = threading.RLock()
        self.settings = None  # 由 Runtime 注入，用于读取运行时开关
        self.http_cache: Dict[str, Tuple[float, Any]] = {}
        self.result_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._calc_memory: Dict[str, Any] = {}  # 会话记忆：最近一次表达式/结果，支持「那 1+3+...+100 呢」「再乘以2」（必须在 runner 之前初始化）
        self._turn_is_clarify_reply = False   # 本轮是否在回应上一轮待澄清问题
        # 待澄清问题只认「发出它之后的下一句」：记录发出时的轮次号、已接上它（匹配/重问/回答）的轮次号
        self._turns_with_ask = set()           # 发出过待澄清问题的轮次号
        self._matched_turns = set()            # 已接上待澄清问题的轮次号
        self._turn_has_clarify_reply = False   # 本轮是否已收到过对它的澄清回复（同轮第二次问就只能算新话题）
        self._had_pending_at_turn_start = False
        self.runner = PipelineRunner(self.http_cache, app_resolver=find_app,
                                     app_opener=self._op_open_app, memory=self._calc_memory)
        # 知识问答算子（kb_fill）运行时要用到进化器的结果缓存与本地资料扫描：学习时也会在 runner 里先试跑验证，必须提前挂好
        self.runner.result_cache = self.result_cache
        self.runner._save_result_cache = self._save_result_cache
        self.runner._local_lookup = self._local_lookup
        self._local_miss: Dict[str, float] = {}  # 本地资料未命中的短期记忆，避免每次追问都重复扫描磁盘
        self.runner._local_miss = self._local_miss
        self.skills: Dict[str, Dict[str, Any]] = {}
        self.geo_cache: Dict[str, Any] = self._load_json(GEO_CACHE_FILE, {})
        self.geo_miss: set = set()
        self.pending: Dict[str, Any] = self._load_json(PENDING_FILE, {}) or {}
        if not isinstance(self.pending, dict) or "pending" not in self.pending:
            self.pending = {"pending": None}
        self.bus = None  # 由 Runtime 注入，用于推送 clarify 事件
        self._turn: int = 0  # 当前对话轮次计数（a_still_missing 算子用）
        self._missing: Dict[str, Any] = {}  # 本轮抽取参数时发现的缺失/歧义信息（由 missing_for 写入）
        self._pending_ctx: Dict[str, Any] = dict(self.pending.get("ctx") or {})  # 待澄清上下文（重启保留，回复时恢复）
        self.current_sid: Optional[str] = None
        self._init_loaded()

    def _cfg(self) -> Dict[str, Any]:
        return self.settings.get() if self.settings is not None else {}

    def begin_turn(self, sid: Optional[str] = None):
        """每轮对话开始：轮次 +1，清空本轮的缺失标记。"""
        self._turn += 1
        self._missing = {}
        self.current_sid = sid
        pv = self.pending.get("pending") if isinstance(self.pending, dict) else None
        if isinstance(pv, dict) and time.time() - float(pv.get("at") or 0) > 1200:
            pv = None
            self.pending["pending"] = None
            self.pending["ctx"] = {}
            self._save_pending()
        self._had_pending_at_turn_start = isinstance(pv, dict)
        self._turn_has_clarify_reply = False
        # 上一轮结束时还挂着的待澄清问题：本轮收到回复由 handle_clarify_reply 接管（是否作废按轮次判定，见 _pending_matches_turn）
        self._pending_ctx = dict(self.pending.get("ctx") or {}) if isinstance(self.pending, dict) else {}
        if self.get_pending() is None and self.pending.get("pending"):
            # 过期的待澄清问题：顺手清掉，避免残留
            self.pending["pending"] = None
            self.pending["ctx"] = {}
            self._pending_ctx = {}
            self._save_pending()

    def set_ctx(self, **kv):
        self._pending_ctx.update(kv)

    def current_ctx(self) -> Dict[str, Any]:
        # 保险：若 pending 里已有本轮写入的 ctx（set_ctx 之后又 _ask 前），以内存为准（已合并）
        return dict(self._pending_ctx or {})

    def get_missing(self) -> Dict[str, Any]:
        return self._missing

    def missing_for(self, tool_name: str, text: str, require_params: bool = False) -> Optional[Dict[str, Any]]:
        """通用「缺参数/有歧义」判断：返回 {question, reason, options, missing} 或 None（信息完整）。
        require_params=True 时：句子里根本没给参数（如只说「帮我算一下」「查一下有多少个文件」）也算缺失。"""
        spec = self.skills.get(tool_name) or {}
        kind = spec.get("param_kind")
        t = (text or "").strip()
        if kind == "expr":
            if require_params and not re.search(r"[0-9０-９零一二两三四五六七八九十百千万亿]", t):
                return {"question": "你想让我算什么？这句话里没有看到具体的数字或算式。",
                        "reason": "没看到要计算的数，我不替你猜。你可以直接回复算式，或选下面的示例：",
                        "options": [
                            {"label": "1+2+3+...+100 的和（等差数列求和）", "value": "1+2+3+...+100"},
                            {"label": "12×3+5", "value": "12*3+5"},
                            {"label": "2 的 10 次方", "value": "2的10次方"},
                            {"label": "取消", "value": "__cancel__"},
                        ], "missing": ["expr"]}
            try:
                _parse_math_text(t, self._calc_memory)
                return None
            except MathClarify as e:
                return {"question": e.question, "reason": e.reason, "options": e.options,
                        "missing": [e.missing or "expression"]}
        if kind == "count":
            # 没说目录就默认桌面；目录名不明确时问一句
            p = self._extract_count_path(t)
            if not p:
                self._pending_ctx = {"count_kind": "dirs" if any(k in t for k in ("文件夹", "目录")) else "files"}
                return {"question": "你想统计哪个目录里的文件数量？", "reason": "我没从这句话里辨认出具体的目录名。",
                        "options": [
                            {"label": "桌面（~/Desktop）", "value": "~/Desktop", "hint": "桌面上的文件"},
                            {"label": "文稿（~/Documents）", "value": "~/Documents", "hint": "文稿文件夹"},
                            {"label": "下载（~/Downloads）", "value": "~/Downloads", "hint": "下载文件夹"},
                            {"label": "当前项目目录", "value": os.path.join(BASE, "runtime"), "hint": "LocalAgent/runtime"},
                            {"label": "取消", "value": "__cancel__"},
                        ], "missing": ["path"]}
            return None
        if kind == "topic":
            topic = self._extract_topic(t)
            if not topic or len(topic) < 2:
                return {"question": "你想了解什么主题？我没看清这句话问的是什么。",
                        "reason": "主题太短或没识别到具体的词。", "options": [
                            {"label": "汕头美食有哪些", "value": "汕头美食有哪些"},
                            {"label": "红烧肉的做法", "value": "红烧肉的做法"},
                            {"label": "取消", "value": "__cancel__"},
                        ], "missing": ["topic"]}
            return None
        return None

    @staticmethod
    def _extract_count_path(text: str) -> Optional[str]:
        """从「我桌面上有多少个文件」「文稿里有多少个文件」中抽目录；没提目录返回 None（不默认猜）。"""
        t = text or ""
        known = [
            ("桌面", "~/Desktop"), ("desktop", "~/Desktop"),
            ("文稿", "~/Documents"), ("文档目录", "~/Documents"), ("documents", "~/Documents"),
            ("下载", "~/Downloads"), ("downloads", "~/Downloads"),
            ("runtime", os.path.join(BASE, "runtime")), ("运行时", os.path.join(BASE, "runtime")),
            ("训练", os.path.join(BASE, "train")), ("模型", os.path.join(BASE, "model")),
            ("本地", os.path.join(BASE, "runtime")),
        ]
        low = t.lower()
        for word, path in known:
            if word in low:
                return path
        m = re.search(r"(~/[A-Za-z0-9_\-./]+|/[A-Za-z0-9_\-./]+)", t)
        if m:
            return m.group(1).rstrip("/。.,，")
        return None

    def _init_loaded(self):
        """构造末尾：加载回放池、技能与结果缓存（单独成方法，便于 __init__ 里延后调用）。"""
        self.extra_replay: Dict[str, List[str]] = self._load_json(REPLAY_FILE, {}) or {}
        if not isinstance(self.extra_replay, dict):
            self.extra_replay = {}
        os.makedirs(SKILL_DIR, exist_ok=True)
        self._load_result_cache()
        self.load_saved()

    # ---------- 桌面动作算子 ----------
    @staticmethod
    def _op_open_app(path: str) -> Dict[str, Any]:
        """仅允许拉起当前扫描到的已安装 .app（白名单来自实时扫描，不接受任意路径）。"""
        path = os.path.abspath(str(path or ""))
        allowed = {a["path"]: a for a in _scan_apps()}
        app = allowed.get(path)
        if not app:
            raise SkillExecError("拒绝启动：不是当前扫描到的已安装应用（%s）" % path)
        if sys.platform != "darwin":
            raise SkillExecError("当前系统暂不支持通过 open 命令启动应用")
        res = subprocess.run(["/usr/bin/open", path], capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            raise SkillExecError("启动应用失败：%s" % ((res.stderr or res.stdout or "").strip() or res.returncode))
        return {"opened": True, "app_path": path, "app_name": app["name"]}

    # ---------- 持久化 ----------
    @staticmethod
    def _load_json(path: str, default):
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return default
        return default

    def load_saved(self):
        """加载已学技能；蓝图类技能的定义（流水线/模板/验证）始终以最新蓝图为准，避免旧缓存吃旧逻辑。"""
        with self._lock:
            bps = {bp["blueprint_id"]: bp for bp in all_blueprints()}
            refresh_keys = ("description", "param_kind", "default_args", "test_args", "cache_ttl",
                            "keywords", "exclude_any", "pipeline", "verify", "requires_approval",
                            "local_first", "train_templates", "holdout_templates", "slot_pool", "override_tools",
                            "resource", "required_args")
            for fn in sorted(os.listdir(SKILL_DIR)):
                if fn.endswith(".json"):
                    try:
                        with open(os.path.join(SKILL_DIR, fn), "r", encoding="utf-8") as f:
                            spec = json.load(f)
                        if not (spec.get("tool_name") and spec.get("pipeline")):
                            continue
                        bp = bps.get(spec.get("blueprint_id"))
                        if bp:
                            changed = False
                            for k in refresh_keys:
                                if k in bp and spec.get(k) != bp[k]:
                                    spec[k] = bp[k]
                                    changed = True
                            if bp.get("match_any") and spec.get("keywords") != bp["match_any"]:
                                spec["keywords"] = bp["match_any"]
                                changed = True
                            if changed:
                                try:
                                    self._save_skill(spec)
                                except Exception:
                                    pass
                        self.skills[spec["tool_name"]] = spec
                    except Exception:
                        continue

    def _save_skill(self, spec: Dict[str, Any]):
        fp = os.path.join(SKILL_DIR, spec["tool_name"] + ".json")
        tmp = fp + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False, indent=2)
        os.replace(tmp, fp)

    # ---------- 结果缓存持久化（本地优先：重启后 TTL 内仍直接本地命中，不联网） ----------
    def _load_result_cache(self):
        raw = self._load_json(RESULT_CACHE_FILE, {})
        if not isinstance(raw, dict):
            return
        now = time.time()
        for k, v in raw.items():
            try:
                ts = float(v.get("ts"))
                res = v.get("result")
                if isinstance(res, dict) and now - ts < 7 * 86400:
                    self.result_cache[k] = (ts, res)
            except Exception:
                continue

    def _save_result_cache(self):
        with self._lock:
            items = sorted(self.result_cache.items(), key=lambda kv: -kv[1][0])[:300]
            self.result_cache = dict(items)
            data = {k: {"ts": v[0], "result": v[1]} for k, v in items}
            try:
                tmp = RESULT_CACHE_FILE + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
                os.replace(tmp, RESULT_CACHE_FILE)
            except Exception:
                pass

    def list_skills(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {"tool_name": s["tool_name"], "description": s["description"],
                 "blueprint_id": s["blueprint_id"], "created_at": s.get("created_at"),
                 "cache_ttl": s.get("cache_ttl", 600), "train_count": len(s.get("train_texts", []))}
                for s in self.skills.values()
            ]

    # ---------- 参数抽取（纯代码规则 + 地理编码验证，不写死城市表） ----------
    _CITY_STRIP_RE = re.compile(
        r"(帮我|帮忙|请|麻烦|我想知道|想知道|告诉我|给我|查一下|查询|查下|看看|看一下|查|看|了解一下|能否|能不能|能否告知|告知|请问)"
    )
    _CITY_DOMAIN_RE = re.compile(
        r"(未来三天|这几天|最近|今天|明天|后天|现在|当前|实时|外面|室外|天气|气温|温度|预报|气候|下雨|降雨|下雪|"
        r"空气质量|空气|雾霾|污染|指数|aqi|pm2\.5|pm2_5|pm10|质量|冷不冷|热不热|怎么样|如何|情况|详情|好吗|高不高|严重吗)"
    )
    _CITY_TAIL_RE = re.compile(r"(省|市|自治区|特别行政区|地区|一带|这边|那边|的)+$")
    _CITY_FILLER_RE = re.compile(r"(一下|了|在|是|有|和|跟|与|及|大概|大约|目前|请问|谢谢|呢|吗|啊|呀|吧)")
    _CITY_PUNCT_RE = re.compile(r"[？?！!。.，,、；;：:（）()【】\[\]\"'“”‘’~～]+")
    _TOPIC_LEAD_RE = re.compile(
        r"^(?:请|帮我|帮忙|麻烦|麻烦你|给我|我想知道|想知道|告诉我|请问|能不能|可以|你)?\s*"
        r"(?:联网|网上|在线)?(?:刷新一下|刷新|重新查一下|重新查|重查|重新搜索一下|重新搜索|重新联网查一下|重新联网查|"
        r"再查一下|再查|再搜索一下|再搜一下|查一下|查询|查查|查下|查|搜一下|搜索一下|搜一下|搜|搜索|百度一下|"
        r"介绍一下|介绍下|介绍|说说|讲讲|科普一下|科普|了解一下|了解|什么是|什么叫|什么叫做|啥是|关于)\s*"
    )
    _TOPIC_TAIL_RE = re.compile(
        r"(?:是什么东西|是什么意思|什么意思|是什么|的含义|的定义|是谁|是哪位|是哪国人|的资料|的介绍|呢|吗|啊|呀|吧|？|\?|。|\.|！|!)+$"
    )

    def geocode(self, city: str) -> Optional[Dict[str, Any]]:
        city = (city or "").strip()
        if not city:
            return None
        if city in self.geo_cache:
            return self.geo_cache[city]
        if city in self.geo_miss:
            return None
        url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
            {"name": city, "count": 5, "language": "zh", "format": "json"})
        try:
            _check_public_url(url)
            req = urllib.request.Request(url, headers={"User-Agent": "LocalAgent-SkillRunner/1.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                data = json.loads(r.read().decode("utf-8"))
            results = data.get("results") or []
            chosen = None
            cl = city.lower()
            for item in results:
                nl = str(item.get("name") or "").lower()
                # 只接受名称确实对得上的结果，避免「圳的」这类残词被解析成无关地点
                if nl and (cl == nl or cl in nl or nl in cl):
                    chosen = item
                    break
            if chosen is None:
                self.geo_miss.add(city)
                return None
            self.geo_cache[city] = chosen
            try:
                with open(GEO_CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(self.geo_cache, f, ensure_ascii=False)
            except Exception:
                pass
            return chosen
        except Exception:
            return None

    @staticmethod
    def _place_candidates(seg: str) -> List[str]:
        seg = (seg or "").strip()
        if not seg:
            return []
        out: List[str] = []
        if re.fullmatch(r"[\u4e00-\u9fff]+", seg):
            n = len(seg)
            if 2 <= n <= 10:
                out.append(seg)
            for L in range(min(4, n), 1, -1):
                for i in range(0, n - L + 1):
                    w = seg[i:i + L]
                    if w not in out:
                        out.append(w)
        else:
            m = re.search(r"[A-Za-z][A-Za-z .'\-]{1,24}", seg)
            if m:
                out.append(m.group(0).strip())
        return out

    def _geocode_place(self, seg: str):
        for cand in self._place_candidates(seg):
            if len(cand) < 2:
                continue
            g = self.geocode(cand)
            if g is not None:
                nm = str(g.get("name") or "")
                if cand.lower() == nm.lower() or cand in nm or nm in cand:
                    return cand, g
        return None, None

    def _resolve_city(self, text: str, clarify: bool = False):
        """返回 (city, 说明, 无法解析的地名片段列表)。
        clarify=False：省级说法按省会查询并如实标注，不静默换成北京；
        clarify=True ：只说省名（且不是直辖市/港澳）时不猜，返回 (None, "", []) 并把省份写入 self._city_province 供上层列前 N 项让用户选。"""
        self._city_province = None
        cleaned = self._CITY_DOMAIN_RE.sub(" ", self._CITY_STRIP_RE.sub(" ", text or ""))
        cleaned = self._CITY_PUNCT_RE.sub(" ", cleaned)
        cleaned = self._CITY_FILLER_RE.sub(" ", cleaned)
        segs = [s.strip() for s in re.split(r"[\s/]+", cleaned) if s.strip()]
        unresolved: List[str] = []
        for seg in segs:
            seg = self._CITY_TAIL_RE.sub("", seg) or seg
            prov = next((p for p in _PROVINCE_KEYS if p in seg), None)
            if prov:
                rest = seg.replace(prov, "", 1)
                rest = re.sub(r"^(?:省|市|自治区|特别行政区|壮族|回族|维吾尔)+", "", rest)
                rest = re.sub(r"(?:省|市|地区|一带|这边|那边)$", "", rest).strip()
                if len(rest) >= 2:
                    cand, _ = self._geocode_place(rest)
                    if cand:
                        return cand, "", []
                capital = PROVINCE_CAPITAL[prov]
                if prov in _MUNICIPALITIES:
                    return capital, "", []
                if clarify and not rest:
                    # 只说省名：不替用户猜城市，交给上层列前 N 项让用户选
                    self._city_province = prov
                    return None, "", []
                if rest:
                    return capital, "（%s的具体地点未识别，按省会%s查询）" % (prov, capital), []
                return capital, "（你问的是%s，按省会%s查询）" % (prov, capital), []
            cand, _ = self._geocode_place(seg)
            if cand:
                return cand, "", []
            if re.search(r"[\u4e00-\u9fff]{2,}", seg) or re.search(r"[A-Za-z]{2,}", seg):
                unresolved.append(seg)
        return None, "", unresolved

    @staticmethod
    def _extract_url(text: str) -> Optional[str]:
        m = re.search(r"https?://[^\s，。！？、；;\"'“”<>]+", text or "")
        if m:
            return m.group(0).rstrip("。.,，!！?？")
        m = re.search(r"(?:www\.)?[A-Za-z0-9][A-Za-z0-9\-]*(?:\.[A-Za-z0-9\-]+)+(?:/[^\s，。！？、；;\"'“”<>]*)?",
                      text or "")
        if m:
            u = m.group(0).rstrip("。.,，!！?？")
            return u if re.match(r"https?://", u, re.I) else "https://" + u
        return None

    def _extract_topic(self, text: str) -> str:
        """从「X是什么 / 介绍一下X / 帮我查一下X」中抽取查询主题（确定性规则，不依赖外部模型）。"""
        t = (text or "").strip()
        for _ in range(2):
            nt = self._TOPIC_LEAD_RE.sub("", t).strip()
            if nt == t:
                break
            t = nt
        for _ in range(2):
            nt = self._TOPIC_TAIL_RE.sub("", t).strip(" ：:，,、\"'“”「」『』")
            if nt == t:
                break
            t = nt
        # 续问前缀：「那量子计算呢」「还有区块链」「换成咖啡因」→ 只保留主题本身
        nt = re.sub(r"^(?:那(?!不勒斯|曲|些|样|个|边|时|里|儿|么)|还有|另外|换成|换到|改查|改问|再来一个|再来|以及|和|跟)\s*", "", t).strip()
        if len(nt) >= 2:
            t = nt
        # 「推荐一下汕头美食」「介绍下潮汕牛肉丸」→ 去掉推荐/介绍类动词，检索词只留主题本身
        nt2 = re.sub(r"^(?:推荐一下|推荐一些|推荐几个|推荐点|推荐|介绍一下|介绍下|介绍|说说|讲讲|聊聊|谈谈|科普一下|科普|了解一下|了解|讲讲看)\s*", "", t).strip()
        if len(nt2) >= 2 and nt2 != t:
            t = nt2
        return t.strip(" ：:，,、\"'“”「」『』")[:40]

    def _extract_multi_apps(self, text: str) -> List[str]:
        """从「打开 Safari 和 备忘录」「Safari、Calculator 都打开」里抽出多个真实存在的应用名。"""
        t = (text or "").strip()
        t = re.sub(r"^(?:请|帮我|帮忙|麻烦|麻烦你|给我)?\s*(?:把|将)?\s*", "", t)
        t = re.sub(r"^(?:打开|启动|开启|一起打开|全部打开|都打开|同时打开|一并打开|一起启动|全部启动)\s*", "", t)
        t = re.sub(r"(?:都打开|一起打开|全部打开|都启动|一起启动|全部启动|都要|都开|打开|启动|吧|呢|啊|。|！|!|？|\?)+$", "", t).strip()
        if t.startswith("把"):
            t = t[1:]
        t = re.sub(r"(?:都打开|一起打开|全部打开|都启动|一起启动|全部启动|都要|都开)$", "", t).strip()
        cands = [x.strip(" 的") for x in re.split(r"[、,，;；/]|\s*和\s*|\s*跟\s*|\s*与\s*|\s*及\s*|\s+|\s*还有\s*|\s*以及\s*", t) if x.strip(" 的")]
        cands = [c for c in cands if c]
        if len(cands) < 2 and t:
            # 兜底：一句里连写多个应用名（如「打开Safari备忘录」）：句中直接找已安装应用名/别名（长名优先，互不重叠）
            low = t.lower()
            taken = [False] * len(low)
            hits: List[str] = []
            for app in sorted(_scan_apps(), key=lambda a: -max(len(x) for x in a["aliases"])):
                for al in sorted(app["aliases"], key=len, reverse=True):
                    a = al.lower()
                    if len(a) < 2:
                        continue
                    idx = low.find(a)
                    while idx >= 0:
                        if not any(taken[idx: idx + len(a)]):
                            for j in range(idx, idx + len(a)):
                                taken[j] = True
                            if app["name"] not in hits:
                                hits.append(app["name"])
                            break
                        idx = low.find(a, idx + 1)
            if len(hits) >= 2:
                cands = hits
        out: List[str] = []
        for c in cands:
            c = c.strip()
            if not c:
                continue
            app = find_app(c)
            if app and app["name"] not in out:
                out.append(app["name"])
        return out

    @staticmethod
    def _extract_file_query(text: str) -> str:
        """从「帮我找一下叫简历的文件」「README.md 文件在哪」中抽取要查找的文件名/关键词。"""
        t = (text or "").strip()
        t = re.sub(r"^(?:请|帮我|帮忙|麻烦|麻烦你|给我|能不能|可以|你|请问)\s*", "", t)
        t = re.sub(r"^(?:在)?(?:电脑上|电脑里|本机|我的电脑上|本地|桌面|文稿|下载里)?\s*", "", t)
        t = re.sub(r"^(?:找一找|找找看|找找|找一下|查找一下|查找|寻找一下|寻找|搜索一下|搜索|搜一下|搜|找|查一下|查)\s*", "", t)
        t = re.sub(r"^(?:find|locate)\s+", "", t, flags=re.I)
        t = re.sub(r"^(?:一下|一个|叫|名为|名字叫|名叫|我的|那个|这个|关于|有没有)\s*", "", t)
        t = re.sub(r"^(?:叫|名为|名字叫|名叫)\s*", "", t)
        t = re.sub(r"(?:这个|那个|的)?(?:文件|文档|文件夹|目录)?\s*"
                   r"(?:在哪个目录|在哪个文件夹|在哪里|在哪儿|在哪呢|在哪|放哪了|放在哪了|放哪|的位置|位置)?\s*[。！!？?，,\s]*$", "", t)
        t = t.strip(" \"'“”‘’「」『』。！!？?，,：:")
        t = re.sub(r"^(?:叫|名为|名字叫|名叫|的)\s*", "", t)
        t = re.sub(r"(?:这个|那个)?(?:文件|文档)$", "", t).strip()
        return t[:40]

    def extract_args(self, tool_name: str, text: str) -> Dict[str, Any]:
        spec = self.skills.get(tool_name)
        kind = (spec or {}).get("param_kind", "city")
        _da = (spec or {}).get("default_args")
        defaults = dict(_da) if isinstance(_da, dict) else {"city": "北京"}

        if kind == "city":
            city, note, unresolved = self._resolve_city(text)
            if city:
                defaults["city"] = city
                defaults["_city_note"] = note
                return defaults
            if unresolved:
                raise SkillExecError(
                    "没识别到有效的城市名：%s。请直接告诉我城市，例如「深圳天气怎么样」或「广东天气怎么样」。" % "、".join(unresolved[:3]))
            defaults["_city_note"] = "（未指定城市，默认按%s查询）" % defaults.get("city", "北京")
            return defaults

        if kind in ("app", "app_multi"):
            names = self._extract_multi_apps(text)
            if len(names) >= 2:
                defaults["names"] = names
                defaults.pop("app", None)
                return defaults
            if kind == "app_multi":
                raise SkillExecError("没识别到要一起打开的应用名，请说「打开 Safari 和 备忘录」。")
            q = _clean_app_query(text)
            app = find_app(q)
            if not app:
                raise SkillExecError(
                    "本机没有找到应用「%s」。已实时扫描 /Applications、~/Applications、/System/Applications 等目录；如果还没安装，请先安装后再试。" % (q or text))
            defaults["app"] = q
            return defaults

        if kind == "url":
            url = self._extract_url(text)
            if not url:
                raise SkillExecError("没识别到网址，请说「打开 https://example.com」或「打开 baidu.com」。")
            defaults["url"] = url
            return defaults

        if kind == "expr":
            # 计算类：解析失败（信息不全/有歧义）抛 MathClarify，由上层转成澄清问题
            _parse_math_text(text, self._calc_memory)  # 只校验能否解析；真正求值在 math_eval 算子（会写回记忆）
            defaults["expr"] = (text or "").strip()
            return defaults

        if kind == "count":
            p = self._extract_count_path(text)
            if not p:
                raise SkillExecError("没识别到要统计的目录，请说「我桌面有多少个文件」或给出目录路径。")
            defaults["path"] = p
            t = text or ""
            if any(k in t for k in ("文件夹", "目录数", "多少个目录")):
                defaults["kind"] = "dirs"
            elif any(k in t for k in ("多少项", "多少个东西", "有多少东西", "多少项目", "一共多少项", "总共有多少")):
                defaults["kind"] = "all"
            else:
                defaults["kind"] = "files"
            return defaults

        if kind == "app_choices":
            defaults["query"] = _clean_app_query(text) or (text or "").strip()
            defaults["round"] = 0
            return defaults

        if kind == "app_multi":
            names = self._extract_multi_apps(text)
            if not names:
                raise SkillExecError("没识别到要一起打开的应用名，请说「打开 Safari 和 备忘录」。")
            defaults["names"] = names
            return defaults

        if kind == "topic":
            topic = self._extract_topic(text)
            if not topic or len(topic) < 2:
                raise SkillExecError("没识别到要查询的主题，请说「XX是什么」或「介绍一下XX」。")
            defaults["topic"] = topic
            return defaults

        if kind == "file":
            q = self._extract_file_query(text)
            if not q:
                raise SkillExecError("没识别到要查找的文件名或关键词，请说「帮我找一下简历文件」或「查找 README.md」。")
            defaults["query"] = q
            return defaults

        if kind == "taught_text":
            return self._extract_taught_text(spec or {}, text)

        if kind == "taught_http":
            return self._extract_taught_http(spec or {}, text)

        if kind == "currency":
            # 按币种在句中出现的先后顺序排列（而不是关键词长度），保证「100美元换多少人民币」= USD->CNY
            found_pos: Dict[str, int] = {}
            low_text = text.lower()
            for word, code in CURRENCY_ALIAS.items():
                pos = low_text.find(word.lower())
                if pos >= 0:
                    if code not in found_pos or pos < found_pos[code]:
                        # 避免「元」单独把「人民币」的位置重复登记（不影响同 code 最小位置）
                        if word == "元" and "人民币" in text:
                            continue
                        found_pos[code] = pos
            for m in re.finditer(r"\b(USD|CNY|EUR|GBP|JPY|HKD|AUD|CAD)\b", text.upper()):
                c = m.group(1)
                if c not in found_pos or m.start() < found_pos[c]:
                    found_pos[c] = m.start()
            codes = [c for c, _ in sorted(found_pos.items(), key=lambda kv: kv[1])]
            nums = re.findall(r"\d+(?:\.\d+)?", text)
            if nums:
                val = float(nums[0])
                defaults["amount"] = int(val) if val.is_integer() else val
            if len(codes) >= 2:
                defaults["base"], defaults["target"] = codes[0], codes[1]
            elif len(codes) == 1:
                only = codes[0]
                defaults["base"], defaults["target"] = ("USD", "CNY") if only == "CNY" else (only, "CNY")
            if "人民币兑美元" in text or "人民币对美元" in text:
                defaults["base"], defaults["target"] = "CNY", "USD"
            return defaults
        return defaults

    # ---------- 缓存/蓝图匹配 ----------
    @staticmethod
    def _kw_hit(kw: Any, text: str, low: str) -> bool:
        k = str(kw).lower()
        if not k:
            return False
        if re.fullmatch(r"[a-z0-9 ._\-]+", k):
            return re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", low) is not None
        return k in low

    def match_cached(self, text: str, exclude_tools: Optional[set] = None) -> Optional[str]:
        low = (text or "").lower()
        exclude_tools = exclude_tools or set()
        # 正在回答「需要你确认」的选项（如「广州」「计算器」）：不当作新话题去命中别的已学技能
        if self._pending_matches_turn(self.current_sid, text):
            return None
        best = None
        best_score = 0
        for tool_name, spec in self.skills.items():
            if tool_name in exclude_tools:
                continue
            if any(self._kw_hit(k, text, low) for k in (spec.get("exclude_any") or [])):
                continue
            if spec.get("param_kind") == "app_choices":
                # 候选确认类技能只用于「不能确定应用」的情况；已能精确命中的应用交给普通打开技能
                if find_app(_clean_app_query(text)):
                    continue
            if any(k in text for k in ("天气不错", "天气真好", "天气很好")) and not any(w in text for w in ("查", "多少", "如何", "怎么样")):
                continue
            hits = [len(str(k)) for k in (spec.get("keywords") or []) if self._kw_hit(k, text, low)]
            if hits and max(hits) > best_score:
                best, best_score = tool_name, max(hits)
        return best

    def match_blueprint(self, text: str) -> Optional[Dict[str, Any]]:
        cached_hit = self.match_cached(text)
        if cached_hit:
            # 已学技能命中：唯一例外是多应用口令（「打开 Safari 和 备忘录」「一起打开…」）还没学过时，补充学习多开技能
            if self.skills.get("skill_open_app_multi"):
                return None
            multi_bp = _open_app_multi_blueprint()
            if multi_bp and (self.skills.get(cached_hit) or {}).get("param_kind") in ("app", "app_choices") \
                    and self._looks_multi_app(text):
                return multi_bp
            return None
        low = (text or "").lower()
        file_exts = (".txt", ".md", ".json", ".py", ".js", ".csv", ".log", ".yaml", ".yml", ".toml", ".ini", ".sh")
        # 「打开 xxx.com / https://...」这类网址请求优先走网址蓝图（文件扩展名除外）
        u = self._extract_url(text)
        if u and not any(ext in low for ext in file_exts) and any(v in low for v in ("打开", "访问", "浏览", "open", "进入")):
            for bp in all_blueprints():
                if bp.get("blueprint_id") == "bp_open_url":
                    return bp
        for bp in all_blueprints():
            if any(self._kw_hit(k, text, low) for k in (bp.get("exclude_any") or [])):
                continue
            if not any(self._kw_hit(k, text, low) for k in (bp.get("match_any") or [])):
                continue
            if bp.get("resource") == "app" and find_app(text) is None:
                continue
            if bp.get("resource") == "app_clarify" and find_app(_clean_app_query(text)):
                continue
            if bp.get("resource") == "url" and self._extract_url(text) is None:
                continue
            if bp.get("resource") == "app_clarify":
                # 候选确认蓝图：必须是「打开/启动 某应用」句式；「打开文件/网址」不算
                if not self.looks_like_app_launch(text):
                    continue
            # 已经在「需要你确认」的选项里（如回复「广州」「计算器」）：不当作新话题重新匹配技能蓝图
            if self._pending_matches_turn(self.current_sid, text):
                continue
            return bp
        return None

    def _is_answer_to_pending(self, text: str) -> bool:
        """这句话是否只是在回答当前挂着的待澄清问题（序号/选项名/取消/补充数字），而不是一个带新意图的完整句子。"""
        pv = self.pending.get("pending") if isinstance(self.pending, dict) else None
        if not isinstance(pv, dict) or pv.get("_dead"):
            return False
        t = (text or "").strip()
        if not t or len(t) > 40:
            return False
        try:
            if self.resolve_choice(pv, t) is not None:
                return True
        except Exception:
            pass
        if re.fullmatch(r"[0-9０-９零一二两三四五六七八九十百千万几第\s.、,，个项号个]+", t):
            return True
        # 与待澄清问题无关的完整新句子（如「今天天气怎么样」）不算回答
        if any(k in t for k in ("怎么样", "是什么", "为什么", "帮我", "请你", "写个", "讲个", "查一下", "算一下")):
            return False
        # 纯参数名/数字（城市、应用名、目录名等）：不含动词式的新意图
        if re.fullmatch(r"[\w\u4e00-\u9fff@._+\-/\\:：~ ]+", t) and not any(k in t for k in ("帮我", "请", "打开", "启动", "天气", "计算")):
            return True
        return False

    def _looks_multi_app(self, text: str) -> bool:
        """「打开 Safari 和 备忘录」「把 A、B 都打开」「A 和 B 一起打开」这类一次选多个应用的说法。"""
        t = (text or "").strip()
        if not t or not any(k in t.lower() for k in ("打开", "启动", "开启", "open", "launch", "运行")):
            return False
        if not (any(k in t for k in ("都打开", "一起打开", "全部打开", "同时打开", "一同打开", "一并打开", "一起启动",
                                     "都启动", "全部启动", "都要", "都开")) or re.search(r"[、,，;；]|和|跟|与|及", t)):
            return False
        return len(self._extract_multi_apps(t)) >= 2

    # ---------- 自生成训练数据 ----------
    @staticmethod
    def gen_train_texts(templates: List[str], param_kind: str, rng: random.Random,
                        n_target: int = 240, pool: Optional[List[str]] = None) -> List[str]:
        texts = set()
        tries = 0
        url_pool = ["example.com", "www.baidu.com", "https://example.com", "www.zhihu.com", "https://github.com",
                    "https://docs.python.org", "www.apple.com", "https://www.bing.com"]
        while len(texts) < n_target and tries < n_target * 40:
            tries += 1
            tpl = rng.choice(templates)
            if param_kind == "city":
                s = tpl.replace("{c}", rng.choice(CITIES_POOL))
                if rng.random() < 0.10:
                    # 少量不带城市的泛化句式
                    s = re.sub(r"[一-龥]{2,4}", lambda m: "" if m.group(0) in CITIES_POOL else m.group(0), s, count=1)
                    s = s.strip()
            elif param_kind == "currency":
                b = rng.choice(["美元", "欧元", "英镑", "日元", "港币", "美金", "人民币", "澳元"])
                t = rng.choice(["人民币", "美元", "欧元"])
                s = tpl.replace("{b}", b).replace("{t}", t)
            elif param_kind in ("app", "app_choices"):
                s = tpl.replace("{app}", rng.choice(pool or CITIES_POOL))
            elif param_kind == "app_multi":
                pl = pool or CITIES_POOL
                nm = rng.choice(pl)
                s = tpl.replace("{app}", nm)
                if "{app}" in s:
                    other = rng.choice(pl)
                    if other == nm:
                        other = pl[(pl.index(nm) + 1) % len(pl)]
                    s = s.replace("{app}", other, 1)
                if rng.random() < 0.5:
                    s = rng.choice(["帮我把", "请把", "把", "给我", "帮我"]) + s
                if rng.random() < 0.6:
                    s = s.rstrip("。！!？?") + rng.choice(["都打开", "一起打开", "全部打开", "都启动", "都要", "一起启动", ""])
            elif param_kind == "url":
                s = tpl.replace("{url}", rng.choice(url_pool))
            elif param_kind == "topic":
                s = tpl.replace("{t}", rng.choice(pool or CITIES_POOL))
            elif param_kind == "file":
                s = tpl.replace("{q}", rng.choice(pool or CITIES_POOL))
            elif param_kind == "expr":
                s = tpl.replace("{e}", rng.choice(pool or ["1+2+3+...+100", "12*3+5", "2的10次方"]))
            else:
                s = tpl
            s = rng.choice(["", "", "", "请", "帮我", "麻烦你", "给我"]) + s + rng.choice(["", "", "", "？", "吗", "呢", "，谢谢"])
            s = s.strip(" ，,。？?")
            if 2 <= len(s) <= 40:
                texts.add(s)
        return sorted(texts)

    @staticmethod
    def gen_holdout_texts(templates: List[str], param_kind: str, pool: Optional[List[str]] = None) -> List[str]:
        """每个留出句式配多个槽位值：留出样本足够多，门禁准确率才不会因 3 条样本抖动而误回滚。"""
        out = []
        for i, tpl in enumerate(templates):
            if param_kind == "city":
                for k in range(3):
                    out.append(tpl.replace("{c}", CITIES_POOL[(i * 7 + 3 + k * 5) % len(CITIES_POOL)]))
            elif param_kind in ("app", "app_choices"):
                pl = pool or CITIES_POOL
                for k in range(3):
                    out.append(tpl.replace("{app}", pl[(i * 7 + 3 + k * 5) % len(pl)]))
            elif param_kind == "app_multi":
                pl = pool or CITIES_POOL
                for k in range(3):
                    nm = pl[(i * 7 + 3 + k * 5) % len(pl)]
                    s = tpl.replace("{app}", nm)
                    if "{app}" in s:
                        s = s.replace("{app}", pl[(i * 7 + 3 + k * 5 + 5) % len(pl)], 1)
                    out.append(s + rng.choice(["", "都打开", "一起打开", "全部启动"]))
            elif param_kind == "expr":
                pl = pool or ["1+2+3+...+100", "12*3+5", "2的10次方", "25乘以4"]
                for k in range(3):
                    out.append(tpl.replace("{e}", pl[(i * 7 + 3 + k * 5) % len(pl)]))
            elif param_kind == "url":
                for u in ["example.org", "www.zhihu.com", "https://docs.python.org"]:
                    out.append(tpl.replace("{url}", u))
            elif param_kind == "topic":
                pl = pool or CITIES_POOL
                for k in range(3):
                    out.append(tpl.replace("{t}", pl[(i * 7 + 3 + k * 5) % len(pl)]))
            elif param_kind == "file":
                pl = pool or CITIES_POOL
                for k in range(3):
                    out.append(tpl.replace("{q}", pl[(i * 7 + 3 + k * 5) % len(pl)]))
            else:
                for k in range(2):
                    out.append(tpl.replace("{b}", ["澳元", "英镑", "日元"][(i + k) % 3]).replace("{t}", "人民币"))
        return out

    # ---------- 反写死验证 ----------
    def _verify_skill(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        vkind = (spec.get("verify") or {}).get("kind", "geo_distinct")
        test_args = spec.get("test_args") or []
        desc = (spec.get("verify") or {}).get("desc", "多参数验证通过")

        # 桌面动作类：验证只做解析/结构校验，绝不真的启动应用或打开网页（真正执行留到审批通过后）
        if vkind == "app_distinct":
            resolved = []
            for ta in test_args:
                app = find_app(str(ta.get("app") or ""))
                if not app or not os.path.isdir(app["path"]) or not app["path"].endswith(".app"):
                    raise SkillExecError("验证失败：应用「%s」未能解析到真实 .app 路径" % ta.get("app"))
                resolved.append(app)
            if len(resolved) < 2 or resolved[0]["path"] == resolved[1]["path"]:
                raise SkillExecError("反写死验证失败：两个不同应用名解析到了同一路径")
            if find_app("不存在的应用xyz_123") is not None:
                raise SkillExecError("验证失败：不存在的应用名不应解析成功")
            return {"desc": desc,
                    "cases": [{"args": ta, "preview": "→ %s" % r["path"]} for ta, r in zip(test_args, resolved)],
                    "anti_hardcode_passed": True}

        if vkind == "app_list_distinct":
            res_l = []
            for ta in test_args:
                names = list(ta.get("names") or [])
                r = self.runner.run(spec["pipeline"], {"names": names}, cache_ttl=0)
                d = r.get("data") or {}
                paths = [x["path"] for x in (d.get("resolved") or [])]
                if len(paths) != len(names) or any((not p.endswith(".app") or not os.path.isdir(p)) for p in paths):
                    raise SkillExecError("验证失败：多应用名没有逐个解析到真实 .app 路径")
                if len(set(paths)) != len(paths):
                    raise SkillExecError("验证失败：多个应用名解析到了重复路径")
                res_l.append(paths)
            if len(res_l) < 2 or set(res_l[0]) == set(res_l[1]):
                raise SkillExecError("反写死验证失败：两组不同应用名解析到了同一批路径")
            return {"desc": desc, "cases": [{"args": ta, "preview": "、".join(x.get("names") or [])} for ta in test_args],
                    "anti_hardcode_passed": True}

        if vkind == "url_distinct":
            urls = [str(ta.get("url") or "") for ta in test_args]
            if len(urls) < 2 or urls[0] == urls[1]:
                raise SkillExecError("反写死验证失败：测试网址必须为两个不同地址")
            for u in urls:
                p = urllib.parse.urlparse(u)
                if p.scheme not in ("http", "https") or not p.netloc:
                    raise SkillExecError("验证失败：不是合法的 http/https 网址：%s" % u)
            return {"desc": desc, "cases": [{"args": ta, "preview": u} for ta, u in zip(test_args, urls)],
                    "anti_hardcode_passed": True}

        if vkind == "teach_transform":
            cases = []
            base_args = dict(spec.get("default_args") or {})
            for inp, exp in spec.get("examples") or []:
                args = dict(base_args)
                args["x"] = inp
                r = self.runner.run(spec["pipeline"], args, cache_ttl=0)
                got = (r.get("text") or "").strip()
                if got != exp:
                    raise SkillExecError("示教验证失败：输入「%s」期望「%s」，实际「%s」" % (inp, exp, got))
                cases.append({"args": {"x": inp}, "preview": got})
            if spec.get("teach_mode") == "wrap":
                probe = "验证样例"
                exp_probe = (spec.get("wrap_prefix") or "") + probe + (spec.get("wrap_suffix") or "")
                args = dict(base_args)
                args["x"] = probe
                r = self.runner.run(spec["pipeline"], args, cache_ttl=0)
                got_probe = (r.get("text") or "").strip()
                if got_probe != exp_probe:
                    raise SkillExecError("泛化验证失败：未见输入「%s」应得到「%s」，实际「%s」" % (probe, exp_probe, got_probe))
                cases.append({"args": {"x": probe}, "preview": got_probe})
            return {"desc": desc, "cases": cases, "anti_hardcode_passed": True}

        if vkind == "http_teach":
            sample_args = {slot: "sample" for slot in (spec.get("slots") or [])}
            rendered = _render(str(spec.get("url_tpl") or ""), {"args": sample_args})
            _check_public_url(rendered)
            for pat in spec.get("query_patterns") or []:
                try:
                    re.compile(pat["regex"])
                except re.error as e:
                    raise SkillExecError("问法模板无法编译：%s" % e)
            return {"desc": desc, "cases": [{"args": sample_args, "preview": rendered}],
                    "anti_hardcode_passed": True}

        if vkind == "file_distinct":
            paths = []
            cases = []
            for ta in test_args:
                r = self.runner.run(spec["pipeline"], dict(ta), cache_ttl=0)
                best = (r.get("data") or {}).get("best") or ""
                if not best or not os.path.isfile(best):
                    raise SkillExecError("验证失败：文件名「%s」未解析到真实存在的文件" % ta.get("query"))
                paths.append(os.path.abspath(best))
                cases.append({"args": ta, "preview": best})
            if len(paths) < 2 or paths[0] == paths[1]:
                raise SkillExecError("反写死验证失败：两个不同文件名解析到了同一文件")
            try:
                self.runner.run(spec["pipeline"], {"query": "不存在的文件xyz_98765"}, cache_ttl=0)
                raise SkillExecError("验证失败：不存在的文件名不应命中任何文件")
            except SkillExecError as e:
                if "不存在的文件名" in str(e):
                    raise
            return {"desc": desc, "cases": cases, "anti_hardcode_passed": True}

        # ---------- 新技能族的反写死校验（纯本地/本地+联网，不硬编码答案） ----------
        if vkind == "math_distinct":
            vals, cases = [], []
            for ta in test_args:
                r = self.runner.run(spec["pipeline"], dict(ta), cache_ttl=0)
                v = float((r.get("data") or {}).get("value"))
                vals.append(v)
                cases.append({"args": ta, "preview": (r.get("text") or "").splitlines()[0]})
            if len(set(round(v, 6) for v in vals)) < 3:
                raise SkillExecError("反写死验证失败：不同算式得到相同结果（%s）" % vals)
            exp = {"1+2+3+...+100": 5050.0, "12*3+5": 41.0, "2的10次方": 1024.0}
            for ta, v in zip(test_args, vals):
                e = exp.get(str(ta.get("expr") or "").replace(" ", ""))
                if e is not None and abs(v - e) > 1e-6:
                    raise SkillExecError("验证失败：算式「%s」结果应为 %s，实际 %s" % (ta.get("expr"), _fmtnum(e), _fmtnum(v)))
            # 矩阵：不是写死的三个结果，换个没见过的算式也要算对
            r2 = self.runner.run(spec["pipeline"], {"expr": "7*6+1"}, cache_ttl=0)
            if abs(float((r2.get("data") or {}).get("value")) - 43.0) > 1e-6:
                raise SkillExecError("反写死验证失败：未见算式 7*6+1 的结果不是 43")
            return {"desc": desc, "cases": cases, "anti_hardcode_passed": True}

        if vkind == "count_distinct":
            counts, cases = [], []
            for ta in test_args:
                r = self.runner.run(spec["pipeline"], dict(ta), cache_ttl=0)
                path = os.path.expanduser(str(ta.get("path")))
                actual = len([n for n in os.listdir(path) if not n.startswith(".")
                              and not os.path.isdir(os.path.join(path, n))])
                got = int((r.get("data") or {}).get("count"))
                if got != actual or str(actual) not in (r.get("text") or ""):
                    raise SkillExecError("验证失败：目录 %s 的实际文件数 %d 与统计结果 %d 不一致" % (path, actual, got))
                counts.append(got)
                cases.append({"args": ta, "preview": "文件 %d 个" % got})
            if len(set(counts)) < 2:
                raise SkillExecError("反写死验证失败：两个不同目录得到相同数量，无法证明是按目录实时统计")
            return {"desc": desc, "cases": cases, "anti_hardcode_passed": True}

        if vkind == "kb_distinct":
            outs_kb = []
            for ta in test_args:
                r = self.runner.run(spec["pipeline"], dict(ta), cache_ttl=0)
                txt = (r.get("text") or "").strip()
                d = r.get("data") or {}
                if len(txt) < 40 or "来源：" not in txt or "已归纳为摘要与要点" not in txt:
                    raise SkillExecError("验证失败：没有归纳出带来源的摘要（%s）" % ta.get("topic"))
                if "链接：" in txt or not d.get("summary") or not d.get("source_title"):
                    raise SkillExecError("验证失败：输出不是归纳后的摘要或缺少标题（%s）" % ta.get("topic"))
                if "http" in txt.split("来源：")[0]:
                    raise SkillExecError("验证失败：摘要正文里混入了原始链接（%s）" % ta.get("topic"))
                outs_kb.append(r)
            if outs_kb[0]["text"] == outs_kb[1]["text"]:
                raise SkillExecError("反写死验证失败：两个不同问题返回了相同摘要")
            return {"desc": desc, "cases": [{"args": ta, "preview": (o["text"].splitlines() or [""])[0]}
                                            for ta, o in zip(test_args, outs_kb)],
                    "anti_hardcode_passed": True}

        if vkind == "app_choices_distinct":
            names, cases = [], []
            for ta in test_args:
                q = str(ta.get("query") or "")
                r = self.runner.run(spec["pipeline"], {"query": q, "round": 0}, cache_ttl=0)
                nm = (r.get("data") or {}).get("name") or ""
                path = (r.get("data") or {}).get("path") or ""
                if not nm or not path.endswith(".app") or not os.path.isdir(path):
                    raise SkillExecError("验证失败：应用名「%s」没有解析到真实候选 .app" % q)
                names.append(path)
                cases.append({"args": ta, "preview": "%s → %s" % (q, nm)})
            if len(set(names)) < 2:
                raise SkillExecError("反写死验证失败：两个不同查询解析到同一应用")
            return {"desc": desc, "cases": cases, "anti_hardcode_passed": True}

        # 预置数据技能：真实调用两组参数做反写死校验
        outs = []
        for ta in test_args:
            r = self.runner.run(spec["pipeline"], dict(ta), cache_ttl=0)
            txt = (r.get("text") or "").strip()
            if len(txt) < 10:
                raise SkillExecError("验证失败：输出内容过短，疑似未取到真实数据")
            outs.append(r)
        if vkind == "geo_distinct":
            c1 = (test_args[0].get("city") or "")[:2]
            d1, d2 = outs[0]["data"], outs[1]["data"]
            if not d1.get("lat") or not d2.get("lat") or abs(float(d1["lat"]) - float(d2["lat"])) < 0.2:
                raise SkillExecError("反写死验证失败：不同城市返回坐标相同或缺失，拒绝入库")
            if c1 not in str(d1.get("resolved_name", "")) and c1 not in outs[0]["text"]:
                raise SkillExecError("反写死验证失败：返回结果与请求城市不对应")
            if outs[0]["text"] == outs[1]["text"]:
                raise SkillExecError("反写死验证失败：两组参数输出完全相同")
        elif vkind == "currency_distinct":
            r1, r2 = outs[0]["data"].get("rate"), outs[1]["data"].get("rate")
            if not r1 or not r2 or abs(float(r1) - float(r2)) < 1e-6:
                raise SkillExecError("反写死验证失败：不同币种返回相同汇率")
            ta3 = dict(test_args[0])
            ta3["amount"] = float(test_args[0].get("amount", 1)) * 10
            r3 = self.runner.run(spec["pipeline"], ta3, cache_ttl=0)
            ratio = float(r3["data"]["converted"]) / float(outs[0]["data"]["converted"])
            if abs(ratio - 10.0) > 0.01:
                raise SkillExecError("反写死验证失败：金额参数不成比例（%.3f）" % ratio)
        elif vkind == "web_distinct":
            t1, t2 = str(test_args[0].get("topic") or ""), str(test_args[1].get("topic") or "")
            if outs[0]["text"] == outs[1]["text"] or len(outs[0]["text"]) < 30 or len(outs[1]["text"]) < 30:
                raise SkillExecError("反写死验证失败：不同主题返回结果相同或过短")
            if t1 not in outs[0]["text"] or t2 not in outs[1]["text"]:
                raise SkillExecError("反写死验证失败：返回结果未包含请求主题")
            for ta, o in zip(test_args[:2], outs[:2]):
                res = (o.get("data") or {}).get("results") or []
                src_title = (o.get("data") or {}).get("source_title") or ""
                if not res or not src_title or src_title not in o["text"]:
                    raise SkillExecError("验证失败：联网检索没有取到真实结果条目（%s）" % ta.get("topic"))
                if not (o.get("data") or {}).get("summary") or "来源：" not in o["text"]:
                    raise SkillExecError("验证失败：没有归纳出摘要或缺少来源（%s）" % ta.get("topic"))
                if o["text"].count("链接：") > 0:
                    raise SkillExecError("验证失败：输出仍是原始结果列表，未归纳为摘要（%s）" % ta.get("topic"))
        return {
            "desc": desc,
            "cases": [{"args": ta, "preview": (o["text"].splitlines() or [""])[0]} for ta, o in zip(test_args, outs)],
            "anti_hardcode_passed": True,
        }

    # ---------- 在线增量训练 ----------
    def evolve_model(self, tool_label: str, train_texts: List[str],
                     holdout_texts: List[str], persist_replay: bool = False,
                     learner: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        lr_cfg = learner or {}
        epochs = int(lr_cfg.get("epochs", 45))
        lr = float(lr_cfg.get("lr", 0.002))
        weight_decay = float(lr_cfg.get("weight_decay", 2e-3))
        gate_train = float(lr_cfg.get("gate_train", 0.96))
        gate_holdout = float(lr_cfg.get("gate_holdout", 0.6))
        gate_base = float(lr_cfg.get("gate_base", 0.95))
        with self._lock:
            if persist_replay and train_texts:
                merged = sorted(set(self.extra_replay.get(tool_label, [])) | set(train_texts))
                self.extra_replay[tool_label] = merged
                with open(REPLAY_FILE, "w", encoding="utf-8") as f:
                    json.dump(self.extra_replay, f, ensure_ascii=False, indent=2)
            t0 = time.time()
            inf = self.inference
            old_net = inf.net
            old_labels = inf.idx2label

            base_samples = build_corpus()
            X_base = inf.tok.encode_batch([s["text"] for s in base_samples])
            old_idx_tool = old_labels["tool"]
            y_base_tool = np.array(
                [old_idx_tool.index(s["tool"]) if s["tool"] in old_idx_tool else 0 for s in base_samples],
                dtype=np.int64)
            base_tool_acc_before = float(np.mean(np.argmax(old_net.forward(X_base)["tool"], axis=1) == y_base_tool))

            net = old_net.clone()
            labels = {k: list(v) for k, v in old_labels.items()}
            net.idx2label = labels
            labels["tool"] = net.expand_tools([tool_label])

            replay_learned: List[Dict[str, str]] = []
            for s in self.skills.values():
                for txt in s.get("train_texts", []):
                    replay_learned.append({"text": txt, "intent": "tool", "tool": s["tool_name"], "template": "none"})
            for lbl, txts in self.extra_replay.items():
                if lbl in labels["tool"]:
                    for txt in txts:
                        replay_learned.append({"text": txt, "intent": "tool", "tool": lbl, "template": "none"})

            new_samples = [{"text": t, "intent": "tool", "tool": tool_label, "template": "none"} for t in train_texts]
            all_train = base_samples + replay_learned + new_samples

            l2i = {k: {v: i for i, v in enumerate(vs)} for k, vs in labels.items()}
            X_all = inf.tok.encode_batch([s["text"] for s in all_train])
            y_all = {k: np.array([l2i[k].get(s[k], 0) for s in all_train], dtype=np.int64) for k in labels}

            net.fit(X_all, y_all, epochs=epochs, batch_size=32, lr=lr, weight_decay=weight_decay, verbose=False)

            new_idx = labels["tool"].index(tool_label)
            pr_new = np.argmax(net.forward(inf.tok.encode_batch(train_texts))["tool"], axis=1)
            new_train_acc = float(np.mean(pr_new == new_idx))
            if holdout_texts:
                pr_h = np.argmax(net.forward(inf.tok.encode_batch(holdout_texts))["tool"], axis=1)
                holdout_acc = float(np.mean(pr_h == new_idx))
            else:
                holdout_acc = new_train_acc
            base_tool_acc_after = float(np.mean(np.argmax(net.forward(X_base)["tool"], axis=1) == y_base_tool))

            # 门禁：新技能学得会 + 留出句式有泛化 + 旧工具不退化超过阈值
            gate_ok = (new_train_acc >= gate_train and holdout_acc >= gate_holdout
                       and base_tool_acc_after >= gate_base)
            status = "committed" if gate_ok else "rolled_back_gate_failed"
            if gate_ok:
                wpath = os.path.join(BASE, "model", "weights.npz")
                os.makedirs(BACKUP_DIR, exist_ok=True)
                bpath = os.path.join(BACKUP_DIR, "weights_%s.npz" % time.strftime("%Y%m%d_%H%M%S_%f"))
                shutil.copy2(wpath, bpath)
                tmp = wpath + ".tmp.npz"
                net.save(tmp, labels)
                os.replace(tmp, wpath)
                inf.net, inf.idx2label = net, labels
                inf.net.idx2label = labels

            entry = {
                "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "tool": tool_label, "status": status, "epoch": epochs, "lr": lr,
                "weight_decay": weight_decay, "rsi_generation": lr_cfg.get("rsi_generation"),
                "train_samples_total": len(all_train), "replay_base": len(base_samples),
                "replay_learned": len(replay_learned), "new_samples": len(new_samples),
                "holdout_samples": len(holdout_texts),
                "new_train_acc": round(new_train_acc, 4),
                "new_holdout_acc": round(holdout_acc, 4),
                "base_tool_acc_before": round(base_tool_acc_before, 4),
                "base_tool_acc_after": round(base_tool_acc_after, 4),
                "tool_labels_count": len(labels["tool"]),
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }
            log = self._load_json(EVO_LOG, [])
            if not isinstance(log, list):
                log = []
            log.append(entry)
            with open(EVO_LOG, "w", encoding="utf-8") as f:
                json.dump(log[-60:], f, ensure_ascii=False, indent=2)
            return entry

    def register_skill_samples_now(self, tool_label: str, templates: List[str]) -> Dict[str, Any]:
        """给非流水线内置工具（如 system_health）做同样的自生成数据+在线增量训练。"""
        more = set(templates)
        for t in templates:
            for pre, suf in (("帮我", ""), ("请", "，谢谢"), ("给我", "呢"), ("", "吗"), ("我想知道", "")):
                more.add((pre + t + suf).strip("，"))
        texts = sorted(s for s in more if len(s) >= 2)
        # 持久化到回放池；若标签已存在且模型对该类回放准确率已达标，则不重复训练
        if tool_label in self.inference.idx2label["tool"]:
            cur = sorted(set(self.extra_replay.get(tool_label, [])) | set(texts))
            if len(cur) >= 10:
                idx = self.inference.idx2label["tool"].index(tool_label)
                preds = np.argmax(self.inference.net.forward(self.inference.tok.encode_batch(cur))["tool"], axis=1)
                if float(np.mean(preds == idx)) >= 0.98:
                    self.extra_replay[tool_label] = cur
                    with open(REPLAY_FILE, "w", encoding="utf-8") as f:
                        json.dump(self.extra_replay, f, ensure_ascii=False, indent=2)
                    return {"status": "already_known", "tool": tool_label}
        return self.evolve_model(tool_label, texts, texts[:4], persist_replay=True)

    # ---------- 学习闭环 ----------
    def learn_for_text(self, text: str, trigger: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            cached = self.match_cached(text)
            if cached:
                return {"learned_now": False, "cache_hit_skill": True, "tool_name": cached,
                        "summary": "命中已学技能缓存 `%s`，直接复用技能（无需重新学习）。\n\n" % cached}

            bp = self.match_blueprint(text)
            if not bp:
                return {"learned_now": False, "tool_name": None,
                        "summary": (
                            "当前这句话没有匹配到可现场实例化的技能骨架。现在能现场学会这些技能（不限于内置接口）：\n"
                            "· 计算：任意算式/中文运算词/等差数列省略号求和，如「算一下 1+2+3+...+100」「2的10次方」「三加五」，还能接着上一轮结果续算「再乘以2」；\n"
                            "· 统计：数目录里的文件/文件夹数量，如「我桌面有多少个文件？」；\n"
                            "· 桌面动作：「打开微信」「启动 Safari」「打开 https://example.com」（运行时扫描本机已安装应用，不写死清单）；\n"
                            "· 开放域问答/推荐：「汕头美食有哪些」「红烧肉的做法」「Python怎么读」「为什么天空是蓝色的」（本地优先，本地没有才联网多引擎检索并归纳摘要）；\n"
                            "· 数据查询：预置天气/空气/汇率骨架；任意公开 JSON 接口可用「教学接口」现场教，例如：\n"
                            "  教学接口「查快递」：问法 查一下{no}的快递、{no}快递到哪了 | 接口 https://api.example.com/track?no={no} | 字段 data.status\n"
                            "· 文本规则：用示例现场教，例如：学习「欢迎语」：北京 => 北京欢迎你；上海 => 上海欢迎你"
                        )}

            tool_name = bp["tool_name"]
            pool = bp.get("slot_pool")
            train_texts = self.gen_train_texts(bp["train_templates"], bp["param_kind"],
                                               random.Random(int(time.time())), pool=pool)
            holdout_texts = self.gen_holdout_texts(bp["holdout_templates"], bp["param_kind"], pool=pool)
            # 基于对话内容学习：把本次触发学习的用户原句也纳入训练样本
            trigger = (trigger or text or "").strip()
            if 2 <= len(trigger) <= 48 and trigger not in train_texts:
                train_texts = sorted(set(train_texts) | {trigger})
            spec = {
                "tool_name": tool_name, "description": bp["description"],
                "blueprint_id": bp["blueprint_id"], "param_kind": bp["param_kind"],
                "default_args": bp["default_args"], "test_args": bp["test_args"],
                "cache_ttl": bp["cache_ttl"], "keywords": bp["match_any"],
                "exclude_any": bp["exclude_any"], "pipeline": bp["pipeline"], "verify": bp["verify"],
                "requires_approval": bool(bp.get("requires_approval", False)),
                "local_first": bool(bp.get("local_first", False)),
                "resource": bp.get("resource") or "",
                "required_args": list(bp.get("required_args") or []),
                "override_tools": bp.get("override_tools") or ["calculator", "echo"],
                "slot_pool": pool or [],
                "train_texts": train_texts, "holdout_texts": holdout_texts,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

            try:
                verify_info = self._verify_skill(spec)
            except SkillExecError as e:
                return {"learned_now": False, "tool_name": None,
                        "summary": "现场学习验证未通过（未写入技能，也不影响已有能力）：%s" % e}
            train_rep = self.evolve_model(tool_name, train_texts, holdout_texts)
            if train_rep["status"] != "committed":
                return {"learned_now": False, "tool_name": None,
                        "summary": "技能流水线验证通过，但模型增量训练门禁未达标已自动回滚：%s\n\n" % json.dumps(train_rep, ensure_ascii=False)}

            self.skills[tool_name] = spec
            self._save_skill(spec)
            self.register_into_tools()

            ttl = int(spec.get("cache_ttl") or 0)
            if ttl > 0:
                cache_line = "结果 TTL=%d 秒内临时缓存复用。" % ttl
            elif spec.get("param_kind") == "expr":
                cache_line = "计算类技能不缓存结果，每次都会现场重新求值。"
            elif spec.get("param_kind") == "count":
                cache_line = "统计类技能不缓存结果，每次都按目录当前内容实时统计。"
            else:
                cache_line = "动作类技能不缓存结果，每次都会真实执行。"
            approval_line = ("该技能会改变本机状态，执行前会弹出审批（批准后执行；在设置里勾选「普通工具」自动审批可免点击）。\n"
                             if spec.get("requires_approval") else "")
            summary = (
                "✅ 完成「纯代码自进化」学习并缓存新技能 `%s`（全程未调用 Ollama 或任何外部大模型）：\n"
                "1. 技能合成：用通用安全算子（HTTP 读取、字段提取、应用解析/启动、码表映射、行组合、模板渲染等）组成 %d 步 JSON 流水线（无 exec/eval 代码、不跑 shell）；\n"
                "2. 反写死实测：%s；\n"
                "3. 训练数据自生成：组合生成 %d 条训练样本（含本次对话原句「%s」），另留 %d 条未参与训练的句式做泛化验证；\n"
                "4. 模型在线增量训练：自建 MLP 的 tool 头扩到 %d 个标签（含 none），训练 %d 样本（含基础语料 %d 条与历史技能回放 %d 条防遗忘）× %d 轮，耗时 %.2f 秒；"
                "新技能训练准确率 %.1f%%、留出未见句式准确率 %.1f%%、旧工具准确率 %.1f%%→%.1f%%，权重已热更新并自动备份；\n"
                "5. 双层缓存：技能定义写入 `data/skills/%s.json`（重启保留）；%s\n%s\n"
            ) % (
                tool_name, len(spec["pipeline"]), verify_info["desc"],
                len(train_texts), trigger[:30], len(holdout_texts), train_rep["tool_labels_count"],
                train_rep["train_samples_total"], train_rep["replay_base"], train_rep["replay_learned"],
                train_rep["epoch"], train_rep["elapsed_ms"] / 1000.0,
                train_rep["new_train_acc"] * 100, train_rep["new_holdout_acc"] * 100,
                train_rep["base_tool_acc_before"] * 100, train_rep["base_tool_acc_after"] * 100,
                tool_name, cache_line, approval_line,
            )
            return {"learned_now": True, "tool_name": tool_name, "train": train_rep,
                    "verify": verify_info, "summary": summary}

    # ---------- 注册到 ToolRegistry ----------
    def register_into_tools(self) -> int:
        if self.tools is None:
            return 0
        added = 0
        for tool_name, spec in self.skills.items():
            if tool_name in self.tools.tools and self.tools.tools[tool_name].get("learned"):
                continue

            def make_handler(tname):
                def _h(args):
                    args = dict(args or {})
                    refresh = bool(args.pop("refresh", False))
                    if not any(k in args for k in ("city", "base", "app", "url", "x", "expr", "topic", "query", "path", "names")) and args.get("text"):
                        args = self.extract_args(tname, str(args.pop("text")))
                    return self.run_skill(tname, args, refresh=refresh)
                return _h

            params = [k for k in (spec.get("default_args") or {}) if not str(k).startswith("_")]
            self.tools._reg(tool_name, spec["description"], params,
                            bool(spec.get("requires_approval", False)), make_handler(tool_name), category="learned")
            self.tools.tools[tool_name]["learned"] = True
            self.tools.tools[tool_name]["cache_ttl"] = spec.get("cache_ttl", 600)
            self.tools.tools[tool_name]["param_kind"] = spec.get("param_kind")
            self.tools.tools[tool_name]["keywords"] = spec.get("keywords") or []
            added += 1
        return added

    # ---------- 执行与结果 TTL 缓存 ----------
    def run_skill(self, tool_name: str, args: Dict[str, Any], refresh: bool = False) -> Dict[str, Any]:
        spec = self.skills.get(tool_name)
        if not spec:
            raise SkillExecError("未找到已学技能: %s" % tool_name)
        clean_args = {k: v for k, v in (args or {}).items() if v is not None and k != "refresh"}
        for k, v in (spec.get("default_args") or {}).items():
            clean_args.setdefault(k, v)
        cache_on = self._cfg().get("result_cache_enabled", True)
        ttl = int(spec.get("cache_ttl") or 0) if cache_on else 0
        ck = tool_name + "|" + json.dumps(clean_args, sort_keys=True, ensure_ascii=False)
        now = time.time()
        if ttl > 0:
            with self._lock:
                if not refresh and ck in self.result_cache:
                    ts, cached_res = self.result_cache[ck]
                    age = now - ts
                    if age < ttl:
                        out = dict(cached_res)
                        out["cache_hit"] = True
                        out["cache_age"] = round(age, 1)
                        out["cache_ttl"] = ttl
                        return out
        t0 = time.time()
        r = self.runner.run(spec["pipeline"], clean_args, cache_ttl=ttl)
        out = dict(r)
        out.update({"cache_hit": False, "cache_age": 0.0, "cache_ttl": ttl,
                    "exec_ms": round((time.time() - t0) * 1000, 1)})
        if ttl > 0:
            with self._lock:
                self.result_cache[ck] = (time.time(), dict(out))
                if len(self.result_cache) > 300:
                    cutoff = time.time() - max(3600, ttl * 2)
                    self.result_cache = {k: v for k, v in self.result_cache.items() if v[0] >= cutoff}
            self._save_result_cache()
        return out

    # ---------- 通用示教：任意文本规则 / 任意公开 JSON 接口（领域不写死） ----------
    _TEACH_HEAD = r"^\s*(?:请|帮我|帮忙|麻烦)?\s*(?:学习|学会|教我|教学|记住)\s*(?:一个|一下|一项|新)?\s*(?:技能|模板|规则)?\s*"
    TEACH_HTTP_RE = re.compile(
        _TEACH_HEAD + r"接口\s*[「『\"“]?\s*(?P<name>[^」』\"”：:]{1,24}?)\s*[」』\"”]?\s*[:：]\s*(?P<body>.+)$", re.S)
    TEACH_TRANSFORM_RE = re.compile(
        _TEACH_HEAD + r"(?:[「『\"“]\s*(?P<name>[^」』\"”]{1,24})\s*[」』\"”])?\s*[:：]?\s*(?P<body>.+)$", re.S)

    @staticmethod
    def _parse_teach_pairs(body: str):
        parts = [p.strip() for p in re.split(r"[；;\n]+", body or "") if p.strip()]
        if not parts:
            return None
        pairs = []
        for p in parts:
            seg = re.split(r"\s*(?:=>|->|→|⇒)\s*", p, maxsplit=1)
            if len(seg) != 2:
                return None
            a = seg[0].strip(" \t\"'“”「」『』")
            b = seg[1].strip(" \t\"'“”「」『』。.")
            if not a or not b:
                return None
            pairs.append((a, b))
        return pairs

    @staticmethod
    def _induce_transform(pairs) -> Dict[str, Any]:
        """从示例对归纳规则：优先「包裹模板」（前缀+输入+后缀），否则常量/精确映射。"""
        ins = [p[0] for p in pairs]
        outs = [p[1] for p in pairs]
        pre = suf = None
        ok = True
        for i, o in zip(ins, outs):
            idx = o.find(i)
            if idx < 0:
                ok = False
                break
            p, s = o[:idx], o[idx + len(i):]
            if pre is None:
                pre, suf = p, s
            elif p != pre or s != suf:
                ok = False
                break
        if ok:
            return {"mode": "wrap", "prefix": pre or "", "suffix": suf or ""}
        if len(set(outs)) == 1:
            return {"mode": "const", "value": outs[0]}
        return {"mode": "lookup", "table": {i: o for i, o in pairs}}

    def _next_tool_name(self, prefix: str) -> str:
        i = 1
        while "%s_%d" % (prefix, i) in self.skills:
            i += 1
        return "%s_%d" % (prefix, i)

    def _teach_transform(self, name: str, pairs) -> Dict[str, Any]:
        with self._lock:
            tool_name = self._next_tool_name("skill_text")
            if not name:
                name = "模板%s" % tool_name.rsplit("_", 1)[-1]
            if any(s.get("trigger") == name for s in self.skills.values()):
                return {"learned_now": False, "error": "已存在同名技能「%s」，请换一个名字再教。" % name}
            induced = self._induce_transform(pairs)
            mode = induced["mode"]
            if mode == "wrap":
                default_args = {"prefix": induced["prefix"], "suffix": induced["suffix"]}
                pipeline = [{"op": "render", "as": "final", "args": {
                    "template": "{args.prefix}{args.x}{args.suffix}", "extra": {"input": "$args.x"}}}]
                rule_desc = "输出 = 「%s」+ 输入 + 「%s」" % (induced["prefix"], induced["suffix"])
                verify_desc = "示教示例全部复现，且未见输入按模板泛化（非查表硬编码）"
            elif mode == "const":
                default_args = {"_const": induced["value"]}
                pipeline = [{"op": "render", "as": "final", "args": {"template": "{args._const}"}}]
                rule_desc = "固定输出「%s」" % induced["value"]
                verify_desc = "示教示例全部复现（常量模式）"
            else:
                table = induced["table"]
                default_args = {}
                pipeline = [
                    {"op": "map_table", "as": "mapped", "args": {"value": "$args.x", "table": table, "default": ""}},
                    {"op": "require", "as": "mapped", "args": {"value": "$mapped", "message": "这个输入不在示教示例里，无法套用该规则"}},
                    {"op": "render", "as": "final", "args": {"template": "{mapped}"}},
                ]
                rule_desc = "精确映射（%d 条示例，未见输入会如实报错）" % len(table)
                verify_desc = "示教示例全部复现（精确映射模式）"

            pool_x: List[str] = []
            for a, _ in pairs:
                if a not in pool_x:
                    pool_x.append(a)
            for c in CITIES_POOL[:12] + ["苹果", "香蕉", "你好", "测试", "世界", "广州"]:
                if c not in pool_x:
                    pool_x.append(c)
            trig_tpls = [
                "用{name}处理{x}", "用{name}生成{x}", "用{name}说{x}", "用{name}套一下{x}",
                "{name}：{x}", "{name} {x}", "{name}处理{x}", "按{name}来{x}", "套用{name}：{x}",
                "帮我用{name}处理{x}", "请用{name}生成{x}", "用{name}把{x}转换一下",
                "按照{name}生成{x}", "{name}生成{x}", "用{name}套用{x}", "拿{name}处理{x}",
            ]
            rng = random.Random(int(time.time()))
            train_set = set()
            tries = 0
            while len(train_set) < 120 and tries < 4000:
                tries += 1
                s = rng.choice(trig_tpls).replace("{name}", name).replace("{x}", rng.choice(pool_x))
                s = rng.choice(["", "", "", "请", "帮我", "麻烦你", "给我"]) + s + rng.choice(["", "", "", "？", "吗", "呢", "，谢谢"])
                s = s.strip(" ，,。？?")
                if 2 <= len(s) <= 40:
                    train_set.add(s)
            train_texts = sorted(train_set)
            holdout_texts = []
            for tpl in ["能不能用{name}帮我处理{x}", "麻烦用{name}生成{x}", "用{name}给我来一个{x}", "请帮我拿{name}处理一下{x}"]:
                for _ in range(2):
                    holdout_texts.append(tpl.replace("{name}", name).replace("{x}", pool_x[(len(holdout_texts) * 3 + 1) % len(pool_x)]))

            spec = {
                "tool_name": tool_name,
                "description": "现场学会的文本模板技能「%s」（示例示教归纳，不调用任何外部模型）" % name,
                "blueprint_id": "taught_transform", "param_kind": "taught_text",
                "default_args": default_args, "test_args": [],
                "cache_ttl": 600, "keywords": [name], "exclude_any": [],
                "pipeline": pipeline,
                "verify": {"kind": "teach_transform", "desc": verify_desc},
                "requires_approval": False, "override_tools": [],
                "trigger": name, "teach_mode": mode,
                "wrap_prefix": induced.get("prefix", ""), "wrap_suffix": induced.get("suffix", ""),
                "examples": [list(p) for p in pairs],
                "train_texts": train_texts, "holdout_texts": holdout_texts,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            try:
                verify_info = self._verify_skill(spec)
            except SkillExecError as e:
                return {"learned_now": False, "error": "示教验证未通过：%s" % e}
            train_rep = self.evolve_model(tool_name, train_texts, holdout_texts, persist_replay=True)
            if train_rep["status"] != "committed":
                return {"learned_now": False,
                        "error": "模型增量训练门禁未达标已自动回滚：%s" % json.dumps(train_rep, ensure_ascii=False)}
            self.skills[tool_name] = spec
            self._save_skill(spec)
            self.register_into_tools()
            summary = (
                "✅ 已现场学会文本模板技能「%s」（工具 `%s`，纯代码归纳，未调用任何外部模型）：\n"
                "1. 示例归纳：%s；\n"
                "2. 验证：%s；\n"
                "3. 自生成 %d 条训练样本 + 留出 %d 条句式，自建 MLP 在线增量训练 %d 样本 × %d 轮（%.2f 秒），"
                "新技能训练准确率 %.1f%%、留出句式准确率 %.1f%%、旧工具准确率 %.1f%%→%.1f%%，权重已热更新并自动备份；\n"
                "4. 已缓存 `data/skills/%s.json`（重启保留），结果 TTL=%d 秒。\n"
                "用法：直接说「用%s处理 广州」或「%s：广州」即可调用。\n\n"
            ) % (
                name, tool_name, rule_desc, verify_desc,
                len(train_texts), len(holdout_texts), train_rep["train_samples_total"],
                train_rep["epoch"], train_rep["elapsed_ms"] / 1000.0,
                train_rep["new_train_acc"] * 100, train_rep["new_holdout_acc"] * 100,
                train_rep["base_tool_acc_before"] * 100, train_rep["base_tool_acc_after"] * 100,
                tool_name, spec["cache_ttl"], name, name,
            )
            return {"learned_now": True, "tool_name": tool_name, "train": train_rep,
                    "verify": verify_info, "summary": summary}

    def _teach_http(self, name: str, body: str) -> Dict[str, Any]:
        with self._lock:
            patterns: List[str] = []
            url_tpl = ""
            field = ""
            for part in re.split(r"[|｜\n]+", body or ""):
                part = part.strip()
                if not part:
                    continue
                m = re.match(r"^(问法|说法|例句|接口|地址|url|URL|字段|取值|结果字段|路径|输出)(?:\s*[:：]\s*|\s+)(.+)$", part)
                if not m:
                    continue
                k, v = m.group(1), m.group(2).strip()
                if k in ("问法", "说法", "例句"):
                    patterns += [x.strip() for x in re.split(r"[、；;]+", v) if x.strip()]
                elif k in ("接口", "地址", "url", "URL"):
                    url_tpl = v
                else:
                    field = re.sub(r"^\$\.?", "", v).strip()
            fmt = "接口教学格式：教学接口「名称」：问法 查一下{no}的快递、{no}快递到哪了 | 接口 https://api.example.com/track?no={no} | 字段 data.status"
            if not patterns or not url_tpl:
                return {"learned_now": False, "error": fmt}
            if not re.match(r"^https?://", url_tpl, re.I):
                return {"learned_now": False, "error": "接口地址必须是 http:// 或 https:// 开头的 URL 模板。\n" + fmt}
            slot_re = re.compile(r"\{([^{}\s]+)\}")

            def norm_slot(s: str) -> str:
                return s[5:] if s.startswith("args.") else s

            slots: List[str] = []
            for s in slot_re.findall(url_tpl) + [s for p in patterns for s in slot_re.findall(p)]:
                s = norm_slot(s)
                if s not in slots:
                    slots.append(s)
            # 教学语法用 {参数} 简写；流水线渲染器要求写成 {args.参数}
            url_tpl = slot_re.sub(lambda m: "{args.%s}" % norm_slot(m.group(1)), url_tpl)
            field = slot_re.sub(lambda m: "{args.%s}" % norm_slot(m.group(1)), field)
            pat_objs = []
            for p in patterns:
                parts = re.split(r"(\{[^{}\s]+\})", re.sub(r"\s+", "", p))
                rx_parts: List[str] = []
                slot_map: Dict[str, str] = {}
                for tok in parts:
                    if not tok:
                        continue
                    mm = re.fullmatch(r"\{([^{}\s]+)\}", tok)
                    if mm:
                        sname = norm_slot(mm.group(1))
                        g = "g%d" % len(slot_map)
                        slot_map[g] = sname
                        rx_parts.append("(?P<%s>.+?)" % g)
                    else:
                        rx_parts.append(re.escape(tok))
                pat_objs.append({"pattern": p, "regex": "^" + "".join(rx_parts) + "$", "slot_map": slot_map})
            covered = set()
            for po in pat_objs:
                covered.update(po["slot_map"].values())
            missing = [s for s in slots if s not in covered]
            if missing:
                return {"learned_now": False,
                        "error": "问法里没有标出参数：%s。请在问法中用 {参数名} 标出，例如「查一下{no}的快递」。" % "、".join("{%s}" % s for s in missing)}

            def sample_pool(slot: str) -> List[str]:
                if slot in ("city", "城市"):
                    return CITIES_POOL[:12]
                return ["12345", "A1B2", "10086", "2026", "XYZ", "测试值", "abc123", "示例9"]

            rng = random.Random(int(time.time()))
            train_set = set()
            tries = 0
            while len(train_set) < 120 and tries < 5000:
                tries += 1
                po = rng.choice(pat_objs)
                s = po["pattern"]
                for g, sname in po["slot_map"].items():
                    s = s.replace("{%s}" % sname, rng.choice(sample_pool(sname)))
                s = rng.choice(["", "", "", "请", "帮我", "麻烦你", "给我"]) + s + rng.choice(["", "", "", "？", "吗", "呢", "，谢谢"])
                s = s.strip(" ，,。？?")
                if 2 <= len(s) <= 48:
                    train_set.add(s)
            train_texts = sorted(train_set)
            holdout_texts = []
            hv = ["998877", "ZZ9", "2027", "测试甲"]
            for tpl in ["能不能帮我%s", "请问%s", "%s，谢谢", "麻烦%s"]:
                for _ in range(2):
                    po = pat_objs[len(holdout_texts) % len(pat_objs)]
                    s = po["pattern"]
                    for g, sname in po["slot_map"].items():
                        s = s.replace("{%s}" % sname, hv[len(holdout_texts) % len(hv)])
                    holdout_texts.append(tpl % s)

            rendered_sample = _render(url_tpl, {"args": {s: "sample" for s in slots}})
            host = urllib.parse.urlparse(rendered_sample).netloc or "接口"
            out_lines = ["【%s】（来源：%s）" % (name, host)]
            for s in slots:
                out_lines.append("· %s = {args.%s}" % (s, s))
            out_lines.append("· 结果：{result}")
            output_tpl = "\n".join(out_lines)
            pipeline = [
                {"op": "http_json", "as": "raw", "args": {"url_tpl": url_tpl, "params": {}, "timeout": 12}},
                {"op": "pick", "as": "result", "args": {"from": "$raw", "path_tpl": field, "default": None}},
                {"op": "require", "as": "result", "args": {
                    "value": "$result", "message": "接口返回中未找到字段「%s」" % (field or "(整段返回)")}},
                {"op": "render", "as": "final", "args": {"template": output_tpl, "extra": {"result": "$result"}}},
            ]
            core = re.sub(r"^(?:查一下|查询|查|看看|看|获取|查看|搜索|搜|找|问一下|问|帮我|请)", "", name).strip()
            keywords: List[str] = []
            for k in (name, core):
                if len(k) >= 2 and k not in keywords:
                    keywords.append(k)
            if not keywords:
                keywords = [name]
            examples = []
            for po in pat_objs[:3]:
                s = po["pattern"]
                for g, sname in po["slot_map"].items():
                    s = s.replace("{%s}" % sname, "示例")
                examples.append(s)
            tool_name = self._next_tool_name("skill_http")
            spec = {
                "tool_name": tool_name,
                "description": "现场学会的数据查询技能「%s」（任意公开 JSON 接口，教学定义）" % name,
                "blueprint_id": "taught_http", "param_kind": "taught_http",
                "default_args": {}, "test_args": [],
                "cache_ttl": 600, "keywords": keywords, "exclude_any": [],
                "pipeline": pipeline,
                "verify": {"kind": "http_teach",
                           "desc": "接口域名可达性与问法模板结构校验通过（首次查询真实调用，异常会如实报错）"},
                "requires_approval": False, "override_tools": [],
                "teach_name": name, "url_tpl": url_tpl, "field": field,
                "slots": slots, "query_patterns": pat_objs, "examples": examples,
                "train_texts": train_texts, "holdout_texts": holdout_texts,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            try:
                verify_info = self._verify_skill(spec)
            except SkillExecError as e:
                return {"learned_now": False, "error": "接口教学验证未通过：%s" % e}
            train_rep = self.evolve_model(tool_name, train_texts, holdout_texts, persist_replay=True)
            if train_rep["status"] != "committed":
                return {"learned_now": False,
                        "error": "模型增量训练门禁未达标已自动回滚：%s" % json.dumps(train_rep, ensure_ascii=False)}
            self.skills[tool_name] = spec
            self._save_skill(spec)
            self.register_into_tools()
            ex = "、".join("「%s」" % e for e in examples[:3])
            summary = (
                "✅ 已现场学会数据接口技能「%s」（工具 `%s`，纯代码流水线，未调用任何外部大模型）：\n"
                "1. 技能合成：%d 步 JSON 流水线（http_json → pick 字段「%s」→ require → render），无 exec、不跑 shell，且拦截内网地址防 SSRF；\n"
                "2. 验证：%s；\n"
                "3. 自生成 %d 条训练样本 + 留出 %d 条句式，自建 MLP 在线增量训练 %d 样本 × %d 轮（%.2f 秒），"
                "新技能训练准确率 %.1f%%、留出句式准确率 %.1f%%、旧工具准确率 %.1f%%→%.1f%%，权重已热更新并自动备份；\n"
                "4. 已缓存 `data/skills/%s.json`（重启保留），结果 TTL=%d 秒。\n"
                "用法：按教过的问法直接提问，例如 %s。\n\n"
            ) % (
                name, tool_name, len(pipeline), field or "(整段返回)", verify_info["desc"],
                len(train_texts), len(holdout_texts), train_rep["train_samples_total"],
                train_rep["epoch"], train_rep["elapsed_ms"] / 1000.0,
                train_rep["new_train_acc"] * 100, train_rep["new_holdout_acc"] * 100,
                train_rep["base_tool_acc_before"] * 100, train_rep["base_tool_acc_after"] * 100,
                tool_name, spec["cache_ttl"], ex or "按学过的问法",
            )
            return {"learned_now": True, "tool_name": tool_name, "train": train_rep,
                    "verify": verify_info, "summary": summary}

    def try_teach(self, text: str) -> Optional[Dict[str, Any]]:
        """识别示教指令；不是示教指令返回 None，是但失败返回 {'learned_now': False, 'error': ...}。"""
        t = (text or "").strip()
        if not re.match(r"^(?:请|帮我|帮忙|麻烦)?\s*(?:学习|学会|教我|教学|记住)", t):
            return None
        try:
            m = self.TEACH_HTTP_RE.match(t)
            if m:
                return self._teach_http(m.group("name").strip(), m.group("body"))
            m = self.TEACH_TRANSFORM_RE.match(t)
            if m:
                body = m.group("body")
                pairs = self._parse_teach_pairs(body)
                if pairs:
                    return self._teach_transform((m.group("name") or "").strip(), pairs)
                if "接口" in body or "http" in body.lower():
                    return {"learned_now": False,
                            "error": "接口教学格式：教学接口「名称」：问法 查一下{no}的快递、{no}快递到哪了 | 接口 https://api.example.com/track?no={no} | 字段 data.status"}
        except SkillExecError as e:
            return {"learned_now": False, "error": str(e)}
        except Exception as e:
            return {"learned_now": False, "error": "示教失败：%s" % e}
        return None

    def _extract_taught_text(self, spec: Dict[str, Any], text: str) -> Dict[str, Any]:
        name = str(spec.get("trigger") or "")
        idx = (text or "").lower().find(name.lower())
        if idx < 0:
            raise SkillExecError("请用「%s <输入>」的格式调用，例如「用%s处理 北京」" % (name, name))
        rest = text[idx + len(name):].strip(" ：:，,。.！!？?、\"'“”「」『』")
        rest = re.sub(r"^(?:帮我|给我|请|把|对|将|处理|生成|转换|套用|套一下|来一个|来|说|一下)+", "", rest)
        rest = re.sub(r"(?:处理|生成|转换|套一下|一下|吧|呢|吗|的)+$", "", rest).strip(" ：:，,。.！!？?、")
        if not rest:
            raise SkillExecError("没识别到要处理的内容，请说「%s 你的输入」，例如「用%s处理 北京」" % (name, name))
        return {"x": rest}

    def _extract_taught_http(self, spec: Dict[str, Any], text: str) -> Dict[str, Any]:
        norm = re.sub(r"[\s，。！？、,.!?；;：:]+", "", text or "")
        norm = re.sub(r"^(?:帮我|帮忙|请|麻烦|麻烦你|给我|我想知道|想知道|能不能|可以)+", "", norm)
        for po in spec.get("query_patterns") or []:
            m = re.fullmatch(po["regex"], norm)
            if m:
                return {sname: m.group(g) for g, sname in (po.get("slot_map") or {}).items()}
        exs = spec.get("examples") or []
        hint = "、".join("「%s」" % e for e in exs[:3])
        raise SkillExecError("没匹配到学过的问法，请按教过的说法提问，例如：%s" % (hint or "（无示例）"))

    # ---------- 对话学习：对话日志 + 本地优先资料检索（本地走不通才联网） ----------
    def log_dialogue(self, session_id: str, text: str, extra: Optional[Dict[str, Any]] = None):
        try:
            rec = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "session_id": session_id,
                   "text": (text or "")[:200]}
            if extra:
                rec.update(extra)
            with self._lock:
                with open(DIALOGUE_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                try:
                    if os.path.getsize(DIALOGUE_LOG) > 200 * 1024:
                        with open(DIALOGUE_LOG, "r", encoding="utf-8") as f:
                            lines = f.readlines()[-200:]
                        with open(DIALOGUE_LOG, "w", encoding="utf-8") as f:
                            f.writelines(lines)
                except Exception:
                    pass
        except Exception:
            pass

    def record_dialogue_sample(self, tool_name: str, text: str):
        """把「模型没认出、但关键词缓存命中了已学技能」的对话原句记入回放池，下次增量训练时学习该说法。"""
        t = (text or "").strip()
        if not (2 <= len(t) <= 48) or tool_name not in self.skills:
            return
        cur = self.extra_replay.setdefault(tool_name, [])
        if t in cur or len(cur) >= 60:
            return
        cur.append(t)
        try:
            with open(REPLAY_FILE, "w", encoding="utf-8") as f:
                json.dump(self.extra_replay, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    @staticmethod
    def _local_lookup(topic: str, limit: int = 3, max_files: int = 600, budget_s: float = 1.5):
        """只读、限量扫描本地资料（桌面/文稿/下载或 LOCALAGENT_LOCAL_DIRS），命中主题的文件名与文本片段。"""
        topic = (topic or "").strip()
        if len(topic) < 2:
            return []
        tl = topic.lower()
        hits: List[Dict[str, Any]] = []
        scanned = 0
        t0 = time.time()
        for root in LOCAL_SEARCH_ROOTS:
            if not os.path.isdir(root):
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if not d.startswith(".")
                               and d not in ("node_modules", "Library", "Applications", "__pycache__")]
                depth = dirpath[len(root):].count(os.sep)
                if depth >= 3:
                    dirnames[:] = []
                for fn in filenames:
                    if fn.startswith("."):
                        continue
                    scanned += 1
                    if scanned > max_files or time.time() - t0 > budget_s:
                        break
                    fp = os.path.join(dirpath, fn)
                    low_fp = fp.lower()
                    if any(s in low_fp for s in LOCAL_SENSITIVE):
                        continue
                    ext = os.path.splitext(fn)[1].lower()
                    name_hit = tl in fn.lower()
                    try:
                        size = os.path.getsize(fp)
                    except OSError:
                        continue
                    snippet = ""
                    content_hit = False
                    if ext in LOCAL_TEXT_EXTS and size <= 512 * 1024:
                        try:
                            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                                body = f.read(200000)
                            idx = body.lower().find(tl)
                            if idx >= 0:
                                content_hit = True
                                s = max(0, idx - 40)
                                snippet = re.sub(r"[ \t\u3000]+", " ",
                                                 body[s: idx + len(tl) + 240]).strip()
                        except Exception:
                            pass
                    if content_hit or name_hit:
                        hits.append({"path": fp, "name": fn, "snippet": snippet,
                                     "score": (2 if content_hit else 0) + (1 if name_hit else 0)})
                if scanned > max_files or time.time() - t0 > budget_s:
                    break
            if scanned > max_files or time.time() - t0 > budget_s:
                break
        hits.sort(key=lambda h: -h["score"])
        return hits[:limit]

    def local_knowledge_for_topic(self, topic: str, refresh: bool = False) -> Optional[str]:
        """本地优先（按主题）：先查本地知识缓存，再只读扫描本地资料；都没有返回 None（之后才联网学习）。"""
        topic = (topic or "").strip()
        if len(topic) < 2:
            return None
        ck = "local_knowledge|" + topic.lower()
        now = time.time()
        cache_on = self._cfg().get("result_cache_enabled", True)
        with self._lock:
            cached = self.result_cache.get(ck) if cache_on else None
        if cache_on and cached and not refresh and now - cached[0] < 86400:
            return (cached[1].get("text") or "") + "\n[本地优先：命中本地知识缓存，未联网]"
        if not refresh and now - self._local_miss.get(topic.lower(), 0) < 300:
            return None
        hits = self._local_lookup(topic)
        if not hits:
            self._local_miss[topic.lower()] = now
            return None
        best = hits[0]
        raw = re.sub(r"[ \t\u3000]+", " ", best.get("snippet") or "").strip()
        snip = ""
        if raw:
            sents = [s for s in _split_sentences(raw) if s and not s.lstrip().startswith("#")]
            if len(sents) > 1 and not re.search(r"[。！？!?；;.…]$", raw):
                sents = sents[:-1]  # 片段末尾多半被截断，不参与摘要选句
            if not sents:
                sents = _split_sentences(raw)
            if sents:
                snip = max(sents, key=lambda s: (
                    topic.lower() in s.lower(),
                    1 if re.search(r"(是|指|称为|叫做|定义|研究|利用|通过)", s) else 0,
                    1 if 16 <= len(s) <= 140 else 0,
                ))
            else:
                snip = raw
            snip = snip[:140]
        lines = ["【本地优先：在本地资料中找到与「%s」相关的内容】（未联网）" % topic,
                 "最佳匹配：%s" % best["name"],
                 "路径：%s" % best["path"]]
        if snip:
            lines.append("摘要：%s" % snip)
        others = [h["name"] for h in hits[1:4] if h["name"] != best["name"]]
        if others:
            lines.append("· 另有 %d 个相关文件：%s" % (len(others), "、".join(others[:3])))
        lines.append("· 说明：本地已有相关资料，本次未联网；本地找不到时才会自动联网检索并沉淀为新技能。")
        txt = "\n".join(lines)
        if cache_on:
            with self._lock:
                self.result_cache[ck] = (now, {"text": txt, "source": "local"})
            self._save_result_cache()
        return txt

    def local_first_answer(self, text: str, refresh: bool = False) -> Optional[str]:
        """本地优先：对知识类提问先查本地知识缓存与本地资料；都没有返回 None（之后才联网学习）。"""
        bp = self.match_blueprint(text)
        if not bp or not bp.get("local_first"):
            return None
        return self.local_knowledge_for_topic(self._extract_topic(text), refresh=refresh)

    # ---------- 未安装应用时的明确提示（避免「打开微信」被误当成读文件） ----------
    @staticmethod
    def looks_like_app_launch(text: str) -> bool:
        t = (text or "").strip()
        m = re.match(r"^(?:请|帮我|帮忙|麻烦|麻烦你|给我|能不能|可以|你)?\s*(?:打开|启动|开启|开一下|运行)\s*(?P<t>.+?)\s*[。！!？?]?$", t)
        if not m:
            return False
        target = m.group("t").strip()
        if not target or len(target) > 30:
            return False
        low = target.lower()
        if any(x in low for x in ("文件", "文件夹", "目录", "网址", "链接", "网页", "网站", "http", "www.", "。", "，")):
            return False
        if re.search(r"\.(?:txt|md|json|py|js|html|pdf|docx?|xlsx?|csv|log|ya?ml|toml|ini|sh|png|jpe?g|zip)$", low):
            return False
        if "." in target:
            return False
        return True

    @staticmethod
    def app_not_found_reply(text: str) -> str:
        m = re.match(r"^(?:请|帮我|帮忙|麻烦|麻烦你|给我|能不能|可以|你)?\s*(?:打开|启动|开启|开一下|运行)\s*(?P<t>.+?)\s*[。！!？?]?$", (text or "").strip())
        target = _clean_app_query(m.group("t") if m else text)
        apps = _scan_apps()
        sample = [a["name"] for a in apps[:6]]
        return ("本机没有找到应用「%s」，所以没法执行。\n"
                "· 已实时扫描 /Applications、~/Applications、/System/Applications 等目录（当前共 %d 个应用）；\n"
                "· 可以换一个本机已安装的应用名再试（例如：%s），或先安装「%s」。"
                % (target, len(apps), "、".join(sample) or "Safari", target))

    # ---------- 不确定就问 + 可选项列前 N 项让用户确定 ----------
    def clarify_pick_text(self, text: str) -> Optional[str]:
        """系统指令「澄清 / 确认一下」：把待澄清的问题重新列出来；没有待澄清返回 None。"""
        low = (text or "").strip().lower()
        if not any(k in low for k in ("澄清", "确认一下", "再确认", "帮我确认")):
            return None
        p = self.pending.get("pending")
        if not p or time.time() - p.get("at", 0) > 1200:
            return None
        return format_clarify(p)

    def maybe_clarify(self, text: str, sid: str, tool: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """动作/查询类技能命中时，先判断有没有歧义/缺参数：
        - 无法确定 → 不贸然执行，列出前 N 个可选项/能做的事，等用户回复序号/文字后再执行；
        - 有把握 → 返回 None，照常走真实执行（动作类技能始终真实执行，不伪造结果）。"""
        self._pending_ctx = dict(self.pending.get("ctx") or {}) if isinstance(self.pending, dict) else {}
        spec = tool or self.match_cached(text)
        if not spec or self.skills.get(spec) is None:
            return None
        sp = self.skills[spec] or {}
        kind = sp.get("param_kind")
        t = (text or "").strip()
        # ---------- 先说清楚要做什么：缺必要参数的技能先问用户，不让「没说算什么/查什么」直接报错 ----------
        # （计算题里「2加4等于多少」是完整算式，由 _parse_math_text 判定，这里不会误问）
        if kind in ("expr", "count", "topic"):
            miss0 = self.missing_for(spec, t, require_params=True)
            if miss0:
                reqs = list(miss0.get("missing") or [kind])
                if kind == "expr":
                    self.set_ctx(math_mem=dict(self._calc_memory), expr_text=t)
                return self._ask(sid, {
                    "id": "math_clarify" if kind == "expr" else "missing_args",
                    "kind": "choice", "bind_tool": spec, "bind_kind": kind,
                    "question": str(miss0.get("question") or "要执行「%s」还需要你补充一点信息，你看是哪种情况？" % spec),
                    "reason": str(miss0.get("reason") or "我不太确定你的意思，先问清楚再执行，避免猜错。"),
                    "options": miss0.get("options") or [], "mode": "fill", "missing": reqs,
                    "preset": {k: v.get("value") for k, v in miss0.items() if isinstance(v, dict) and "value" in v},
                })
        # ---------- 应用选择：技能学的时候没找到精确应用，名字模糊时只列候选（执行时现场解析/审批） ----------
        if kind == "app_choices":
            q = _clean_app_query(t)
            if not q:
                apps = _scan_apps()
                if not apps:
                    return None
                opts = [{"label": "%s（%s）" % (c["name"], c["path"]), "value": c["name"], "hint": c["path"],
                         "app": c["name"]} for c in apps[:4]]
                self.set_ctx(app_more={})
                opts.append({"label": "取消", "value": "__cancel__"})
                return self._ask(sid, {
                    "id": "app_open", "kind": "choice", "bind_tool": spec, "bind_kind": "app_choices",
                    "question": "你想打开哪个应用？",
                    "reason": "你还没说应用名，我先按本机已安装应用列出前 %d 个，请选一个（回复序号或名字）。" % len(opts[:-1]),
                    "options": opts,
                })
            if find_app(q):
                return None
            cands, _why = _app_candidates(q, limit=12)
            if not cands:
                cands, _why = _fuzzy_apps(q, limit=12)
            if cands:
                top, more = cands[:5], cands[5:9]
                opts = [{"label": "%s（%s）" % (c["name"], c["path"]), "value": c["name"], "hint": c["path"],
                         "app": c["name"]} for c in top]
                n_opt = len(opts)
                if more:
                    opts.append({"label": "还有别的候选（再看 %d 个）" % len(more), "value": "__choices__"})
                opts.append({"label": "取消", "value": "__cancel__"})
                self.set_ctx(app_more={q: [{"name": c["name"], "path": c["path"]} for c in more]})
                return self._ask(sid, {
                    "id": "app_ambiguous", "kind": "choice", "bind_tool": spec, "bind_kind": "app_choices",
                    "question": "「%s」不是本机已安装应用的确切名称，我找到了下面这些相近的应用：" % q,
                    "reason": "我不确定你说的是哪一个，先按相近程度列出前 %d 个让你确认；选好后我会立刻执行。" % n_opt,
                    "options": opts,
                    "preset": {"query": q, "more": [{"name": c["name"], "path": c["path"]} for c in more]},
                })
            apps = _scan_apps()
            if not apps:
                return None
            opts = [{"label": a["name"], "value": a["name"], "hint": a["path"], "app": a["name"]} for a in apps[:4]]
            if not any(o["label"] == "其他（换一种说法）" for o in opts):
                opts.append({"label": "其他（换一种说法）", "value": "__none__"})
            opts.append({"label": "取消", "value": "__cancel__"})
            return self._ask(sid, {
                "id": "app_not_found", "kind": "choice", "bind_tool": spec, "bind_kind": "app_choices",
                "question": "本机没有找到应用「%s」。" % (q or t),
                "reason": "已实时扫描 /Applications、~/Applications、/System/Applications 等目录，共 %d 个应用。"
                          "下面列出前 %d 个已安装应用，也可以回复「其他」后直接告诉我应用名。" % (len(apps), len(opts) - 2),
                "options": opts, "allow_none": True,
            })
        # ---------- 天气/空气质量：只说省名（没说城市）→ 列前 N 个城市让用户挑 ----------
        if kind == "city" and sp.get("blueprint_id") in ("bp_weather_openmeteo", "bp_air_quality_openmeteo"):
            city, note, unresolved = self._resolve_city(t, clarify=True)
            prov = getattr(self, "_city_province", None)
            metric = "空气质量" if "air" in sp.get("blueprint_id", "") else "天气"
            if not city and prov:
                cities = PROVINCE_CITIES.get(prov) or [PROVINCE_CAPITAL[prov]]
                opts = [{"label": "%s（%s）" % (c, "省会" if i == 0 else "常见城市"), "value": c, "hint": c}
                        for i, c in enumerate(cities[:5])]
                opts.append({"label": "取消", "value": "__cancel__"})
                self.set_ctx(city_province=prov, metric=metric)
                return self._ask(sid, {
                    "id": "city_pick", "kind": "choice", "bind_tool": spec, "bind_kind": "city",
                    "question": "你说的「%s」是一个省/地区，想看哪个城市的%s？" % (prov, metric),
                    "reason": "一个省里有多个城市，%s差异可能很大，我不替你猜，先列出最常被问的前 %d 个。" % (metric, len(opts) - 1),
                    "options": opts,
                })
            if prov:
                self.set_ctx(city_province=prov, metric=metric)
            return None
        # ---------- 桌面动作：打开应用（名字不确定时只列候选，绝不硬猜；确认后才走审批+真实启动） ----------
        if kind == "app":
            q = _clean_app_query(t)
            if not q:
                apps = _scan_apps()
                opts = [{"label": "%s（%s）" % (a["name"], a["path"]), "value": a["name"], "hint": a["path"],
                         "app": a["name"]} for a in apps[:4]]
                if not opts:
                    return None
                opts.append({"label": "取消", "value": "__cancel__"})
                return self._ask(sid, {
                    "id": "app_open", "kind": "choice", "bind_tool": spec, "bind_kind": "app",
                    "question": "你想打开哪个应用？",
                    "reason": "你还没说应用名，我先按本机已安装应用列出前 %d 个，请选一个（回复序号或名字）。" % len(opts[:-1]),
                    "options": opts,
                })
            exact = find_app(q)
            if exact:
                # 输入本身就是某个已安装应用的名称/别名（如「微信」「Safari」）：不硬猜别的，照常走审批 + 真实启动
                return None
            cands_all, _why1 = _app_candidates(q, limit=12)
            if not cands_all:
                cands_all, _why2 = _fuzzy_apps(q, limit=12)
            if cands_all:
                top, more = cands_all[:5], cands_all[5:9]
                opts = [{"label": "%s（%s）" % (c["name"], c["path"]), "value": c["name"], "hint": c["path"],
                         "app": c["name"]} for c in top]
                n_opt = len(opts)
                if more:
                    opts.append({"label": "还有别的候选（再看 %d 个）" % len(more), "value": "__choices__"})
                opts.append({"label": "取消", "value": "__cancel__"})
                preset = {"query": q, "more": [{"name": c["name"], "path": c["path"]} for c in more]}
                self.set_ctx(app_more={q: preset["more"]})
                return self._ask(sid, {
                    "id": "app_ambiguous", "kind": "choice", "bind_tool": spec,
                    "bind_kind": "app",
                    "question": ("「%s」可能对应多个应用，我按相近程度列出来，你要打开哪一个？" % q) if exact
                                else ("「%s」不是本机已装应用的确切名称，名称相近的有这些：" % q),
                    "reason": "我不确定你说的是哪一个，先按相近程度列出前 %d 个让你确认；选好后我会立刻执行（需要确认的应用会再弹审批）。" % n_opt,
                    "options": opts, "preset": preset,
                })
            # 完全找不到：不执行，列前 N 个已安装应用让用户选（不编造结果）
            apps = _scan_apps()
            opts = [{"label": a["name"], "value": a["name"], "hint": a["path"],
                     "app": a["name"]} for a in apps[:4]]
            if not opts:
                return None
            opts.append({"label": "其他（换一种说法）", "value": "__none__"})
            opts.append({"label": "取消", "value": "__cancel__"})
            return self._ask(sid, {
                "id": "app_not_found", "kind": "choice", "bind_tool": spec,
                "bind_kind": "app",
                "question": "本机没有找到应用「%s」。" % q,
                "reason": "已实时扫描 /Applications、~/Applications、/System/Applications 等目录，共 %d 个应用。"
                          "我不知道你要的是哪个——先列出本机前 %d 个应用，你可以选一个，或选「其他」后直接说应用名。" % (len(apps), len(opts) - 2),
                "options": opts, "allow_none": True,
            })
        # ---------- 文件查找：有多个同等可能的最佳候选时让用户挑 ----------
        if kind == "file":
            try:
                q = self._extract_file_query(t)
            except Exception:
                return None
            if not q:
                return None
            try:
                ff = _op_find_file(q, limit=4)
            except SkillExecError:
                return None  # 没找到：交给技能如实回复「没有找到」
            best = ff.get("best") or {}
            others = ff.get("others") or []
            bs = float(best.get("score") or 0)
            # 只有「真正难分高下」才追问：同名/同主名的候选（分数差 ≤4，含项目目录 +4 的优先加成）才列出来让用户挑；
            # 只是前缀相同但文件名不同的（run.command vs run.bat）不算歧义，直接给最佳匹配
            rivals = [o for o in others if float(o.get("score") or 0) >= bs - 4.0]
            if rivals:
                opts = [{"label": best["path"], "value": best["path"],
                         "hint": "最佳匹配（%s）" % ("当前目录优先" if best["path"].startswith(BASE + os.sep) else "按相关度排第一")}]
                for o in rivals[:3]:
                    opts.append({"label": o["path"], "value": o["path"], "hint": "同名/同主名，相关度相近"})
                opts.append({"label": "取消", "value": "__cancel__"})
                return self._ask(sid, {
                    "id": "file_ambiguous", "kind": "choice", "bind_tool": spec, "bind_kind": "file",
                    "question": "找到 %d 个相关度相近的「%s」文件，不确定你要哪一个，按相关度列前 %d 个：" % (1 + len(rivals), q, len(opts) - 1),
                    "reason": "这些文件同名或同主名、分数接近，我不替你猜；请选一个序号（或直接说完整路径）。",
                    "options": opts, "value_field": "path", "preset": {"query": q},
                })
            return None
        # ---------- 桌面动作：打开网址 ----------
        if kind == "url":
            url = self._extract_url(t)
            if url and re.fullmatch(r"https?://[^/\s]+\.[^/\s]+", url or "", re.I):
                return self._ask(sid, {
                    "id": "url_confirm", "kind": "choice", "bind_tool": spec, "bind_kind": "url",
                    "question": "要打开的是 %s 吗？" % url,
                    "reason": "网址不含具体页面路径，我先确认域名再打开浏览器。",
                    "options": [
                        {"label": "是，打开 %s" % url, "value": "__yes__", "url": url},
                        {"label": "不是，我要打开别的网址", "value": "__open_url__"},
                    ],
                })
            return None
        # ---------- 通用兜底：题面信息不全/有歧义的学习型技能（计算、统计、开放域问答） ----------
        if kind in ("expr", "count", "topic"):
            miss = self.missing_for(spec, t)
            if miss:
                reqs = list(miss.get("missing") or [kind])
                if kind == "expr":
                    self.set_ctx(math_mem=dict(self._calc_memory), expr_text=t)
                return self._ask(sid, {
                    "id": "math_clarify" if kind == "expr" else "missing_args",
                    "kind": "choice", "bind_tool": spec, "bind_kind": kind,
                    "question": str(miss.get("question") or "要执行「%s」还需要你补充一点信息，你看是哪种情况？" % spec),
                    "reason": str(miss.get("reason") or "我不太确定你的意思，先问清楚再执行，避免猜错。"),
                    "options": miss.get("options") or [], "mode": "fill", "missing": reqs,
                    "preset": {k: v.get("value") for k, v in miss.items() if isinstance(v, dict) and "value" in v},
                })
            return None
        return None

    def _ask(self, sid: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """登记待澄清问题并返回回复文本。"""
        qid = "q_" + uuid.uuid4().hex[:8]
        payload = dict(payload)
        payload.update({"id": qid, "session_id": sid, "at": time.time(), "asked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "_asked_t2": round(time.time(), 2)})
        payload["_turn_at"] = round(time.time(), 2)
        payload["_ask_turn"] = self._turn
        payload.pop("_dead", None)
        self._turns_with_ask.add(self._turn)
        self.pending["pending"] = payload
        payload["text"] = format_clarify(payload)
        self.pending["ctx"] = dict(self._pending_ctx or {})
        self._save_pending()
        if getattr(self, "bus", None) is not None:
            self.bus.publish("clarify", {"session_id": sid, "pending": public_pending(payload)})
        return payload

    def get_pending(self, sid: Optional[str] = None) -> Optional[Dict[str, Any]]:
        p = self.pending.get("pending")
        if not p:
            return None
        if time.time() - p.get("at", 0) > 1200:  # 20 分钟未回复视为过期
            self.clear_pending()
            return None
        if sid and p.get("session_id") != sid:
            return None
        return p

    def clear_pending(self, sid: Optional[str] = None):
        p = self.pending.get("pending")
        if not p:
            return
        if sid and p.get("session_id") != sid:
            return
        self.pending["pending"] = None
        self.pending["ctx"] = {}
        self._pending_ctx = {}
        payload = {"session_id": p.get("session_id"), "id": p.get("id"), "cleared": True}
        self._save_pending()
        if getattr(self, "bus", None) is not None:
            self.bus.publish("clarify", {"session_id": payload["session_id"], "pending": None})

    @staticmethod
    def resolve_choice(p: Dict[str, Any], text: str) -> Optional[Dict[str, Any]]:
        """把用户回复「1 / 第二个 / 1和3 / 名字」映射到选项；认不出返回 None（视为用户换了个新话题）。"""
        t = (text or "").strip()
        opts = p.get("options") or []
        if not t or not opts:
            return None
        if t in ("取消", "算了", "不用了", "先不", "不选了", "不要了", "cancel"):
            return {"cancel": True}

        def pick(idx: int) -> Optional[Dict[str, Any]]:
            return dict(opts[idx]) if 0 <= idx < len(opts) else None

        m = re.fullmatch(r"第?\s*([0-9１-９一二两三四五六七八九十]+)\s*(?:个|项|条|种|号|吧)?[。.!！?？]?", t)
        if m:
            s = "".join(chr(ord(c) - 0xFEE0) if "１" <= c <= "９" else c for c in m.group(1))
            if s.isdigit():
                return pick(int(s) - 1)
            cn = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
            if all(c in cn for c in s) and len(s) <= 2:
                return pick(cn[s] - 1 if len(s) == 1 else 10 * cn[s[0]] + cn[s[1]])
            return None
        # 「第一个」「第二项」已经覆盖；下面处理「1和3」「都要」这种多选
        if any(k in t for k in ("都要", "全都", "全部", "都选")) and len(opts) > 1:
            return {"multi": [dict(o) for o in opts]}
        parts = re.split(r"[和、,，与及\s]+", t)
        if len(parts) > 1 and all(re.fullmatch(r"[0-9１-９]+", x) for x in parts):
            sel = []
            for x in parts:
                x = "".join(chr(ord(c) - 0xFEE0) if "１" <= c <= "９" else c for c in x)
                o = pick(int(x) - 1) if x.isdigit() else None
                if o:
                    sel.append(o)
            if len(sel) == len(parts):
                return {"multi": sel}
        # 文字匹配：用户直接回了名字（应用名 / 路径 / 选项标签）
        low = t.lower()
        for idx, o in enumerate(opts):
            lab = str(o.get("label") or "")
            val = str(o.get("value") or "")
            for cand in (val, lab, str(o.get("app") or "")):
                cl = cand.lower()
                if cl and (low == cl or (len(low) >= 2 and (low in cl or cl in low))):
                    return dict(o)
            # 只要「1」出现在「选项1」这类标签里也认
        m2 = re.search(r"\b([1-9])\b", t)
        if m2:
            return pick(int(m2.group(1)) - 1)
        return None

    def _pending_matches_turn(self, sid: Optional[str], text: str, tool: Optional[str] = None) -> bool:
        """本轮的这句话是否正在「接上」挂着的待澄清问题（它是接上一轮问题的回答，而不是新话题）。
        用于：回答选项时不再被重新当成新话题去匹配/学习别的技能、也不被别的待澄清问题顶掉。"""
        if not text or not isinstance(self.pending, dict):
            return False
        p = self.pending.get("pending")
        if not isinstance(p, dict) or p.get("_dead"):
            return False
        if sid and p.get("session_id") and p.get("session_id") != sid:
            return False
        ask_turn = p.get("_ask_turn")
        if ask_turn is not None and (self._turn - int(ask_turn) > 1 or int(self._turn) in self._matched_turns):
            return False   # 已经过了「紧接着的那一句」
        if tool:
            return tool == p.get("bind_tool")
        return self._is_answer_to_pending(text)

    def handle_clarify_reply(self, sid: str, text: str, preset_override: Optional[Dict[str, Any]] = None):
        """若该会话有待澄清问题：解析用户回复 → 返回 (action, payload, tool_name, args) 或 None（表示这句话是新话题）。
        action ∈ {"execute", "multi", "switch_url", "cancel", "free", "explain"}。"""
        p = self.get_pending(sid)
        if not p:
            return None
        # 标记：本轮的这句话正在尝试接上这个待澄清问题（本进程内若最终没用上，由 loop 在 handle 结束时作废）
        try:
            self._matched_turns.add(self._turn)
        except Exception:
            self._matched_turns = {self._turn}
        t = (text or "").strip()
        # 带明显意图的完整新句子（不是数字/序数/短选项名）→ 视为用户换话题，清掉待澄清继续正常处理
        kind_b = p.get("bind_kind")
        # 先取本轮生效的上下文（_pending_ctx 可能因别的调用被重置，以持久化的 pending.ctx 为准）
        ctxa = dict(self.pending.get("ctx") or {}) or dict(self._pending_ctx or {})
        if p.get("id") == "math_clarify" and re.fullmatch(r"[0-9(][0-9+\-*/%().^×÷\s]*", t) and re.search(r"\d", t):
            # 计算题补全：用户只回了一个数或算式片段（如「100」「+5」），不是新话题
            looks_new = False
        else:
            looks_new = (len(t) > 6 and not re.fullmatch(r"第?\s*[0-9１-９一二两三四五六七八九十]+.*", t)
                         and any(k in t for k in ("是什么", "什么是", "怎么", "多少", "天气", "算一下", "计算", "打开", "写个", "帮我查")))
        if looks_new:
            self.clear_pending(sid)
            return None
        if preset_override:
            p = dict(p)
            p["preset"] = {**(p.get("preset") or {}), **preset_override}
        ch = self.resolve_choice(p, t)
        if p.get("id") == "url_confirm" and ch is None:
            # 用户没选序号，而是直接补了一个完整网址/域名
            if any(k in t.lower() for k in ("不是", "换", "别的", "改成", "改为", "不对")):
                ch = {"label": "换个网址", "value": "__open_url__"}
            else:
                u = self._extract_url(t)
                if u:
                    ch = {"label": u, "value": "__yes__", "url": u}
        if ch is None and p.get("bind_kind") == "expr" and p.get("mode") == "fill":
            # 残缺算式：用户回的数/片段直接当作补充内容，按补充处理
            if re.search(r"\d", t) and len(t) <= 40 and re.fullmatch(r"[0-9+\-*/%().^×÷+加\-减*乘/除\s]+", t):
                ch = {"label": "补充的算式", "value": "__free__"}
        if ch is None:
            # 短句但不是选项：也当作用户新说法，清掉澄清后走正常流程（如直接说应用名「Safari」）
            self.clear_pending(sid)
            return None
        if ch.get("cancel"):
            self.clear_pending(sid)
            return ("cancel", p, None, None)
        if ch.get("value") == "__choices__" and p.get("bind_kind") == "app_choices":
            # 用户选了「还有别的候选」：不离开待澄清，直接把下一批候选列出来继续让用户选
            pre = p.get("preset") or {}
            qq = str(pre.get("query") or "")
            more = (ctxa.get("app_more") or {}).get(qq) or pre.get("more") or []
            tool_c = p.get("bind_tool")
            if more:
                opts = [{"label": "%s（%s）" % (c["name"], c["path"]), "value": c["name"], "hint": c["path"],
                         "app": c["name"]} for c in more]
                opts.append({"label": "取消", "value": "__cancel__"})
                self._pending_ctx = dict(ctxa)
                nxt = self._ask(sid, {
                    "id": "app_candidates", "kind": "choice", "bind_tool": tool_c, "bind_kind": "app_choices",
                    "question": "「%s」另外还有这些相近的应用，你要打开哪一个？" % qq,
                    "reason": "按名称相近程度列出的第 2 批候选（都已实时确认本机存在）。",
                    "options": opts,
                })
                return ("reask", p, tool_c, nxt["text"])
            self.clear_pending(sid)
            return ("free", p, tool_c, "没有更多候选")
        if ch.get("multi"):
            if p.get("bind_kind") == "app":
                # 一次选多个应用：至少要有「多个应用」这个技能才能逐个打开，否则按第一个来
                tk = p.get("bind_tool")
                if tk != "skill_open_app_multi" and self.skills.get("skill_open_app_multi"):
                    tk = "skill_open_app_multi"
                self.clear_pending(sid)
                return ("multi", p, tk, ch["multi"])
            self.clear_pending(sid)
            return ("multi", p, p.get("bind_tool"), ch["multi"])
        tool = p.get("bind_tool")
        val = ch.get("value")
        if p.get("id") == "url_confirm":
            if val == "__open_url__":
                self.clear_pending(sid)
                return ("switch_url", p, tool, None)
            url = ch.get("url") or val
            self.clear_pending(sid)
            return ("execute", p, tool, {"url": url})
        if val == "__cancel__":
            self.clear_pending(sid)
            return ("cancel", p, None, None)
        if p.get("bind_kind") == "expr" and p.get("mode") == "fill":
            # 计算题信息不全：把用户补充的数拼回原算式，再真实求值（先拼再清 pending）
            try:
                follow = self._merge_math_fill(p, ch, t)
            except MathClarify as mc:
                # 比如只回了一个数字「2」：不拿单个数字当结果，重新列选项问清楚（保留 bind/mode，方便下一条继续补充）
                self._pending_ctx = dict(ctxa)
                np_ = self._ask(sid, {
                    "id": "math_clarify", "kind": "choice", "bind_tool": tool, "bind_kind": "expr",
                    "question": mc.question, "reason": mc.reason or "还缺算式信息。",
                    "options": mc.options, "mode": "fill", "preset": dict(p.get("preset") or {}),
                    "text": mc.question,
                })
                return ("reask", np_, tool, np_["text"])
            self.clear_pending(sid)
            if follow is None:
                return ("free", p, tool, val)
            return ("execute", p, tool, {"expr": follow})
        if val == "__explain__":
            self.clear_pending(sid)
            return ("explain", p, tool, ch)
        if val in ("__none__", "__free__", "__other__", "__open_url__") or (
                p.get("bind_kind") == "city" and p.get("allow_none")):
            # 用户选了「都不是 / 我自己说」：如果这句话里已经带了一个新的明确参数就用它，否则追问一句
            new_val = self._extract_after_choice(p, t)
            self.clear_pending(sid)
            bk = "app" if p.get("bind_kind") == "app_choices" else p.get("bind_kind")
            if new_val:
                if bk == "app":
                    return ("execute", p, tool, {"app": new_val})
                if bk == "city":
                    return ("execute", p, tool, {"city": new_val, "_city_note": "", "_metric": ctxa.get("metric") or "天气"})
                return ("execute", p, tool, {"value": new_val})
            return ("free", p, tool, val if val not in ("__none__", "__other__") else "__free__")
        if p.get("bind_kind") == "app":
            res = ("execute", p, tool, {"app": ch.get("app") or val})
        elif p.get("bind_kind") == "app_choices":
            res = ("execute", p, tool, {"query": _clean_app_query(str(ch.get("app") or val)), "round": 0})
        elif p.get("bind_kind") == "file":
            res = ("execute", p, tool, {"query": ch.get("path") or val})
        elif p.get("bind_kind") == "count":
            res = ("execute", p, tool, {"path": val, "kind": ctxa.get("count_kind") or "files"})
        elif p.get("bind_kind") == "city":
            res = ("execute", p, tool, {"city": val, "_city_note": "", "_metric": ctxa.get("metric") or "天气"})
        elif p.get("bind_kind") == "topic":
            res = ("execute", p, tool, {"topic": val})
        else:
            res = ("execute", p, tool, {"value": val})
        self.clear_pending(sid)
        return res

    def _merge_math_fill(self, p: Dict[str, Any], ch: Dict[str, Any], reply: str) -> Optional[str]:
        """计算澄清后的续算：返回可求值的新算式文本；无法合并返回 None。
        - 「算一下 12+」→ 用户回「100」→ 「12+100」
        - 示例选项「1+2+3+...+100 的和」→ 直接算示例
        - 省略号选项 __series__ → 按首项/次项/末项补全为等差数列
        - __snap__ → 按公差取能落到的最大末项"""
        ctxa = dict(self.pending.get("ctx") or {}) or dict(self._pending_ctx or {})
        old = str(ctxa.get("expr_text") or "")
        val = str(ch.get("value") or "")
        if p.get("id") == "math_clarify" and val != "__free__":
            # 用户选了某个示例/补全选项（__snap__/__series__）：value 本身就是一段算式文本
            return val
        if val in ("__series__", "__snap__"):
            m = re.search(r"(\d+(?:\.\d+)?)\s*\+\s*(\d+(?:\.\d+)?)\s*\+\s*(?:(\d+(?:\.\d+)?)\s*\+)?\s*(?:\.{2,3}|…+)\s*\+?\s*(\d+(?:\.\d+)?)", old)
            if not m:
                return None
            a, b, c, last = (float(x) if x else None for x in m.groups())
            step = b - a
            if step == 0:
                return None
            if c is None:
                c = a + 2 * step
            if val == "__series__":
                if abs((c - b) - step) > 1e-9:
                    return None
                n = (last - a) / step + 1
                if abs(n - round(n)) > 1e-6 or n <= 0:
                    return None
                return "%s+%s+%s+...+%s" % (_fmtnum(a), _fmtnum(b), _fmtnum(c), _fmtnum(last))
            k = int((last - a) / step)
            new_last = a + k * step
            return "%s+%s+%s+...+%s" % (_fmtnum(a), _fmtnum(b), _fmtnum(c), _fmtnum(new_last))
        r = (reply or "").strip()
        ops = ("+", "-", "*", "/", "%", "**", "×", "÷", "加", "减", "乘", "除")
        # 用户只回了数字 / 一个算式片段：拼到原来的残缺算式后面
        if old and old.rstrip()[-1:] in ("+", "-", "*", "/", "%") or re.search(r"(?:加|减|乘|除)$", old):
            tail = re.sub(r"^(?:等于|是|=|结果|那)?\s*", "", r)
            tail = re.sub(r"(?:吧|呢|啊|呀|。|！|!|？|\?)$", "", tail).strip()
            if re.fullmatch(r"[0-9(][0-9+\-*/%().^×÷\s]*", tail) and re.search(r"\d", tail):
                return old.rstrip() + tail
        # 用户回复的就是一个完整算式
        if re.search(r"\d", r) and any(op in r for op in ops):
            return r
        if re.fullmatch(r"-?\d+(?:\.\d+)?", r):
            # 单个数字不算完整算式（例如用户只回了选项里的 2）：不拿它当结果，交给外层追问
            raise MathClarify("「%s」只是一个数，还不是一道算式。你想用它算什么？可以连名字一起告诉我，或从下面选一个：" % r, [
                {"label": "直接回复算式，例如 12+3、100-1", "value": "__free__"},
                {"label": "示例：1+2+3+...+100 的和", "value": "1+2+3+...+100"},
                {"label": "取消", "value": "__cancel__"},
            ], "单个数字不构成算式。")
        return None

    def _extract_after_choice(self, p: Dict[str, Any], text: str) -> Optional[str]:
        """用户在「都不是」后面补了一句名字：如「Safari」「我要打开 Safari」「打开 Muse」"""
        if p.get("bind_kind") == "app":
            q = _clean_app_query(text)
            if find_app(q):
                return q
            cands, _ = _app_candidates(q, limit=3)
            if cands:
                return cands[0]["name"]
        if p.get("bind_kind") == "city":
            city, _n, unresolved = self._resolve_city(text, clarify=True)
            if city and not unresolved:
                return city
        return None

    def _save_pending(self):
        try:
            tmp = PENDING_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.pending, f, ensure_ascii=False, indent=2)
            os.replace(tmp, PENDING_FILE)
        except Exception:
            pass


def public_pending(p: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not p:
        return None
    return {k: v for k, v in p.items() if k not in ("at", "_asked_t2", "_turn_at", "_dead", "_dead_if_unused", "_ask_turn")}


def format_clarify(p: Dict[str, Any]) -> str:
    lines = ["【需要你确认一下】", str(p.get("question") or "")]
    if p.get("reason"):
        lines.append("· " + str(p["reason"]))
    opts = p.get("options") or []
    if opts:
        lines.append("可选：")
        for i, o in enumerate(opts, 1):
            hint = str(o.get("hint") or "")
            lines.append("  %d. %s%s" % (i, o.get("label"), ("  —— " + hint) if hint else ""))
    if p.get("allow_none"):
        lines.append("· 上面没有你要的？直接回复序号或名字，也可以选「其他」后把名字告诉我。")
    lines.append("· 回复序号（如 1）或名字即可继续；回复「取消」放弃本次操作。")
    return "\n".join(lines)


def _app_candidates(query: str, limit: int = 5) -> Tuple[List[Dict[str, Any]], str]:
    """应用名不精确命中时，找出本机相近应用：包含关系 / 别名包含 / 字符重叠。返回 (候选列表, 原因)。"""
    q = _clean_app_query(query)
    if not q:
        return [], "empty"
    ql = q.lower()
    apps = _scan_apps()
    scored: List[Tuple[float, Dict[str, Any], str]] = []
    exact_scored: List[Tuple[float, Dict[str, Any], str]] = []
    for app in apps:
        # 名称完全一致（不区分大小写）的优先：如「Safari」不该被「App for LinkedIn」的包含关系挤到前面
        if ql == app["name"].lower() or any(ql == al.lower() for al in app["aliases"]):
            exact_scored.append((1000.0, app, "名称完全一致"))
            continue
        best = 0.0
        why = ""
        for al in app["aliases"]:
            a = al.lower()
            if not a:
                continue
            if ql in a or a in ql:
                sc = 60 + (20 if a.startswith(ql) else 0) + min(len(a), 10)
                if sc > best:
                    best, why = sc, "名称相近"
            elif len(ql) >= 2 and _alias_in_text(al, ql):
                best = max(best, 50.0)
                why = why or "名称相近"
        if best > 0:
            scored.append((best, app, why))
    if exact_scored:
        scored = exact_scored + scored
    if not scored:
        return [], "none"
    scored.sort(key=lambda x: (-x[0], len(x[1]["path"])))
    # 只要分数相差不大（同属一个簇），就全部作为候选；避免「豆包」→ 豆包 + 豆包输入法 只选一个时硬猜
    top = scored[0][0]
    pool = [x for x in scored if x[0] >= top - 25.0][:limit]
    out = [a for _, a, _ in pool]
    reason = "名称相近"
    return out, reason


def _fuzzy_apps(query: str, limit: int = 4) -> Tuple[List[Dict[str, Any]], str]:
    """完全找不到包含关系时，用字符二元组/有序包含做模糊匹配（如「微信读书」→ 微信）。"""
    q = _clean_app_query(query)
    if len(q) < 2:
        return [], "none"
    apps = _scan_apps()
    scored = []
    for app in apps:
        best = 0.0
        for al in app["aliases"]:
            al = al.lower()
            if not al:
                continue
            common = len(set(q) & set(al))
            ratio = common / max(1, len(set(q)))
            if ratio >= 0.5 or q in al or al in q:
                best = max(best, ratio * 40)
        if best > 0:
            scored.append((best, app))
    scored.sort(key=lambda x: -x[0])
    return [a for _, a in scored[:limit]], "fuzzy" if scored else "none"
