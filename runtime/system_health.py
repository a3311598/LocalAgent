"""本机系统健康体检（纯只读采集，不修改任何配置、不调用本地模型接口）。

采集通道优先使用内核接口 / 系统只读工具：
- CPU 占用：ctypes 调用 mach_host_self + host_statistics64（两次采样计算真实占用率）
- 负载均值：os.getloadavg()
- 内存压力：memory_pressure + vm_stat
- Swap：sysctl vm.swapusage
- 磁盘：shutil.disk_usage
- 电池：pmset -g batt（只读）
- 网络：公开端点 HTTPS 可达性延迟
- 端口监听：纯 TCP connect 探测（只判断端口是否监听，不发送任何模型请求）
"""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.request
from typing import Any, Dict


def _run(cmd, timeout=4):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout, check=False)
        return p.stdout.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _cpu_usage(interval: float = 0.4) -> Dict[str, Any]:
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

    class HostCpuLoadInfo(ctypes.Structure):
        _fields_ = [("cpu_ticks", ctypes.c_uint32 * 4)]

    def sample():
        info = HostCpuLoadInfo()
        cnt = ctypes.c_uint32(4)
        kr = libc.host_statistics64(libc.mach_host_self(), 3, ctypes.byref(info), ctypes.byref(cnt))
        return list(info.cpu_ticks) if kr == 0 else None

    t1 = sample()
    time.sleep(interval)
    t2 = sample()
    res: Dict[str, Any] = {"cores": os.cpu_count() or 1}
    try:
        res["loadavg"] = [round(x, 2) for x in os.getloadavg()]
    except Exception:
        res["loadavg"] = []
    if t1 and t2:
        d = [max(0, b - a) for a, b in zip(t1, t2)]
        tot = sum(d)
        if tot > 0:
            # mach tick 顺序：user, system, idle, nice
            idle = (d[2] + d[3]) / tot
            res["usage_pct"] = round((1 - idle) * 100, 1)
            res["user_pct"] = round((d[0] + d[3]) / tot * 100, 1)
            res["sys_pct"] = round(d[1] / tot * 100, 1)
    return res


def _memory() -> Dict[str, Any]:
    out = _run(["vm_stat"])
    page_size = 16384
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        page_size = int(m.group(1))
    pages = {}
    for line in out.splitlines():
        mm = re.match(r"Pages ([^:]+):\s+(\d+)", line)
        if mm:
            pages[mm.group(1).strip()] = int(mm.group(2))
    gib = page_size / (1024 ** 3)
    free = (pages.get("free", 0) + pages.get("speculative", 0)) * gib
    used = (pages.get("active", 0) + pages.get("wired down", 0) +
            pages.get("occupied by compressor", 0)) * gib
    pressure_txt = _run(["memory_pressure"])
    mp = re.search(r"free percentage:\s*(\d+)%", pressure_txt)
    return {
        "free_gib": round(free, 2),
        "used_gib": round(used, 2),
        "free_pct_pressure": int(mp.group(1)) if mp else None,
        "swap": _run(["sysctl", "vm.swapusage"]),
    }


def _top_processes() -> list:
    out = _run(["ps", "-Ao", "pid,pcpu,pmem,rss,comm", "-r"], timeout=3)
    if not out:
        return []
    rows = []
    for line in out.splitlines()[1:8]:
        parts = line.strip().split(None, 4)
        if len(parts) == 5:
            try:
                rows.append({"pid": int(parts[0]), "cpu_pct": float(parts[1]),
                             "mem_pct": float(parts[2]), "rss_mb": round(float(parts[3]) / 1024, 1),
                             "name": os.path.basename(parts[4])[:32]})
            except ValueError:
                continue
    return rows


def _battery() -> str:
    out = _run(["pmset", "-g", "batt"])
    for line in out.splitlines():
        if "%" in line:
            return line.split("\t")[-1].strip()
    return "未检测到电池（台式机或未供电信息）"


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.3) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


def collect(rt_info: Dict[str, Any], learned_skills: int = 0) -> Dict[str, Any]:
    t0 = time.time()
    cpu = _cpu_usage(0.3)
    mem = _memory()
    du = shutil.disk_usage("/")
    disk_free_pct = round(du.free / du.total * 100, 1)
    disk_free_gib = round(du.free / (1024 ** 3), 1)

    net_ok, net_ms = False, 0.0
    for probe_url in (
        "https://api.open-meteo.com/v1/forecast?latitude=39.9&longitude=116.4&current=temperature_2m",
        "https://open.er-api.com/v6/latest/USD",
    ):
        try:
            tn = time.time()
            req = urllib.request.Request(probe_url, headers={"User-Agent": "LocalAgent-HealthCheck/1.0"})
            urllib.request.urlopen(req, timeout=8).read(64)
            net_ok, net_ms = True, round((time.time() - tn) * 1000, 0)
            break
        except Exception:
            continue

    # 仅探测端口是否监听，绝不调用 Ollama / OpenClaw 的推理或管理 API
    ports = {
        "LocalAgent(8765)": _port_open(8765),
        "Ollama 端口(11434，仅探测监听)": _port_open(11434),
        "OpenClaw 端口(18789，仅探测监听)": _port_open(18789),
    }
    tops = _top_processes()
    battery = _battery()

    swap_used_gib = 0.0
    sm = re.search(r"used\s*=\s*([\d.]+)M", mem.get("swap", ""))
    if sm:
        swap_used_gib = round(float(sm.group(1)) / 1024, 1)

    # 评分与问题项
    score = 100
    issues = []
    usage = cpu.get("usage_pct")
    la = cpu.get("loadavg") or [0, 0, 0]
    load_ratio = la[0] / max(1, cpu.get("cores", 1))
    if usage is not None and usage >= 85:
        score -= 20; issues.append("CPU 当前占用偏高（%.1f%%），可检查高负载进程" % usage)
    elif load_ratio >= 1.5:
        score -= 12; issues.append("1 分钟平均负载 %.2f（%.1f 倍核心数）偏高" % (la[0], load_ratio))
    mp_free = mem.get("free_pct_pressure")
    if mp_free is not None and mp_free < 15:
        score -= 25; issues.append("内存压力较高（系统可用内存仅 %d%%）" % mp_free)
    elif mp_free is not None and mp_free < 25:
        score -= 12; issues.append("内存余量偏紧（系统可用 %d%%）" % mp_free)
    if swap_used_gib >= 8:
        score -= 8 if swap_used_gib < 20 else 14
        issues.append("Swap 交换分区已用 %.1f GB，长期高占用说明曾/正有内存压力，重启可释放" % swap_used_gib)
    if disk_free_pct < 10:
        score -= 25; issues.append("系统盘剩余空间不足 10%%（仅 %.1f GB）" % disk_free_gib)
    elif disk_free_pct < 20:
        score -= 10; issues.append("系统盘剩余空间偏少（%.1f GB / %.1f%%）" % (disk_free_gib, disk_free_pct))
    if not net_ok:
        score -= 15; issues.append("外网 HTTPS 探测未通，联网查询类技能将不可用")
    score = max(0, min(100, score))
    grade = "健康（优）" if score >= 85 else ("良好（注意个别项）" if score >= 70 else "需关注")

    lines = [
        "系统体检结论：%s（%d / 100 分）" % (grade, score),
        "· CPU：占用 %s%%（用户 %s%% / 内核 %s%%），%d 核，1/5/15 分钟负载 %s" % (
            cpu.get("usage_pct", "?"), cpu.get("user_pct", "?"), cpu.get("sys_pct", "?"),
            cpu.get("cores", 1), "/".join(str(x) for x in la) or "未知"),
        "· 内存：活跃+常驻约 %.1f GiB，空闲约 %.2f GiB，系统可用压力口径 %s%%；Swap 已用 %.1f GB" % (
            mem["used_gib"], mem["free_gib"], mp_free if mp_free is not None else "?", swap_used_gib),
        "· 磁盘：系统盘可用 %.1f GB（%.1f%%）" % (disk_free_gib, disk_free_pct),
        "· 电池：%s" % battery,
        "· 网络：%s（探测延迟 %s ms）" % ("外网可达" if net_ok else "外网不可达", int(net_ms) if net_ok else "-"),
        "· 端口监听（未发送任何模型请求）：" + "，".join(
            "%s=%s" % (k, "监听中" if v else "未监听") for k, v in ports.items()),
        "· LocalAgent 自身：工具 %d 个（其中已学技能 %d 个），登记 Agent %d 个，权重 %.2f MB" % (
            rt_info.get("tools_count", 0), learned_skills, rt_info.get("agents_count", 0),
            (rt_info.get("weights_bytes") or rt_info.get("model", {}).get("weights_bytes", 0)) / 1e6),
    ]
    if tops:
        lines.append("· CPU 占用 Top 进程：" + "，".join("%s(%.1f%%)" % (t["name"], t["cpu_pct"]) for t in tops[:5]))
    lines.append("需要关注的问题：" + ("；".join(issues) if issues else "未发现明显瓶颈或风险项。"))
    lines.append("（说明：体检数据来自只读系统接口，仅探测端口是否监听，未调用 Ollama 或其它本地模型的任何接口。）")

    return {
        "score": score, "grade": grade, "cpu": cpu, "memory": mem,
        "disk_free_gib": disk_free_gib, "disk_free_pct": disk_free_pct,
        "battery": battery, "network_ok": net_ok, "network_ms": net_ms,
        "ports": ports, "top_cpu": tops, "issues": issues,
        "text": "\n".join(lines),
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }
