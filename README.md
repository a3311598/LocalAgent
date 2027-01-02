# LocalAgent

**本地完全免费的开源智能体 · 最小 LLM · 零 API Key**

LocalAgent 是完全独立、纯本地运行的开源 Agent：自带从零训练的**最小专用 LLM**（0.41 MB，纯 NumPy 手写前向/反向传播与 Adam，无需 GPU、无预训练权重、无外部 API），配套全新开发的 Agent 运行时。Web GUI、CLI 与 HTTP/SSE 共享同一本地运行时，可现场学习新技能，也能调度本机其它智能体。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](docs/INSTALL.md)
[![Local · Free](https://img.shields.io/badge/Local-100%25%20Free-green.svg)](#快速开始)

## 核心特点

- **最小 LLM**：`1616 → 64 → 32 → 3` 三头小网络，权重 0.41 MB，CPU 约 5 秒从零训练，验证集三头同时正确 79.7%。
- **本地完全免费**：不调用任何付费 API，不依赖 Ollama 或任何本地/云端大模型，无账号、无遥测，仅绑定 `127.0.0.1`。
- **会话上下文与反幻觉**：代词按上文解析（「它」→ 上轮实体）、刚生成的产物可续聊（「好了没有 / 打开一下游戏」）、答不准就如实承认并给路径，不编造、不答非所问。
- **本地开发（纯代码 RSI）**：对话即可开发本地程序——网页小游戏（贪吃蛇 / 打砖块 / 躲避 / 射击 + **任意玩法机制组合**：说出玩法名，它先定义「是什么、机制怎么定」，本地学不到再联网学，组合规则脚本、模拟验证后生成）、多文件网站、GUI 桌面工具（tkinter）、Chrome MV3 插件、脚本。纯代码 + 静态校验（不执行生成代码、不借助任何本地模型 / API / 其它智能体），产物经审批写入并可直接打开；学到的定义沉淀复用，机制映射不出时诚实拒绝、不冒名顶替。
- **纯代码 RSI**：自合成产物规则、自生成需求澄清、自改进训练超参，全程离线，不调用其它智能体或任何 API，不动本地模型资源。
- **调度本机智能体**：按应用粒度发现，唤起与执行分开，支持 CLI / AX 执行、审批与自动审批。
- **三栏界面**：左 / 中 / 右各自独立滚动，中英文切换、浅色 / 深色主题，16 项设置全部真实生效。

## 快速开始

macOS（系统 Python 自带 NumPy，零安装）：

```bash
./run.command
```

首次启动会自动从零训练最小 LLM（约 3~5 秒），然后打开 `http://127.0.0.1:8765`。终端客户端：`/usr/bin/python3 cli.py`。

Windows / Linux、后台常驻与故障排查见 [部署与安装](docs/INSTALL.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [部署与安装](docs/INSTALL.md) | 环境要求、macOS / Windows / Linux、常驻运行、环境变量、排查 |
| [操作说明](docs/USAGE.md) | 界面、设置、示例指令、现场学习、调用本机 Agent |
| [架构与原理](docs/ARCHITECTURE.md) | 最小 LLM 规格、运行时架构、自进化机制、Agent 发现规则 |
| [HTTP API](docs/API.md) | 全部接口清单 |
| [安全边界与已知限制](docs/SECURITY.md) | 安全边界、已知限制、系统健康体检说明 |

## 重新训练模型

```bash
/usr/bin/python3 train/run_train.py
```

产出 `model/weights.npz`（0.41 MB）、`model/vocab.json`、`model/metrics.json`。全流程不使用外部数据集、预训练权重或第三方 ML 框架。

## 协议

[MIT](LICENSE) · 本地完全免费的开源智能体
