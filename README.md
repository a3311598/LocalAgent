# LocalAgent · 本地自训练模型 + 全新 Agent 运行时

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](docs/INSTALL.md)

**文档导航**：[部署与安装指南](docs/INSTALL.md) · [操作说明](docs/USAGE.md) · [HTTP API](#http-api) · [已知限制](#已知限制如实说明)

**结论先行**：这是一个完全独立、纯本地运行的 Agent 系统。模型**从零训练**（纯 NumPy 手写前向/反向传播与 Adam，权重 0.41 MB），Agent 运行时**全新开发**，不调用任何外部 API，也不依赖本机已有的 Ollama、OpenClaw 或 WorkBuddy 模型。采用**单一本地运行时统一持有会话、模型、工具、审批与任务，Web GUI 与 CLI 共享同一状态**的架构。

## 实测能力

| 能力 | 状态 | 说明 |
|---|---|---|
| 对话 | ✅ | 问候/身份/能力/感谢/告别/帮助/闲聊，由自训练模型的 template 头选模板 |
| 工具调用 | ✅ | 时间、算术、列目录、读文件、系统信息、回显 |
| 本机 Agent 管理 | ✅ | 按应用粒度规则扫描（含独立的 WorkBuddy AI、Claude）、启停、**唤起与执行分离** |
| 审批机制 | ✅ | 运行时级审批队列，Web/CLI 均可批准或拒绝；批准后**后台异步执行**并自动回传结果，支持左侧设置自动审批 |
| 多界面共享 | ✅ | Web GUI、CLI、HTTP/SSE API 连接同一运行时 |
| 会话管理 | ✅ | 删除会话（列表 × 按钮或 `DELETE /v1/sessions/{id}`）、清空当前上下文、压缩上下文（抽取式归纳为一条摘要，原始消息归档到本地） |
| 知识问答 | ✅ | 本地优先 → 联网检索，输出归纳后的「最佳结果摘要 + 来源」，不再堆原始链接列表；结果持久化缓存 |
| 本机文件查找 | ✅ | 「帮我找一下 README.md 文件」现场学会 `skill_find_file` 只读查找动作，返回最佳匹配路径与信息（免审批、不修改文件） |
| 计算 / 桌面统计 | ✅ | `skill_math_expr`（任意算式、中文运算词、等差数列省略号求和、接着上一轮结果续算「再乘以2」）、`skill_count_dir`（「我桌面有多少个文件？」只读统计文件/文件夹数量与前 10 项） |
| 开放域问答 | ✅ | `skill_kb_qa`（「汕头美食有哪些」「红烧肉的做法」「Python怎么读」）本地资料优先 → 联网检索，归纳为摘要 + 要点 + 来源并写入本地知识缓存；`skill_web_explain`（「为什么天空是蓝色的」） |
| 不清楚就问 · 列前 N 项让你选 | ✅ | 信息不全 / 有歧义时不替你猜：如「广东天气怎么样」列出前 5 个城市让你回序号或名字；「算一下 12+」问后面的数；「那 1+3+...+100 呢」提醒末项与规律对不上并给出可落到的最大项；「打开 Calc」列出最相近的前 5 个本机应用（还有下一批候选）；不存在的应用列出本机应用与「其他」；「帮我算一下」列示例算式；回复「1」「1和3」「都要」「取消」「我也不确定」都有对应处理 |
| 多应用一起打开 | ✅ | 「打开 Safari 和 备忘录」现场学会 `skill_open_app_multi`，整批先校验都存在再逐个打开（走审批） |

## 快速开始

macOS（系统 Python 3.9 自带 NumPy，零安装）：
```bash
cd "LocalAgent"
./run.command
```
或手动启动（首次运行会自动从零训练初始模型，约 3~5 秒）：
```bash
/usr/bin/python3 -m runtime.server
# 浏览器打开 http://127.0.0.1:8765
```

终端客户端（运行时启动后另开一个终端）：
```bash
/usr/bin/python3 cli.py
```

Windows（需 Python 3.9+ 与 NumPy）：
```bash
pip install numpy
run.bat
```

重复双击 `run.command` / `run.bat` 不会报错：若 8765 已有 LocalAgent 在运行，会直接复用并打开浏览器；若端口被其他程序占用，会给出提示，此时可设置环境变量 `LOCALAGENT_PORT` 换端口启动（例如 `LOCALAGENT_PORT=8799 ./run.command`）。想让双击脚本自行启动唯一实例时，先停掉已有服务：`lsof -tiTCP:8765 -sTCP:LISTEN | xargs kill`。

端到端冒烟测试：
```bash
/usr/bin/python3 tests/smoke.py
```

> 完整的环境要求、Linux / 源码部署、后台常驻、环境变量、目录结构与故障排查见 [docs/INSTALL.md](docs/INSTALL.md)；日常操作步骤与示例指令见 [docs/USAGE.md](docs/USAGE.md)。

## 重新训练模型

```bash
/usr/bin/python3 train/run_train.py
```

产出：
- `model/weights.npz` — 网络权重（0.41 MB）
- `model/vocab.json` — 自建词表（336 词）
- `model/metrics.json` — 训练曲线与验证集评估

训练全流程不使用任何外部数据集、预训练权重或第三方 ML 框架：`train/corpus.py` 用人工编写的句式模板合成 2633 条中英文语料，`train/tokenizer.py` 实现词元词袋 + 字符 unigram/bigram 哈希特征，`train/model.py` 手写 MLP 前向、反向传播、Adam 与梯度裁剪。

### 模型规格与真实评估

| 项 | 值 |
|---|---|
| 结构 | `1616 -> 64(tanh) -> 32(tanh) -> 3 分类头` |
| 输出头 | `intent`(4 类) / `tool`(12 类) / `template`(9 类) |
| 训练 | 2106 条 / 验证 527 条（按基础句式分组，同句式变体不跨集） |
| 验证集准确率 | intent 84.1% · tool 75.1% · template 79.9% · 三头同时正确 **79.7%** |
| 训练耗时 | 约 5 秒（10 核 CPU） |

> 如实说明：这是**专用小模型**，不是通用大语言模型。它负责意图、工具和回复模板决策；槽位抽取与回复文本由运行时确定性生成。模型置信度低于 0.55 时启用轻量关键词兜底，并在响应里标注 `source: fallback`。

## 界面与设置

Web 界面为三栏布局，**左栏（会话 / Agent 扫描 / 底部设置）、中间对话区、右栏（待审批 / 候选项 / 工具注册表 / 派发日志）各自独立滚动**，外层页面不滚动；设置面板固定在左栏最底部，展开后在面板内部滚动，不会把会话列表顶出视野。

设置项参考本机常见 Agent 运行时（OpenClaw / Hermes / Codex / WorkBuddy）的配置分类，持久化在 `data/settings.json`，Web / CLI / HTTP API 共享，全部真实生效：

| 分组 | 设置项 | 说明 |
|---|---|---|
| 界面与语言 | `language` | `zh` / `en`，一键切换中英文界面（模型与技能回复仍以中文为主） |
| | `theme` | `light` / `dark` 浅色 / 深色主题 |
| | `font_size` | 12~18 px 界面字号 |
| | `show_decision_tags` | 显示 / 隐藏模型决策标签 |
| | `confirm_destructive` | 删除会话 / 清空上下文前是否弹确认 |
| 审批与安全 | `auto_approve` / `auto_approve_tools` / `auto_approve_agents` | 自动审批总开关及作用范围 |
| | `default_timeout` | 默认超时秒数（15~300） |
| 学习与缓存 | `auto_learn_skills` | 现场自动学习新技能 |
| | `web_search_enabled` | 联网检索总开关（关闭时仅本地资料与缓存，离线可用） |
| | `local_first_enabled` | 知识类问题本地资料优先 |
| | `result_cache_enabled` | 结果 TTL 缓存读写（关闭后每次实时查询） |
| Agent 与上下文 | `auto_discover_agents` | 启动时自动扫描本机 Agent |
| | `auto_compact_threshold` | 上下文消息数超过阈值自动压缩（0=关闭） |
| | `max_file_read_chars` | `read_file` 返回字符上限（2000~100000） |

## 架构

```
┌──────────────────────────────────────────────────────────┐
│  Web GUI (ui/index.html)      CLI (cli.py)               │
└───────────────┬──────────────────────────┬───────────────┘
                │ HTTP / SSE               │
┌───────────────▼──────────────────────────▼───────────────┐
│  单一本地运行时  runtime/server.py  (127.0.0.1:8765)     │
│  ├─ AgentLoop        决策 → 槽位 → 审批 → 工具 → 回复     │
│  ├─ InferenceEngine  加载自训练权重 (model/weights.npz)  │
│  ├─ ToolRegistry     12 个初始工具 + 现场学习技能 + 安全校验 │
│  ├─ ApprovalManager  运行时级人工审批队列                 │
│  ├─ SessionStore     本地 JSONL 会话/线程                 │
│  ├─ AgentRegistry    本机 Agent 发现、登记与调用日志        │
│  └─ executor         CLI 子进程 / AX 输入执行 / GUI 唤起  │
└──────────────────────────────────────────────────────────┘
```

## 工具与审批

| 工具 | 作用 | 需审批 |
|---|---|---|
| `get_time` | 当前日期时间 | 否 |
| `calculator` | 安全算术表达式（AST 白名单） | 否 |
| `list_dir` | 列目录（限用户目录或项目目录） | 否 |
| `read_file` | 读文件（≤64KB，限用户目录或项目目录） | 否 |
| `system_info` | 系统与运行时信息 | 否 |
| `system_health` | 只读系统健康体检与 0~100 健康分 | 否 |
| `echo` | 回显 | 否 |
| `discover_agents` | 只读扫描本机 Agent | 否 |
| `list_agents` | 列出已登记 Agent | 否 |
| `enable_agent` / `disable_agent` | 改本运行时登记状态 | **是** |
| `dispatch_agent` | 调用本机 Agent 执行任务并回传输出 | **是** |

## 本机 Agent 发现的安全边界

先界定概念、再按规则扫描（规则实现见 `runtime/agent_rules.py`）。

**智能体定义**（Anthropic《Building effective agents》+ OpenAI《A practical guide to building agents》+ 中国信通院《家庭智能体发展研究报告(2026)》最窄共识）：以模型为推理内核，运行时由模型（而非预写代码）决定下一步动作，通过工具循环调用与结果反馈推进任务直至满足终止条件。聊天机器人、IDE 补全、固定工作流/RPA、普通 CLI 均不算 Agent；MCP / Skills / AGENTS.md 只是接入与能力层，不等于 Agent。

**判定规则**（只读目录名与文件路径，不读内容，按应用粒度登记，不展开子 Agent）：
- R1 任务循环与状态（sessions / checkpoints / goals / cron / state 等）
- R2 模型决策与代理身份（agents / SOUL.md / agent-cli-prompt-vars / agentapi 等）
- R3 工具与动作能力（skills / mcp / extensions / computer-use / ChromeBridge 等）
- R4 记忆与反馈闭环（memories / audit-log / logs 等，加分项）

核心三要素 R1+R2+R3 同时命中才由规则认定为 Agent；GUI 型 Agent 应用（核心循环在应用进程内、本地仅留容器数据）标注为「身份确认」；经核验不构成 Agent 的应用（Trae CN、Roxy Agent、Gemini、Copilot、QClaw 等）逐条给出排除理由。扫描返回 `evaluations` 明细，结果登记到 `data/agents.json`；重新扫描替换旧的自动发现记录，保留手动登记条目。

**调用执行**（`runtime/executor.py`）：
- CLI 型（OpenClaw `openclaw agent --message ... --json`、Hermes `hermes chat -q ... -Q`）：子进程非交互执行，通过 argv 列表传参（无 shell 注入），超时保护，捕获 stdout/stderr 并回传对话；
- AX 型（Muse）：GUI 应用没有 CLI / AppleScript / URL Scheme 任务入口，通过 `runtime/gui_ax.py` 把应用切到前台、点击输入框并粘贴任务文本，OCR 核验文字已落入输入框后点击 `Send`（或回车），再核验右侧对话区出现新消息气泡（未确认送达则报错，绝不假报成功）；随后等待 Muse 顶部 `is working` 与输入态 `•••` 气泡消失，稳定读回左侧助手回复写进对话（Muse 输入框不支持直接 AX `set-value`，返回 `newValue: nil`，故必须前台聚焦粘贴）；不改动应用自身配置；
- 其余 GUI 型（WorkBuddy / WorkBuddy AI / DeepSeek Harness / Antigravity / Claude 桌面版）：无可用 CLI 且 Electron 未向系统辅助功能暴露可写输入框，**仅支持唤起**，不执行 `open --args` 伪造传入任务；
- 关于 Claude 与 WorkBuddy AI：Claude 具备智能体形态（Claude Code / 桌面 Agent 模式，应用内置 `github-mcp-server`、`node-pty` 等执行环境），故从排除名单移除、纳入规则扫描，本机当前未启动登录且无 `claude` CLI，标为「仅可唤起」（若安装 Claude Code CLI 并重新扫描，`claude -p` 自动可用）；`WorkBuddy AI`（`com.workbuddy.workbuddy-ai`，`~/.workbuddy-ai`）与 `WorkBuddy` 是两个独立应用，单独按证据识别，不合并；
- **唤起与执行分开**：左侧每个 Agent 有独立「唤起」按钮，对话框目标栏有「仅唤起窗口」按钮——只打开/置前窗口（或终端），不发送任务文本；「执行」通过对话框输入或 `/run` 接口进行；
- **审批非阻塞与自动审批**：点「批准」后接口立即返回，工具在后台线程执行（多个 Agent 可并行执行），结果通过 SSE 自动写回对话；左侧「设置」面板可开启自动审批（总开关 + 普通工具 / 外部 Agent 调用范围）并配置默认超时（持久化在 `data/settings.json`）；
- 扫描与登记**绝不修改**任何现有 Agent 的配置文件或数据，启停只改本运行时的登记表。

**给其他 GUI 应用配置 AX 执行**：在 `runtime/gui_ax.py` 的 `AX_PROFILES` 增加一条 `{app_id: {"app": "应用名", "window_title": "主窗口标题", "input_label": "输入框 AX 标签"}}`，然后重新扫描。可用下面命令只读查看应用的窗口标题与输入框标签：

```bash
/opt/homebrew/bin/peekaboo window list --app "应用名" --json
/opt/homebrew/bin/peekaboo see --app "应用名" --window-title "主窗口标题" --json --path /tmp/ax.png
```

前提：系统「设置 → 隐私与安全性 → 辅助功能 / 屏幕录制 / 事件合成」已授权 Peekaboo（本机三项均为 Granted），且应用已登录、主窗口存在；调用期间 Muse 会被切到前台接收输入，若其「生成中状态文案 / 输入框占位文案」不同需按实际界面调整 `gui_ax.py`。

**界面交互**：对话框上方的「调用目标」可直接切换 LocalAgent 或任一已扫描 Agent，输入内容即作为任务发送，无需弹窗；点击左侧 Agent 名称可展开其真实可用模型与参数（只读解析自 `~/.openclaw/openclaw.json`、`~/.hermes/config.yaml`、`~/.codex/config.toml` 等，见 `runtime/agent_config.py`），模型与超时设置保存在浏览器本地，调用时通过 `--model` / `-m` 传入。

## HTTP API

| 方法与路径 | 说明 |
|---|---|
| `GET /v1/runtime/info` | 运行时与模型信息 |
| `GET /v1/tools` | 工具清单 |
| `POST /v1/chat` | `{message, session_id}` 对话/工具调用；若该会话有待澄清问题，自动按澄清回复处理（`clarify_reply: true` 亦可显式指定，可带 `preset_override`） |
| `GET /v1/clarify?session_id=` | 查看该会话当前待澄清的问题（无则 `pending: null`） |
| `GET /v1/agents` · `POST /v1/agents/discover` | Agent 列表与发现 |
| `GET /v1/agents/{id}/config` | 只读解析该 Agent 的真实可用模型与可调参数 |
| `POST /v1/agents` · `POST /v1/agents/{id}/toggle` | 手动登记与启停 |
| `POST /v1/agents/{id}/run` | `{task, params, session_id}` 执行任务（可执行型挂起审批或自动审批；仅可唤起型提前拦截提示） |
| `POST /v1/agents/{id}/launch` | 仅唤起窗口/终端（不发送任务，无需审批，结果写入会话） |
| `GET /v1/settings` · `POST /v1/settings` | 读取 / 更新全部 16 项设置（界面与语言、审批与安全、学习与缓存、Agent 与上下文，见「界面与设置」） |
| `GET /v1/approvals` · `POST /v1/approvals/{id}/decide` | 审批列表与非阻塞决定（决定后后台线程执行） |
| `GET /v1/sessions` · `GET /v1/sessions/{id}/messages` | 会话与消息（不存在的会话返回 404） |
| `POST /v1/sessions/{id}/clear` · `POST /v1/sessions/{id}/compress` | 清空当前会话上下文 / 把上下文归纳为一条摘要（原消息归档到 `data/sessions/<id>.archive.json`） |
| `DELETE /v1/sessions/{id}` | 删除会话（含归档文件） |
| `GET /v1/events` | SSE 事件流（message / decision / approval / tool_result / clarify） |

## 已知限制（如实说明）

1. **模型是专用小模型，不支持开放域自由对话或复杂推理**；超出覆盖范围的输入会明确回复"超出覆盖范围"。
2. 模型初始词表由自建语料统计（336 词）；现场学习新技能时会对 `tool` 分类头做在线增量训练与回放防遗忘，若要从根本上扩充基础表达，可在 `train/corpus.py` 增加句式后重训。
3. 服务仅绑定 `127.0.0.1`，不提供鉴权与公网访问；请勿暴露到局域网。
4. Windows 后端已写 `run.bat`，但本机为 macOS，Windows 未实机验证。
5. `npm`/`pip` 等外部生态未接入；如需扩展工具，在 `runtime/tools.py` 注册即可。

## 系统健康体检与纯代码自进化

### 系统健康检查（只读，不调用任何本地模型）
直接说「查一下系统健康状况」「电脑体检一下」即可触发 `system_health`（免审批）：
- CPU 真实占用与负载（ctypes 调 `host_statistics64`）、内存与内存压力（`memory_pressure`/`vm_stat`）、Swap（`sysctl`）、磁盘可用空间、电池（`pmset`）、公开端点网络探测、本机常见端口监听状态（只做 TCP connect 探测，绝不向 Ollama / OpenClaw 发送任何推理或管理请求）以及 LocalAgent 自身指标，最后给出 0~100 健康分与异常项建议。

### 纯代码逻辑自我进化（不使用 Ollama / Hermes 等本地或云端大模型）
**领域不写死**：引擎不再只认「天气 / 空气质量 / 汇率」三个内置接口，而是由「通用安全算子 + 现场发现的资源 + 用户示教」现场合成技能。遇到未学过的新需求时执行同一套闭环：

1. **技能合成（非写死对话分支）**：一条技能 = 一条 JSON 流水线，只由固定白名单算子组成：`http_json`、`pick`、`require`、`map_table`、`classify_num`、`zip_rows`、`map_template`、`join`、`mul`、`render`，桌面动作算子 `resolve_app` / `open_app` / `open_url`（只允许拉起实时扫描到的已安装 `.app`，用 `open` 的 argv 列表启动，无 `exec`/`eval`、不经过 shell；HTTP 读取拦截内网地址防 SSRF），以及通用联网检索算子 `web_search`（只读 GET 公开搜索页并解析标题/摘要/链接；中文长词被搜索引擎错误切词时自动换问法重试并做相关性校验）、`summarize`（纯代码抽取式归纳：按主题/来源权威度给结果与句子打分、去重、过滤影视/百科套话等噪声，输出一句主摘要 + 至多 N 条要点 + 来源，不调用任何大模型）与 `find_file`（只读查找本机文件：项目目录 + 桌面/文稿/下载限量扫描，按文件名精确/前缀/包含/词元/有序子序列打分，项目内文件优先，超时或不足时用 Spotlight `mdfind` 兜底，跳过隐藏目录与密钥类敏感路径）。
2. **验证（反写死）**：预置数据技能用两组不同参数真实调用校验（坐标/汇率必须随参数变化、金额成比例）；应用/网址类校验「两个不同名称解析到两个不同且真实存在的 `.app` / 两个合法 URL」且**不在验证阶段真的启动应用**；联网检索校验两个不同主题都取到真实结果、都归纳出摘要且输出不同（摘要含「来源：」且不含原始「链接：」列表）；文件查找校验两个不同文件名解析到两个不同且真实存在的文件路径，且不存在的文件名不会误命中；示教模板校验示教示例全部复现且未见输入按模板泛化；接口教学校验域名可达性与问法模板结构。
3. **自生成训练数据 + 自建 MLP 在线增量训练**：句式模板 × 槽位（城市/币种/本机应用别名/网址/知识主题/示教示例）自动生成约 240 条样本，另留多个槽位组合的未见句式做泛化验证（避免 3 条留出样本抖动导致误回滚）；`tool` 分类头动态扩神经元，训练集 = 基础语料 + 历史已学技能样本 + `data/replay_extra.json` 回放（防遗忘）。训练前备份 `model/backups/weights_*.npz`，门禁达标才原子替换并热加载，否则自动回滚，指标写入 `model/evolution_log.json`。
4. **双层缓存（重启保留）**：技能定义存 `data/skills/*.json`（重启自动恢复并注册工具；蓝图类技能加载时以最新蓝图定义刷新，不吃旧逻辑）；数据类技能同参数结果 TTL 内复用并标注缓存年龄，结果缓存持久化到 `data/result_cache.json`（重启后 TTL 内仍直接本地命中、不联网），说「刷新」重查；动作类技能（打开应用/网址、查找文件）不缓存结果，每次真实执行（打开应用/网址走审批，查找文件只读免审批）。
5. **基于对话内容学习 + 本地优先，本地走不通才联网**：
   - **对话即训练素材**：每条用户消息记入 `data/dialogue_log.jsonl`；触发学习的原句直接纳入新技能训练样本；模型没认出但关键词命中已学技能的说法记入回放池，下次增量训练时学会该说法。
   - **本地优先**：知识类提问（「人工智能是什么」「介绍一下长城」）先查本地知识缓存（`data/result_cache.json`，24 小时）→ 再只读、限量扫描本地资料（`~/Desktop`、`~/Documents`、`~/Downloads`，可用环境变量 `LOCALAGENT_LOCAL_DIRS=目录1:目录2` 覆盖；只读 ≤512KB 的文本类文件，跳过密钥/令牌等敏感文件名），命中就只回复**最佳匹配**（名称/路径/一句话摘要，最多再列几个相关文件名），不堆全文；本地都没有才联网检索并沉淀为 `skill_web_search` 技能，联网结果同样只给**归纳后的最佳结果摘要**（主摘要 + 至多 2 条要点 + 来源标题与链接）并写入持久化缓存。
   - **对话续问**：「北京呢」「那上海呢」「那量子计算呢」「换成上海」这类短续问沿用上一轮技能只换参数（城市/主题/应用/网址/币种），不会因模型误判而跑偏。
   - **会话上下文管理**：Web 左侧会话列表每项可点 `×` 删除，对话区上方有「压缩上下文 / 清空上下文 / 删除会话」按钮；对话里直接说「压缩上下文」「清空上下文」也会执行。压缩为纯代码抽取式归纳（讨论主题、用过的技能及次数、关键结果首行、最近回答），原始消息归档到 `data/sessions/<id>.archive.json` 不再占用上下文；摘要保留最近用过的技能，压缩后仍支持「北京呢」这类续问。
6. **能现场学会的四类任意领域技能**：
   - **桌面动作（无需教学）**：「打开微信」「启动 Safari」「打开 https://example.com」「打开 baidu.com」。应用清单在运行时扫描 `/Applications`、`~/Applications`、`/System/Applications` 等目录的 `Info.plist` 得到，中英文别名（微信→WeChat、钉钉→DingTalk、飞书→Lark 等）只是别名提示，未安装的应用会明确回复「本机没有找到应用」；动作执行前弹出审批（设置里勾选「普通工具」自动审批可免点击）。
   - **本机文件查找（动作类，匹配最佳动作）**：「帮我找一下 README.md 文件」「run.command 文件在哪」「找一下我的简历文件」→ 现场学会 `skill_find_file`，只读查找并给出**最佳匹配**（文件名、完整路径、大小与修改时间，最多附带 2 个其它相关文件）；找不到时如实回复「没有找到匹配…」并说明已搜索范围，不包装成工具执行失败。查找优先当前项目目录，其次桌面/文稿/下载（或 `LOCALAGENT_LOCAL_DIRS`），Spotlight 兜底。
   - **任意公开 JSON 接口（一句话教学）**：`教学接口「查快递」：问法 查一下{no}的快递、{no}快递到哪了 | 接口 https://api.example.com/track?no={no} | 字段 data.status`。系统据「问法」生成参数抽取模板、据「接口」生成 URL 模板与 HTTP 流水线、据「字段」取值，之后按教过的问法直接提问即可。
   - **任意文本规则（示例示教）**：`学习「欢迎语」：北京 => 北京欢迎你；上海 => 上海欢迎你`。系统归纳「前缀 + 输入 + 后缀」包裹模板（或常量/精确映射），验证能泛化到未见输入；之后说「用欢迎语处理广州」或「欢迎语：广州」即得「广州欢迎你」。
7. **不清楚就问、有选项就列前 N 项（澄清机制，持久化且随会话清理）**：
   - 待澄清问题存在 `data/pending_clarify.json`（20 分钟过期），重启后仍在；`GET /v1/clarify` 可查，Web 右侧「需要你确认」卡片与对话气泡同时显示编号选项，点按钮或直接回序号/名字都行。清空/删除会话会一并清掉待澄清状态。
   - 内置澄清场景：**省级/多义城市**（「广东天气怎么样」→ 列前 5 个城市 + 取消，并说明差异可能很大，不替你猜）；**算式信息不全**（「帮我算一下」列示例算式；「算一下 12+」问后面的数，直接回「100」即算 12+100；只回一个数字会追问它想算什么，不把单个数字当结果；数列末项与规律对不上时给出「按公差算到能落到的最大项」）；**缺目录**（「我电脑里有多少个文件」列桌面/文稿/下载等）；**缺主题**；**应用模糊或不存在**（「打开 Calc」列名称/别名/拼音最相近的前 5 个本机应用 +「还有别的候选（再看 N 个）」+ 取消；「帮我打开陌陌」列出本机应用 + 「其他（换一种说法）」+ 取消；回复里带了「Safari」「打开 Muse」这类新名字会直接用新名字继续）。
   - 回复规则：`1` / `第2个` / `二` / 直接说名字都会选中；`1和3`、`1、3`、`都要` 多选（同一类参数逐个执行并合并结果）；`取消` 放弃；`我也不确定` 返回解释并保留选项；选「其他/都不是」后接着说名字会带着新参数继续。
8. **预置数据技能（示例，不是能力上限）**：城市天气与三天预报（Open-Meteo）、城市空气质量 AQI（Open-Meteo Air Quality）、货币汇率换算（open.er-api.com）；开放域知识走「本地优先 → 联网检索」现场学习。城市参数由地理编码现场解析：支持「广东深圳」这类省市组合词（解析为深圳）、省级说法（广东→按省会广州查询并在回复中标注）、未指定城市时明确标注「默认按北京查询」；识别不到城市会直接追问，绝不静默换成北京。
9. **设置与接口**：左侧底部「设置 → 现场自动学习新技能」（`auto_learn_skills`）控制未命中缓存时是否自动现场学习；`GET /v1/skills` 查看已学技能与最近增量训练记录。

**边界（如实说明）**：纯代码自进化不会凭空获得开放域知识，它的通用性来自「通用原语 × 本机可执行落点（应用/网址/公开接口/示教规则/联网检索）」。开放域知识来自真实联网检索的公开网页摘要（不调用任何大模型生成），离线且本地无资料时会如实说明检索失败；对于既没有本机应用/文件入口、也没有公开 HTTP 接口、又无法用示例规则描述的任务（例如「帮我订机票」「写一份行业分析」），当前不会假装学会，而是明确说明缺少可执行落点；新增一类原语只需在 `runtime/evolve.py` 的算子表里实现一个安全算子，技能合成、验证、训练与缓存全部复用。
