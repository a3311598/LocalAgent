# 架构与原理

本文收纳完整技术细节；首页只保留简介，见 [README.md](../README.md)。

## 1. 最小 LLM

完全从零训练的专用小模型，不是通用大语言模型。它负责 `intent / tool / template` 三头决策；槽位抽取与回复文本由运行时确定性生成。模型置信度低于 0.55 时启用轻量关键词兜底，并在响应里标注 `source: fallback`。

| 项 | 值 |
|---|---|
| 结构 | `1616 -> 64(tanh) -> 32(tanh) -> 3 分类头` |
| 输出头 | `intent`(4 类) / `tool`(12 类) / `template`(9 类) |
| 权重大小 | 0.41 MB（`model/weights.npz`） |
| 词表 | 336 词（自建语料统计） |
| 训练数据 | 2106 条 / 验证 527 条，共 2633 条中英文句式模板合成语料（按基础句式分组，同句式变体不跨集） |
| 验证集准确率 | intent 84.1% · tool 75.1% · template 79.9% · 三头同时正确 **79.7%** |
| 训练耗时 | 约 5 秒（10 核 CPU） |

实现：`train/corpus.py` 生成语料，`train/tokenizer.py` 实现词元词袋 + 字符 unigram/bigram 哈希特征，`train/model.py` 手写 MLP 前向、反向传播、Adam 与梯度裁剪，`train/run_train.py` 为训练入口。不使用 PyTorch / TensorFlow / 外部数据集 / 预训练权重 / 任何外部 API。

## 2. 运行时架构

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
│  ├─ SettingsStore    16 项持久化设置 (data/settings.json) │
│  ├─ SessionStore     本地 JSONL 会话/线程                 │
│  ├─ AgentRegistry    本机 Agent 发现、登记与调用日志        │
│  └─ executor         CLI 子进程 / AX 输入执行 / GUI 唤起  │
└──────────────────────────────────────────────────────────┘
```

## 3. 初始工具

| 工具 | 作用 | 需审批 |
|---|---|---|
| `get_time` | 当前日期时间 | 否 |
| `calculator` | 安全算术表达式（AST 白名单） | 否 |
| `list_dir` | 列目录（限用户目录或项目目录） | 否 |
| `read_file` | 读文件（默认 ≤20000 字符，可在设置调整，限用户目录或项目目录） | 否 |
| `system_info` | 系统与运行时信息 | 否 |
| `system_health` | 只读系统健康体检与 0~100 健康分（见 [SECURITY.md](SECURITY.md)） | 否 |
| `echo` | 回显 | 否 |
| `discover_agents` | 只读扫描本机 Agent | 否 |
| `list_agents` | 列出已登记 Agent | 否 |
| `enable_agent` / `disable_agent` | 改本运行时登记状态 | **是** |
| `dispatch_agent` | 调用本机 Agent 执行任务并回传输出 | **是** |

现场学会的技能以 `skill_*` 动态注册到同一个工具表，审批行为按技能类型区分（数据/查找类只读免审批，打开应用/网址与外部 Agent 调用需审批）。

## 4. 本机 Agent 发现规则

先界定概念、再按规则扫描（实现见 `runtime/agent_rules.py`）。

**智能体定义**（Anthropic《Building effective agents》+ OpenAI《A practical guide to building agents》+ 中国信通院《家庭智能体发展研究报告(2026)》最窄共识）：以模型为推理内核，运行时由模型（而非预写代码）决定下一步动作，通过工具循环调用与结果反馈推进任务直至满足终止条件。聊天机器人、IDE 补全、固定工作流/RPA、普通 CLI 均不算 Agent；MCP / Skills / AGENTS.md 只是接入与能力层，不等于 Agent。

**判定规则**（只读目录名与文件路径，不读内容，按应用粒度登记，不展开子 Agent）：
- R1 任务循环与状态（sessions / checkpoints / goals / cron / state 等）
- R2 模型决策与代理身份（agents / SOUL.md / agent-cli-prompt-vars / agentapi 等）
- R3 工具与动作能力（skills / mcp / extensions / computer-use / ChromeBridge 等）
- R4 记忆与反馈闭环（memories / audit-log / logs 等，加分项）

R1+R2+R3 同时命中才由规则认定为 Agent；GUI 型 Agent 应用标注为「身份确认」；经核验不构成 Agent 的应用（Trae CN、Roxy Agent、Gemini、Copilot、QClaw 等）逐条给出排除理由。扫描明细在 `evaluations` 中返回，结果登记到 `data/agents.json`。

**执行通道**（`runtime/executor.py`、`runtime/gui_ax.py`）：
- CLI 型：OpenClaw `openclaw agent --message ... --json`、Hermes `hermes chat -q ... -Q`，argv 列表传参（无 shell 注入）、超时保护、回传 stdout/stderr。
- AX 型（Muse）：前台聚焦、点击输入框并粘贴任务、实时 AX 树确认 `Send` 按钮非空并按下、确认用户气泡出现、等待 `is working` 与 `•••` 消失、稳定两次读回助手文本；未读回显示「已提交·未自动读回」，不假报成功。
- 其余 GUI 型（WorkBuddy / WorkBuddy AI / DeepSeek Harness / Antigravity / Claude 桌面版）：无可用 CLI 且 Electron 未向系统辅助功能暴露可写输入框，**仅支持唤起**，不执行 `open --args` 伪造传入任务。
- Claude 具备智能体形态（Claude Code / 桌面 Agent 模式），纳入规则扫描；本机未安装 `claude` CLI 时标为「仅可唤起」，安装后 `claude -p` 自动可用。`WorkBuddy AI` 与 `WorkBuddy` 是两个独立应用，单独按证据识别，不合并。
- **唤起与执行分开**：左侧「唤起」按钮与对话框「仅唤起窗口」只打开/置前窗口，不发送任务；「执行」通过对话框输入或 `/run` 接口进行。
- **非阻塞审批与自动审批**：点「批准」立即返回，后台线程执行，结果经 SSE 写回；设置面板可配置自动审批总开关、普通工具 / 外部 Agent 范围与默认超时。
- 扫描与登记**绝不修改**任何现有 Agent 的配置文件或数据。

**给其他 GUI 应用配置 AX 执行**：在 `runtime/gui_ax.py` 的 `AX_PROFILES` 增加 `{app_id: {"app": "应用名", "window_title": "主窗口标题", "input_label": "输入框 AX 标签"}}` 后重新扫描。可用下面命令只读查看窗口与输入框标签：

```bash
/opt/homebrew/bin/peekaboo window list --app "应用名" --json
/opt/homebrew/bin/peekaboo see --app "应用名" --window-title "主窗口标题" --json --path /tmp/ax.png
```

前提：系统「设置 → 隐私与安全性 → 辅助功能 / 屏幕录制 / 事件合成」已授权 Peekaboo，且应用已登录、主窗口存在。

**界面交互**：对话框上方「调用目标」可直接切换 LocalAgent 或任一已扫描 Agent，输入内容即作为任务发送；点击左侧 Agent 名称可展开其真实可用模型与参数（只读解析自 `~/.openclaw/openclaw.json`、`~/.hermes/config.yaml`、`~/.codex/config.toml` 等，见 `runtime/agent_config.py`），模型与超时设置保存在浏览器本地，调用时通过 `--model` / `-m` 传入。

## 5. 纯代码自进化

不使用 Ollama / Hermes 等任何本地或云端大模型。遇到未学过的新需求时执行同一套闭环：

1. **技能合成**：一条技能 = 一条 JSON 流水线，只由固定白名单算子组成（`http_json`、`pick`、`require`、`map_table`、`classify_num`、`zip_rows`、`map_template`、`join`、`mul`、`render`、`web_search`、`summarize`、`find_file`、`resolve_app`、`open_app`、`open_url`）。无 `exec`/`eval`、不经过 shell；HTTP 拦截内网地址防 SSRF；应用只允许拉起实时扫描到的已安装 `.app`。
2. **反写死验证**：预置数据技能用两组不同参数真实调用校验（结果必须随参数变化）；应用/网址类校验两个不同名称解析到两个不同且真实存在的落点，且验证阶段不真的启动；联网检索校验两个不同主题都取到真实结果且摘要不同；示教模板校验示例全部复现且未见输入能泛化。
3. **自生成训练数据 + 最小 LLM 在线增量训练**：句式模板 × 槽位自动生成约 240 条样本，另留未见句式做泛化验证；`tool` 分类头动态扩神经元；训练集 = 基础语料 + 历史技能样本 + `data/replay_extra.json` 回放（防遗忘）。训练前备份 `model/backups/weights_*.npz`，门禁达标才原子替换并热加载，否则自动回滚。
4. **双层缓存（重启保留）**：技能定义存 `data/skills/*.json`；数据类技能同参数结果 TTL 内复用并写 `data/result_cache.json`，说「刷新」重查；动作类技能不缓存结果，每次真实执行。
5. **对话即素材 + 本地优先**：每条用户消息记入 `data/dialogue_log.jsonl`；触发学习的原句直接纳入训练样本；模型没认出但关键词命中已学技能的说法记入回放池。知识类问题先查本地缓存与本地资料（`~/Desktop`、`~/Documents`、`~/Downloads`，可由 `LOCALAGENT_LOCAL_DIRS` 覆盖，只读 ≤512KB 文本文件），本地走不通才联网检索并归纳为摘要 + 来源。
6. **可现场学会的技能**：桌面动作（打开微信 / Safari / 网址）、本机只读文件查找、任意公开 JSON 接口（一句话教学）、任意文本规则（示例示教）、开放域问答与解释类问答。技能都依赖可执行落点（本机应用/文件、公开 HTTP 接口、示教规则或公开网页检索），不是万能零代码学习。
7. **不清楚就问 · 列前 N 项让你选**：待澄清问题持久化到 `data/pending_clarify.json`（20 分钟过期），`GET /v1/clarify` 可查；Web 右侧卡片与对话气泡同步显示编号选项，点按钮或回序号/名字都行，支持 `1和3` / `都要` / `取消` / `我也不确定`；清空/删除会话一并清除。
   - 只说省名（如「广东天气怎么样」）时不猜省会，先列前 5 个城市让用户选；「广东深圳」这类省市组合词直接解析为深圳；明确指定城市时直接查询；识别不到城市会追问，绝不静默换成北京。
   - 残缺算式（「算一下 12+」）、数列末项与规律对不上、缺目录、模糊或不存在的应用名，同样先列出候选项。

完整示例指令见 [操作说明](USAGE.md)；设置项说明见操作说明 1.1 节。

## 6. 纯代码 RSI 元层（`runtime/rsi.py`）

默认离线：不调用任何其它智能体、不加载 Ollama / Hermes 等本地或云端模型；只用纯 Python 与自建 0.41 MB NumPy MLP。唯一例外是「定义学习」：当用户点名了本地没有机制定义的玩法且开启了联网检索时，用与技能学习相同的只读检索通道查「它是什么、机制怎么定义」，学到的定义落盘沉淀（`data/game_defs.json`），下次本地直接命中、不再联网。递归闭环分三层：

1. **产物规则自合成**：纯代码解析「开发/生成某类产物」语句，按领域从白名单组合文件集合（Chrome MV3 插件、多文件网站、GUI 桌面工具 tkinter、静态网页、Python 脚本；经典玩法贪吃蛇 / 打砖块 / 躲避 / 射击保留专用实现）。**玩法机制组合**：模板库之外的玩法不再套模板，而是「通用规则引擎 + 机制组合器」——先确定「做的是什么、怎么定义」（用户描述 → 本地已学定义 → 联网学习），再把机制（敌人从右行进 / 上方掉落 / 追踪、方向键移动、自动或按键射击、碰撞判定、到达判定、收集计分、**网格交换消除（三消机制族：8×8 网格、点击交换相邻、三连及以上消除、重力补充、连锁计分）**）组合成规则脚本，经无头模拟器验证可玩性（开局不败、实体生成、有射击必可命中得分；三消局面必有可行交换步且试走一步必连锁得分）后才生成；**玩法家族硬门槛**：名字属于某玩法家族（如消消乐 / 对对碰 → 三消族）时，规则必须真实现该家族核心机制，凑得出得分途径但机制不符 = 挂名冒充，一律拒绝——机制贫瘠（无得分途径）或映射不出的玩法（如俄罗斯方块：下落旋转满行消除机制族尚未接入）会诚实拒绝并说明缺口，绝不静默套用其它玩法冒名顶替。用两组不同参数做反写死验证（结果必须不同且静态合法：JSON 合法、MV3 必填字段、HTML 结构与内联脚本括号配对、Python `ast` 语法校验、无 `eval`/`exec`/`subprocess`），通过后才注册为 `skill_rsi_*` 技能并写入 `data/skills/`。
2. **需求访谈自生成**：缺少必要槽位时由领域模式自动生成澄清问题（例如「你想开发哪种类型的 Chrome 插件？」并列出 5 类选项、名称、功能），回答后继续合成；不是固定话术分支。
3. **元学习自改进**：在留出泛化集与基础语料上，用坐标搜索试训 6 组候选训练超参（`epochs` / `lr` / `weight_decay`），只在综合分（基础不退化 + 新句式工具意图置信度）提升时采纳并写回 `data/rsi_meta.json`、递增代次；改进后的策略用于下一次技能合成与训练。过程记录写入 `data/rsi_history.jsonl`，可用 `GET /v1/rsi` 查看或 `POST /v1/rsi/improve` 手动触发一轮。

产物默认写入项目内 `rsi_output/`（可在澄清中指定用户目录或项目目录内的其它路径），经审批队列批准后落盘；不会静默修改系统或其它应用。
