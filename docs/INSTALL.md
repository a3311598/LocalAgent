# 部署与安装指南

LocalAgent 是本地完全免费的开源智能体，自带 0.41 MB 的最小 LLM（纯 NumPy 手写，无 PyTorch / TensorFlow / 外部 API）。Web GUI、命令行客户端与 HTTP/SSE 接口共享同一个本地服务。

**最快路径**：macOS 上下载/克隆本项目后双击 `run.command` 即可，首次启动会自动从零训练模型（约 5 秒）并打开浏览器，无需安装任何依赖。

---

## 1. 环境要求

| 项目 | 要求 | 说明 |
|---|---|---|
| 操作系统 | macOS 12+ / Windows 10+ / Linux（x86_64 或 Apple Silicon） | macOS 已实机验证；Windows 提供启动脚本但未在 Windows 实机验证 |
| Python | 3.9+ | macOS 系统自带 `/usr/bin/python3` 通常已含 NumPy |
| NumPy | 任意兼容 Python 3.9+ 的版本 | 唯一第三方依赖；用于手写 MLP 的前向/反向传播 |
| 网络 | 可选 | 核心对话、工具、模型训练完全离线；现场学习公开数据技能、联网检索时需要外网 |
| 浏览器 | 任意现代浏览器 | 使用原生 HTTP + SSE，无需构建前端 |
| 辅助功能权限（可选） | 仅 macOS AX 型 GUI 执行需要 | 系统「设置 → 隐私与安全性 → 辅助功能 / 屏幕录制 / 事件合成」授权 Peekaboo |

> 服务默认只绑定 `127.0.0.1:8765`，不开放局域网访问，也不需要账号或 API Key。

---

## 2. 安装与启动

### 方式 A：macOS 双击启动（推荐，零安装）

1. 克隆或下载本项目到本地任意目录，例如 `~/LocalAgent`。
2. 双击 `run.command`（首次若被 Gatekeeper 拦截，右键 → 打开，或在终端执行 `chmod +x run.command`）。
3. 脚本会检查模型权重：若不存在则自动执行 `train/run_train.py` 从零训练，随后启动服务并打开 `http://127.0.0.1:8765`。
4. 再次双击不会重复启动报错：若 8765 已有 LocalAgent 在运行，会直接复用并打开浏览器。

手动等价命令：

```bash
cd ~/LocalAgent
/usr/bin/python3 -m runtime.server
# 浏览器打开 http://127.0.0.1:8765
```

### 方式 B：Windows 启动

1. 安装 Python 3.9+（[python.org](https://www.python.org/downloads/)），安装时勾选 **Add Python to PATH**。
2. 打开命令提示符，安装唯一依赖：

```bat
pip install numpy
```

3. 双击 `run.bat`。首次启动会自动训练模型并打开浏览器；重复双击会复用已运行实例。

如系统有多个 Python 版本，可先运行 `python --version` 确认指向 3.9+。

### 方式 C：Linux / 通用源码部署

```bash
git clone https://github.com/a3311598/LocalAgent.git
cd LocalAgent

# 可选：使用虚拟环境
python3 -m venv .venv
source .venv/bin/activate

python3 -m pip install numpy
python3 -m runtime.server
```

打开 `http://127.0.0.1:8765`。首次启动会自动训练 `model/weights.npz`；也可以显式先训练：

```bash
python3 train/run_train.py
```

### 方式 D：终端客户端（可选）

服务启动后另开一个终端，可使用与 Web GUI 共享同一运行时状态的命令行客户端：

```bash
/usr/bin/python3 cli.py
```

---

## 3. 后台常驻部署（可选）

默认前台运行，按 `Ctrl+C` 停止。若希望登录后自动常驻，可参考以下配置（仍仅监听本机回环地址）。

**macOS（launchd）**：创建 `~/Library/LaunchAgents/local.localagent.plist`：

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>local.localagent</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/python3</string>
    <string>-m</string>
    <string>runtime.server</string>
  </array>
  <key>WorkingDirectory</key><string>/Users/你的用户名/LocalAgent</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>/tmp/localagent.out.log</string>
  <key>StandardErrorPath</key><string>/tmp/localagent.err.log</string>
</dict>
</plist>
```

加载：`launchctl load ~/Library/LaunchAgents/local.localagent.plist`；卸载：`launchctl unload ~/Library/LaunchAgents/local.localagent.plist`。

**Linux（systemd）**：创建 `~/.config/systemd/user/localagent.service`：

```ini
[Unit]
Description=LocalAgent local runtime
After=network.target

[Service]
WorkingDirectory=%h/LocalAgent
ExecStart=/usr/bin/python3 -m runtime.server
Restart=on-failure

[Install]
WantedBy=default.target
```

启用：`systemctl --user enable --now localagent`。

> 如需修改绑定地址，可设置 `LOCALAGENT_HOST`，但**强烈建议保持 `127.0.0.1`**：本服务没有鉴权，切勿直接暴露到公网或不受信任的局域网。

---

## 4. 验证安装

```bash
curl http://127.0.0.1:8765/v1/runtime/info
```

正常返回包含 `name`、`model`、`tools_count` 的 JSON。运行端到端冒烟测试（需服务已启动）：

```bash
/usr/bin/python3 tests/smoke.py
```

测试覆盖对话、工具、现场学习、审批异步执行、设置持久化、Agent 调用与拒绝等用例；可用 `LOCALAGENT_BASE=http://127.0.0.1:8799` 指向非默认端口的隔离实例。

---

## 5. 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LOCALAGENT_PORT` | `8765` | 运行时监听端口；端口冲突时可用 `LOCALAGENT_PORT=8799 ./run.command` |
| `LOCALAGENT_HOST` | `127.0.0.1` | 监听地址，建议保持回环地址 |
| `LOCALAGENT_QUIET` | 未设置 | 设为 `1` 时启动脚本不额外打印横幅 |
| `LOCALAGENT_LOCAL_DIRS` | `~/Desktop:~/Documents:~/Downloads` | 本机知识检索与文件查找的只读目录白名单，用 `:` 分隔（macOS/Linux） |

---

## 6. 目录结构

```
LocalAgent/
├── run.command / run.bat   # macOS / Windows 双击启动脚本
├── cli.py                  # 终端客户端
├── ui/index.html           # Web 界面（原生 HTML/JS，无需构建）
├── train/                  # 语料生成、分词器、手写 MLP、训练入口
│   ├── corpus.py
│   ├── tokenizer.py
│   ├── model.py
│   └── run_train.py
├── runtime/                # 本地运行时
│   ├── server.py           # HTTP + SSE 服务
│   ├── loop.py             # 决策 → 槽位 → 审批 → 工具 → 回复
│   ├── inference.py        # 加载权重、三头推理、槽位解析
│   ├── tools.py            # 工具注册表
│   ├── evolve.py           # 纯代码自进化引擎（算子流水线 + 在线训练 + 缓存）
│   ├── system_health.py    # 只读系统健康检查
│   ├── agents.py / agent_rules.py / agent_config.py / executor.py / gui_ax.py
│   ├── approval.py / settings.py / sessions.py
├── tests/smoke.py          # 端到端冒烟测试
├── docs/                   # 部署与操作说明
└── LICENSE                 # MIT
```

**运行时自动生成的本地数据（已加入 `.gitignore`，不会进入仓库）**：

| 路径 | 内容 |
|---|---|
| `model/weights.npz` / `vocab.json` / `metrics.json` | 初始训练权重与增量训练后的权重、词表、评估指标 |
| `model/backups/` | 每次在线增量训练前的权重备份，用于门禁不达标时自动回滚 |
| `data/settings.json` | 自动审批、默认超时、自动学习开关 |
| `data/sessions/*.jsonl` | 会话消息记录 |
| `data/skills/*.json` | 现场学会的技能流水线定义（重启自动恢复） |
| `data/result_cache.json` | 数据类技能的临时结果缓存（TTL） |
| `data/agents.json` / `dispatches.jsonl` | 本机 Agent 扫描登记表与调用日志 |
| `data/dialogue_log.jsonl` / `replay_extra.json` | 对话学习素材与防遗忘回放池 |

---

## 7. 升级、重置与卸载

```bash
git pull              # 升级源码
```

- **恢复出厂设置**：停止服务后删除 `data/` 与 `model/` 目录，再次启动会自动重新训练初始模型；注意这会清除全部会话、已学技能与设置。
- **只重训模型**：执行 `python3 train/run_train.py`（约 5 秒）。会覆盖 `model/weights.npz`，已学技能仍保存在 `data/skills/`，但模型分类头需要重新学习对应标签。
- **卸载**：停止服务并删除项目目录即可；运行时不写系统目录、不注册开机项（除非你手动配置了 launchd/systemd），也不修改其它 Agent 应用的配置。

---

## 8. 常见问题排查

| 现象 | 原因与处理 |
|---|---|
| 双击 `run.command` 报 `Address already in use` | 8765 已被其它程序占用。重复双击 LocalAgent 会自动复用，只有被别的程序占用才会报此错：设 `LOCALAGENT_PORT=8799 ./run.command` 换端口，或先停掉占用程序（`lsof -nP -iTCP:8765 -sTCP:LISTEN`） |
| Windows 提示缺少 numpy | 按 `pip install numpy` 安装；若提示找不到 `python`，重新安装 Python 并勾选 Add Python to PATH |
| `ModuleNotFoundError: numpy` | macOS 系统 Python 无 NumPy 时执行 `python3 -m pip install --user numpy`，或安装 Homebrew Python 并相应调整 `run.command` 的解释器路径 |
| 中文拼音敲完按回车就直接发送了 | 这是输入法候选词确认与发送键冲突；界面已做输入法组合保护，若输入法仍先发 `keydown`，可稍等候选词上屏后再按回车，或点击发送按钮 |
| 调用 Muse 等 GUI 应用失败 | 需安装 Peekaboo 并在系统「隐私与安全性」中授予辅助功能、屏幕录制、事件合成权限；目标应用需已登录且主窗口存在；执行期间窗口会被切到前台 |
| 外部 Agent 调用超时 | 默认 120 秒，可在左侧「设置」或点击 Agent 名称展开后调整超时；CLI 型 Agent 需其自身命令已安装并可用 |
| 现场学习总是失败 | 需要外网访问公开数据接口；确认网络可达后重试，或在设置中关闭/开启「现场自动学习新技能」 |
| 页面打开但显示旧内容 | 强制刷新浏览器（`Cmd+R` / `Ctrl+F5`）；页面文件每次请求实时读取，无需重启服务 |
