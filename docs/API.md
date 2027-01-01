# HTTP API

运行时仅监听 `127.0.0.1:8765`（可由 `LOCALAGENT_PORT` 修改），Web GUI、CLI 与本接口共享同一状态。完整调用示例见 [操作说明](USAGE.md) 第 6 节。

| 方法与路径 | 说明 |
|---|---|
| `GET /v1/runtime/info` | 运行时与最小 LLM 信息 |
| `GET /v1/tools` | 工具清单（初始工具 + 现场学会的技能） |
| `POST /v1/chat` | `{message, session_id}` 对话/工具调用；若该会话有待澄清问题，自动按澄清回复处理（`clarify_reply: true` 亦可显式指定，可带 `preset_override`） |
| `GET /v1/clarify?session_id=` | 查看该会话当前待澄清的问题（无则 `pending: null`） |
| `GET /v1/skills` | 已学技能与最近增量训练记录 |
| `GET /v1/rsi` · `POST /v1/rsi/improve` | 纯代码 RSI 元层状态（代次、自改进训练策略、自合成规则）与手动触发一轮元学习 |
| `GET /v1/agents` · `POST /v1/agents/discover` | Agent 列表与发现 |
| `GET /v1/agents/{id}/config` | 只读解析该 Agent 的真实可用模型与可调参数 |
| `POST /v1/agents` · `POST /v1/agents/{id}/toggle` | 手动登记与启停 |
| `POST /v1/agents/{id}/run` | `{task, params, session_id}` 执行任务（可执行型挂起审批或自动审批；仅可唤起型提前拦截提示） |
| `POST /v1/agents/{id}/launch` | 仅唤起窗口/终端（不发送任务，无需审批，结果写入会话） |
| `GET /v1/settings` · `POST /v1/settings` | 读取 / 更新全部 16 项设置（见 [操作说明](USAGE.md) 1.1 节） |
| `GET /v1/approvals` · `POST /v1/approvals/{id}/decide` | 审批列表与非阻塞决定（决定后后台线程执行） |
| `GET /v1/sessions` · `GET /v1/sessions/{id}/messages` | 会话与消息（不存在的会话返回 404） |
| `POST /v1/sessions/{id}/clear` · `POST /v1/sessions/{id}/compress` | 清空当前会话上下文 / 把上下文归纳为一条摘要（原消息归档到 `data/sessions/<id>.archive.json`） |
| `DELETE /v1/sessions/{id}` | 删除会话（含归档文件） |
| `GET /v1/events` | SSE 事件流（`message` / `decision` / `approval` / `tool_result` / `clarify`） |
