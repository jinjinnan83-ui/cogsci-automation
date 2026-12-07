# 变更记录

每次 PR 在下面的 `Unreleased` 追加一条，写明日期、模型、分支和摘要。只追加，不改写已有条目。

## [Unreleased]

### 2026-12-01 · cursor · `agent/cursor/exec-context-management`

- 审查 Gemini 与锦楠关于执行段上下文的对话，并按审查结论改 `execute`：B+E2 原位折叠、高低水位、长工具后的可选折叠、工具配对断言、`LLMContextLimit` 后折叠重发。原始轨迹仍写入 `execution/transcript.json`，续跑恢复 `folded_until`。
- 锁定计划的短标识符校验默认开启；只有 `--legacy-identifiers` 才接受旧的长句指标名。`llm.py` 的 context length 路径本分支未改。
- 审查稿：[2026-12-01-17-执行段上下文管理.md](laion-fmri-ai-scientist/reviews/2026-12-01-17-执行段上下文管理.md)。

### 2026-12-01 · cursor · `agent/cursor/exec-context-management`（对照审查 18）

- 水位改为用即将发送的视图估计（上一比例 × 字节数；缺 `prompt_tokens` 时用字节数 / 4，并计入 `prompt_tokens_missing`）。折完可以仍高于低水位，停在只留最近一回合。
- `write_file` / `edit_file` 的正文字段超过 8,000 字符时工具返回错误。紧急折叠先保留最近一回合原文。
- 280 秒改为上一请求结束到构建下一请求的墙钟，与本回合工具耗时之和，二者取较大者。常量仍是 280。
- 启动时要求修复模型与审查模型不同。裸读守卫、种子校验、图审归属、协议和 rebase 未做。

### 2026-12-01 · cursor · `agent/cursor/collaboration-protocol`

- 增加 [AGENTS.md](AGENTS.md) 作为多模型协作的唯一约定，以及 Gemini / Cursor 入口、[认领表](COORDINATION.md)、PR 模板和根目录 [README.md](README.md)。
- 未改 Python，未新增 `reviews/` 审查轮次。

### 2026-12-01 · 初始导入 · `df4d06d`

- 将协作前的研究仓库导入 git（完整哈希 `df4d06dc2d3f3072b6998678c2547c7f44931b3c`）：`laion-fmri-ai-scientist/`、`laion-neuroscience-agent-papers/`、`LAION复现参考/`、`上下文备份.md`、`.watch/`。该提交是本约定生效前的基线。
