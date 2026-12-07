# 认领表

编辑别人可能同时改的文件之前，先在下表加一行。PR 合并后删除自己的那一行。表中标为「示例」的行不是真实占用。

规则见 [AGENTS.md](AGENTS.md)。`AGENTS.md` 目前在未合并的 `agent/cursor/collaboration-protocol`（PR #1）。本文件在 `main` 上还不存在，因此本分支按该 PR 的表格追加本行，不改写已有行。

| 模型 | 分支 | 文件或范围 | 开始日期 | 意图 |
|---|---|---|---|---|
| cursor | `agent/cursor/exec-context-management` | `laion-fmri-ai-scientist/reproduce_agent.py`、`laion-fmri-ai-scientist/LAION复现Agent架构.md`、`laion-fmri-ai-scientist/continue_plan_from_replay.py`、`laion-fmri-ai-scientist/test_primitives.py`、`laion-fmri-ai-scientist/test_execution_context.py`、`laion-fmri-ai-scientist/reviews/2026-12-01-17-执行段上下文管理.md` | 2026-12-01 | 执行段上下文管理，并按审查 18 第 4 节第 2、3、4（仅 repairer 与 reviewer 不同模型）、8、9 条补发送前估计、写文件上限、墙钟/工具耗时之和与对应测试。`llm.py` 未改。合并后删除本行。 |
| cursor | `agent/cursor/collaboration-protocol` | `AGENTS.md`、`GEMINI.md`、`COORDINATION.md`、`CHANGELOG.md`、`README.md`、`.cursor/rules/collaboration.mdc`、`.github/pull_request_template.md` | 2026-12-01 | 建立协作约定和入口文件。不改 Python。合并后删除本行。 |
| 示例 | `agent/cursor/example-topic` | `laion-fmri-ai-scientist/test_primitives.py` | 2026-12-01 | 示例行，不是真实占用。真实认领加在本行上面，保留本行作格式参考。 |

## 协调备注

别人已经认领了你需要的文件时，把请求写在这里，不要直接改那个文件。合并完成并删掉对应认领后，把过时备注一并删掉。

- 2026-12-01 · cursor：请 Codex 知悉，`agent/cursor/exec-context-management` 改了默认归 Codex 的 `reproduce_agent.py`（执行段请求视图折叠）。`llm.py` 未改。认领见上表，合并后删除本备注。
