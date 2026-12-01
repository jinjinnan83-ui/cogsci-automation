# 多模型协作约定

本文是本仓库的唯一协作约定。Codex 与 Cursor 直接读本文。Gemini 从 [GEMINI.md](GEMINI.md) 进来，Cursor 规则在 [.cursor/rules/collaboration.mdc](.cursor/rules/collaboration.mdc)，两处都只指向本文。

仓库所有者是锦楠。锦楠可以改下面的默认分工，并负责合并。

## 仓库地图

这是一个研究仓库，主题是 LAION-fMRI 上的单篇论文自动复现，以及更长期的自主 fMRI 研究设计。初始导入提交是 `df4d06d`（2026-12-01）。此前 Codex、Gemini、DeepSeek、Cursor 直接改同一批文件，没有版本记录。

### 现行

| 路径 | 用途 |
|---|---|
| [laion-fmri-ai-scientist/](laion-fmri-ai-scientist/README.md) | 单篇论文自动复现 Agent。入口说明在该目录 README。 |
| [reproduce_agent.py](laion-fmri-ai-scientist/reproduce_agent.py) | 三步编排：规划审定、沙箱执行、干净复跑与终审。 |
| [primitives.py](laion-fmri-ai-scientist/primitives.py) | 确定性的数据、统计和产物检查。 |
| [llm.py](laion-fmri-ai-scientist/llm.py) | 共用的 OpenAI 兼容传输（重试、流式、日志）。 |
| [deepseek_client.py](laion-fmri-ai-scientist/deepseek_client.py) | 较早的 DeepSeek 传输。运行入口现已改走 `llm.py`。 |
| [continue_plan_from_replay.py](laion-fmri-ai-scientist/continue_plan_from_replay.py) | 从已存草案续跑规划，不执行实验。 |
| [smoke_test_server.py](laion-fmri-ai-scientist/smoke_test_server.py) | 服务器上的 bwrap / GPU / 数据包冒烟，不是默认单测。 |
| [prompts/](laion-fmri-ai-scientist/prompts/laion_spec.md) | 运行时提示词：[laion_spec.md](laion-fmri-ai-scientist/prompts/laion_spec.md)、[expert_checklist.md](laion-fmri-ai-scientist/prompts/expert_checklist.md)。 |
| [LAION复现Agent架构.md](laion-fmri-ai-scientist/LAION复现Agent架构.md) | 现行架构：角色、上下文、续跑、运行边界。 |
| [LAION数据事实底稿.md](laion-fmri-ai-scientist/LAION数据事实底稿.md) | 数据层事实源。数字来自 2026-11-29 在 `hinton:~/projects/revision` 与 `/nfs/z1/zhenlab/LAION-fMRI` 的实测。 |
| [设计大纲.md](laion-fmri-ai-scientist/设计大纲.md) | 长期自主研究设计（双集搜索）。不是 V1 运行规范。 |
| [reviews/](laion-fmri-ai-scientist/reviews/_模板.md) | 工程审查。模板是 [_模板.md](laion-fmri-ai-scientist/reviews/_模板.md)。产物在 [reviews/artifacts/](laion-fmri-ai-scientist/reviews/artifacts)。 |
| [laion-neuroscience-agent-papers/](laion-neuroscience-agent-papers/README.md) | 论文 PDF 与阅读索引。 |
| [Dockerfile](laion-fmri-ai-scientist/Dockerfile) | 执行沙箱镜像定义。 |
| 测试 | [test_primitives.py](laion-fmri-ai-scientist/test_primitives.py)、[test_plan_repair.py](laion-fmri-ai-scientist/test_plan_repair.py)、[test_llm_retry.py](laion-fmri-ai-scientist/test_llm_retry.py)。 |

[laion-fmri-ai-scientist/README.md](laion-fmri-ai-scientist/README.md) 把当前 V1 状态指到第 06 轮：[2026-11-30-06-V1终审续跑与Individual脑模型接入.md](laion-fmri-ai-scientist/reviews/2026-11-30-06-V1终审续跑与Individual脑模型接入.md)。最新一轮是第 16 轮：[2026-11-30-16-规划主张保留与断点续跑修复.md](laion-fmri-ai-scientist/reviews/2026-11-30-16-规划主张保留与断点续跑修复.md)。第 07–16 轮是第 06 轮之后的工程修复。看行为以代码和最新一轮为准；第 06 轮仍是 README 指定的 V1 验收口径。

审查轮次（编号已经用到 16，下一轮用 17）：

| 编号 | 文件 | 内容 |
|---|---|---|
| 01 | [2026-11-29-01-数据层与spec校准.md](laion-fmri-ai-scientist/reviews/2026-11-29-01-数据层与spec校准.md) | 数据层与 spec 校准 |
| 02 | [2026-11-29-02-第1轮复核与执行顺序修正.md](laion-fmri-ai-scientist/reviews/2026-11-29-02-第1轮复核与执行顺序修正.md) | 第 1 轮复核与执行顺序 |
| 03 | [2026-11-30-03-S1至S4数据层守卫与硬链接束落地.md](laion-fmri-ai-scientist/reviews/2026-11-30-03-S1至S4数据层守卫与硬链接束落地.md) | 数据层守卫与硬链接束 |
| 04 | [2026-11-30-04-P1收尾与干净权重束落地.md](laion-fmri-ai-scientist/reviews/2026-11-30-04-P1收尾与干净权重束落地.md) | P1 收尾与干净权重束 |
| 05 | [2026-11-30-05-清除单篇论文上下文污染与基座模型收敛.md](laion-fmri-ai-scientist/reviews/2026-11-30-05-清除单篇论文上下文污染与基座模型收敛.md) | 清除单篇上下文污染 |
| 06 | [2026-11-30-06-V1终审续跑与Individual脑模型接入.md](laion-fmri-ai-scientist/reviews/2026-11-30-06-V1终审续跑与Individual脑模型接入.md) | README 所指的 V1 状态 |
| 07 | [2026-11-30-07-资产目录可读与规划圈定数据范围.md](laion-fmri-ai-scientist/reviews/2026-11-30-07-资产目录可读与规划圈定数据范围.md) | 资产目录与规划数据范围 |
| 08 | [2026-11-30-08-data_access存在性校验与访问控制统一.md](laion-fmri-ai-scientist/reviews/2026-11-30-08-data_access存在性校验与访问控制统一.md) | `data_access` 与访问控制 |
| 09 | [2026-11-30-09-推理模型max_tokens截断与无脑响应访问校验修复.md](laion-fmri-ai-scientist/reviews/2026-11-30-09-推理模型max_tokens截断与无脑响应访问校验修复.md) | 推理模型截断与访问校验 |
| 10 | [2026-11-30-10-单轮max_tokens顶格64K与RPM退避加固.md](laion-fmri-ai-scientist/reviews/2026-11-30-10-单轮max_tokens顶格64K与RPM退避加固.md) | max_tokens 与 RPM 退避 |
| 11 | [2026-11-30-11-SSE流式保活消除校园网NAT长推理静默断连.md](laion-fmri-ai-scientist/reviews/2026-11-30-11-SSE流式保活消除校园网NAT长推理静默断连.md) | SSE 流式保活 |
| 12 | [2026-11-30-12-429过载退避加固与执行段续跑.md](laion-fmri-ai-scientist/reviews/2026-11-30-12-429过载退避加固与执行段续跑.md) | 429 退避与执行段续跑 |
| 13 | [2026-11-30-13-统计口径静默降级修复.md](laion-fmri-ai-scientist/reviews/2026-11-30-13-统计口径静默降级修复.md) | 统计口径静默降级 |
| 14 | [2026-11-30-14-Wang2023端到端复现终局整合报告.md](laion-fmri-ai-scientist/reviews/2026-11-30-14-Wang2023端到端复现终局整合报告.md) | Wang 2023 终局整合 |
| 15 | [2026-11-30-15-第一轮端到端测试结果与暴露的架构问题.md](laion-fmri-ai-scientist/reviews/2026-11-30-15-第一轮端到端测试结果与暴露的架构问题.md) | 第一轮端到端与架构问题 |
| 16 | [2026-11-30-16-规划主张保留与断点续跑修复.md](laion-fmri-ai-scientist/reviews/2026-11-30-16-规划主张保留与断点续跑修复.md) | 最新一轮：主张保留与断点续跑 |

### 历史材料（保留原文件，不拿来当现行规范）

| 路径 | 为什么是历史 |
|---|---|
| [CODE_REVIEW_for_codex.md](laion-fmri-ai-scientist/CODE_REVIEW_for_codex.md) | 2026-11-29 的审查交接。文内把 `llm.py` / `primitives.py` / `reproduce_agent.py` / `prompts/` 合计写成 950 行，并写 `test_primitives.py` 不存在。按那份进度表动手会整文件重写已经存在的实现。初始导入时这些文件已是完整实现，测试也已存在。 |
| [LAION生成实验自动复现规范.md](laion-fmri-ai-scientist/LAION生成实验自动复现规范.md) | 早期单篇生成实验的验收材料。现行运行规范是架构文档和 `prompts/`（见该目录 README）。文内有指向仓库外数据清单的相对路径。 |
| [上下文备份.md](上下文备份.md) | 2026-11-29 的会话交接。其中「尚未实跑端到端」「密钥未配置」已被第 14–16 轮的 Wang 2023 运行记录覆盖。 |
| [LAION复现参考/架构审查意见.md](LAION复现参考/架构审查意见.md) | 2026-11-29 对当时架构稿和 `deepseek_client.py` 的审查，不是现行代码说明。 |
| [自主fMRI科学家_研究方案.pptx](laion-fmri-ai-scientist/自主fMRI科学家_研究方案.pptx) | 汇报幻灯片。 |

[LAION复现参考/](LAION复现参考/LAION既有实验结果.md) 存放既有复现结果，供评测对照：[LAION既有实验结果.md](LAION复现参考/LAION既有实验结果.md)、[编码器精度对照.md](LAION复现参考/编码器精度对照.md)、[subject_roi_summary.csv](LAION复现参考/subject_roi_summary.csv)、[stage0_preference_concordance.csv](LAION复现参考/stage0_preference_concordance.csv)。这里有验收数字。正式盲跑不要把本目录或 [上下文备份.md](上下文备份.md) 挂进 Agent 可读范围，也不要把这些数字抄进 `prompts/`。

[.watch/](.watch) 是本机轮询远端运行的脚本（[poll_wang2.sh](.watch/poll_wang2.sh)、[poll_wang3.sh](.watch/poll_wang3.sh)、[poll_wang3_finish.sh](.watch/poll_wang3_finish.sh)、[t.sh](.watch/t.sh)）。脚本里的路径仍指向导入前的本机目录 `/Users/isa/Desktop/认知科学自动化/`。日志 `*.log` 被 git 忽略。不要移动这个目录。

许多 Markdown 用相对链接，远端脚本和代码也写死了路径。不要移动或重命名已有文件和目录。

## 默认分工

下表是起点，锦楠可以直接改。

| 范围 | 默认负责人 | 说明 |
|---|---|---|
| `reproduce_agent.py`、`primitives.py`、`llm.py`、`deepseek_client.py`、`prompts/` | Codex | 核心 Agent 循环、确定性原语、传输和运行时提示词。 |
| `test_*.py`、`smoke_test_server.py`、`continue_plan_from_replay.py`、`Dockerfile`、`.watch/`、本约定文件（`AGENTS.md`、`GEMINI.md`、`.cursor/rules/`、`.github/`、根 `README.md`） | Cursor | 测试、服务器冒烟、续跑入口和仓库工具。 |
| 架构、数据事实底稿、设计大纲、两处 README、文献库、`LAION复现参考/` 里的说明、`上下文备份.md`、`reviews/` 里随文档任务新增的说明 | Gemini | 文档、设计与文献。 |
| 跨族审查 | DeepSeek | 对照审查模板核对断言、静默错误、文档与代码是否一致。默认不改实现；要改文件时同样先认领。 |

非负责人可以改上表里别人负责的文件，但必须先在 [COORDINATION.md](COORDINATION.md) 认领，并在意图里写明原因。

[CHANGELOG.md](CHANGELOG.md) 和 [COORDINATION.md](COORDINATION.md) 每次 PR 都要更新。只追加自己的条目或认领行，不改写别人已经写下的内容。这两份文件不必算进「别人的领地」。

## 分支与工作方式

- 不直接向 `main` 提交，包括只改一行文档。
- 一个任务一条分支，名字是 `agent/<模型>/<短主题>`。模型只用小写：`codex`、`gemini`、`deepseek`、`cursor`。主题用小写英文和连字符。
- 同一台机器上多个模型同时干活时，各自使用独立的 `git worktree`，不要共用一个工作副本。

```bash
git fetch origin
git worktree add ../<仓库名>-<模型> -b agent/<模型>/<短主题> origin/main
```

- 动手前和开 PR 前，都先把分支更新到最新的 `main`（`git fetch origin` 后 `git rebase origin/main`）。已经推送的分支，rebase 之后只用 `--force-with-lease` 更新自己的分支。不要改别人的分支，不要对 `main` 强推。
- PR 保持小而集中。每一处改动都开 PR。
- 合并由锦楠完成。见下方「审查与合并」。

## 认领

活跃认领写在 [COORDINATION.md](COORDINATION.md)：模型、分支、文件或范围、开始日期、意图。

1. 编辑前先加上自己的认领行，再改文件。
2. PR 合并后删除该行。未合并的在途工作保留认领。
3. 不编辑别人已经认领的文件。确需配合时，在 [COORDINATION.md](COORDINATION.md) 的协调备注里写一句：谁、要动什么、为什么，等对方腾出或一起改。
4. 认领范围写具体路径。避免用「整个仓库」占住所有文件。

## 每次 PR 必须留下的记录

PR 说明使用 [.github/pull_request_template.md](.github/pull_request_template.md)。必须写清：作者模型、改了什么、为什么改、碰到的文件、跑过的测试和结果、风险、其他模型需要知道的事。

同时：

1. 在 [CHANGELOG.md](CHANGELOG.md) 的 `Unreleased` 下追加一条：日期、模型、分支、摘要。
2. Agent 逻辑有非平凡改动时，在 `laion-fmri-ai-scientist/reviews/` 按 [_模板.md](laion-fmri-ai-scientist/reviews/_模板.md) 新增一轮。文件名 `YYYY-MM-DD-NN-主题.md`。`NN` 接在已有最大编号之后（当前最大是 16，下一轮是 17）。只改文档、测试或工具、且不改变 Agent 行为时，在 PR 里说明为什么不新开一轮。
3. 同一 PR 内让现行文档和代码一致。改了 Agent 行为时，一并更新 [LAION复现Agent架构.md](laion-fmri-ai-scientist/LAION复现Agent架构.md)；若运行时约定变了，一并更新 `prompts/`。数据事实有新的实测时，更新 [LAION数据事实底稿.md](laion-fmri-ai-scientist/LAION数据事实底稿.md) 并写明机器与路径。地图里标为历史的文件保持原样，除非这次任务就是订正那份历史文件，并在 PR 里写明。

审查稿里的数字必须来自实测，并写明来源机器与路径。模板第 8 节的要求在这里同样生效。没有实测就不要写数字。

## 避免互相覆盖

动手前先读 [COORDINATION.md](COORDINATION.md)，并读审查里编号最大的一轮（现在是第 16 轮）以及与本次改动直接相关的轮次。

- 能改局部就不要整文件重写。`CODE_REVIEW_for_codex.md` 那种过时进度表曾经差点让人覆盖已有实现。
- 不要删掉或覆盖另一个模型的工作。若必须替换，在 PR 里写明替换了谁的哪一段、为什么。
- 不提交 `.env` 或密钥。根目录 [.gitignore](.gitignore) 已忽略 `.env`。密钥只来自环境变量：`KIMI_BASE_URL`、`KIMI_API_KEY`、`KIMI_MODEL`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL`。不要把密钥写进仓库、审查稿、日志样例或 PR 描述。

## 审查与合并

一个模型族提交的改动，合并前要有另一个模型族看过。`codex`、`gemini`、`deepseek`、`cursor` 算四个族。提交者不能自己批准合并。这与项目里「规划/编码和审查使用不同模型」的做法一致（运行时是 Kimi 与 DeepSeek）。

作者不是 DeepSeek 时，优先请 DeepSeek 做这次跨族审查。作者是 DeepSeek 时，请 Codex 或 Cursor 看代码，请 Gemini 看文档。

锦楠合并。合并前，`laion-fmri-ai-scientist` 里的测试要通过：

```bash
cd laion-fmri-ai-scientist && python -m pytest -q
```

缺依赖、缺数据或没跑服务器冒烟时，在 PR 里写明实际结果，不要写成已通过。

## 会话结束时的交接

结束前让下一位模型只靠仓库就能接着做：

1. 改动已经提交并推送到 `agent/<模型>/<短主题>`。
2. [COORDINATION.md](COORDINATION.md)：工作未完成就保留认领，把下一步写进意图或协调备注；PR 已合并就删除认领。
3. [CHANGELOG.md](CHANGELOG.md) 的 `Unreleased` 已有本分支的条目。
4. PR 说明已按模板填完。审查意见出现后，把结论补进 PR，不要只留在聊天里。
5. 若改了 Agent 逻辑，对应编号的审查稿已经在分支上。
