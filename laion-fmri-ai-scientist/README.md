# LAION 自主 fMRI AI 科学家

这里保存单篇论文自动复现 Agent，以及长期自主 fMRI 研究项目的设计、汇报和实验记录。V1 从指定论文出发，按论文需要规划和执行分析。长期项目从种子论文出发，通过最优化集和探索集生成并验证后续研究问题。

## 项目材料

- [研究设计大纲](设计大纲.md)涵盖双集搜索、研究轨迹、系统改版和同预算评测。
- [历史生成实验验收材料](LAION生成实验自动复现规范.md)保留早期单篇复现的证据和评测口径。当前运行规范见架构文档和 `prompts/`。
- [LAION 复现 Agent 架构](LAION复现Agent架构.md)说明角色交接、上下文、作业恢复和独立验证。
- [研究方案 PowerPoint](自主fMRI科学家_研究方案.pptx)包含流程图、相关工作比较和评测设计。
- [配套文献库](../laion-neuroscience-agent-papers/README.md)收录论文 PDF、阅读索引与上游代码链接。将两个仓库放在同一父目录下即可使用相对链接。

当前 V1 的代码状态、验收方法和剩余验证见 [第 06 轮工程评审](reviews/2026-11-30-06-V1终审续跑与Individual脑模型接入.md)。

后续实验记录应标明假设、数据版本、执行代码和证据来源，以便从研究结论追溯到复跑材料。

## 分阶段执行

完整接入指南（跨环境部署、API 配置、CLI 参数与常见排错）见仓库根目录 [README.md](../README.md)。

单篇复现入口默认使用 `--execution-mode staged --staged-scheduler kimi`。宿主通过统一执行引擎（`host_execution.py`）与 Kimi 协调器维护动态 Beads 任务 DAG（0..N 个中间 `artifact_stage` + 1 个终端 `final_pipeline`），支持分布式 `plan.checks` 归属、双层持久化 Task Memory、复杂度诊断与 `split_task` 草稿继承。每个阶段在独立租约下完成静态守卫、真实 `bwrap`/`docker` 快速检查与异构独立审阅后晋升冻结；最终的 `clean_verify` 始终从原始输入独立重跑全流程并经受控槽位生成 `report.md`。

`execution/freeze_manifest.json` 记录冻结代码，`execution/host_state.json` 记录预算与可恢复尝试，`execution/leases/` 保存提交与审阅证据，`execution/performance_profile.json` 记录阶段性能画像。需要固定两阶段或原有单脚本流程时，可分别使用 `--staged-scheduler static` 或 `--execution-mode legacy`。
