# LAION 神经科学 AI 科学家文献库

收录自主选题与假设生成、执行引导搜索、可复现 fMRI 分析和脑编码模拟相关论文。优先阅读 **Si（搜索主干）→ AutoCog（理论与实验闭环）→ Braintree（模型模拟）→ NeuroClaw（影像工具）→ AIDE² 与 NIBench（改版和迁移评测）**。

## 论文索引

| 主题 | 本地正文 | 原始资料与代码 | 对项目的用途 |
|---|---|---|---|
| 执行引导搜索 | [Si 等，2026](papers/Si2026_Execution-Grounded_Automated_AI_Research.pdf) | [论文](https://arxiv.org/abs/2601.14525) · [代码](https://github.com/NoviScl/Automated-AI-Researcher) | 算法 1 的利用和探索、执行日志回流、等预算 Best-of-N 对照 |
| 认知实验闭环 | [AutoCog](papers/Jagadish2026_AutoCog.pdf) | [论文](https://arxiv.org/abs/2606.26448) · [代码](https://github.com/akjagadish/autocog) | 可执行竞争理论、判别性实验、真人数据与理论修订 |
| 模拟与真人验证 | [AutoCog + Centaur](papers/Jagadish2026_AutoCog_Centaur.pdf) | [论文](https://arxiv.org/abs/2609.08003) | 模拟搜索与留出的人类行为验证 |
| 视觉神经科学模拟 | [Braintree](papers/Deb2026_Braintree.pdf) | [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13742648/) | 刺激设计、独立审核、编码模型和固定分析 |
| 影像流程执行 | [NeuroClaw v3](papers/Wang2026_NeuroClaw_v3.pdf) | [论文](https://arxiv.org/abs/2604.24696v3) · [后续项目说明](https://github.com/CUHK-AIM-Group/NeuroDiscovery/blob/main/README.md) | BIDS、工具与环境、质控、任务评测 |
| 多模态脑编码 | [TRIBE v2](papers/DAscoli2026_TRIBE_v2.pdf) | [论文](https://arxiv.org/abs/2605.04326) · [代码](https://github.com/facebookresearch/tribev2) | 刺激时序到预测 BOLD |
| 自动机制解释 | [InterpAgent](papers/MarinLlobet2026_InterpAgent.pdf) | [论文](https://arxiv.org/abs/2605.01555) · [代码](https://github.com/arnaumarin/InterpAgent) | 激活特征筛查与竞争解释迭代 |
| 自主演化 | [AIDE²](papers/Srikanth2026_AIDE2.pdf) | [论文](https://arxiv.org/abs/2609.26457) | 科研流程改版与陌生任务上的迁移 |
| 神经影像评测 | [NIBench](papers/Zhong2026_NIBench.pdf) | [论文](https://arxiv.org/abs/2611.15831) | 执行轨迹提炼、技能迁移和科学判断 |
| 搜索策略自适应 | [Organon](papers/Ahmed2026_Organon.pdf) | [论文](https://arxiv.org/abs/2610.33046) | 运行中调整搜索、诊断、记忆与 worker 协作 |
| 跨轮科研记忆 | [EvoScientist](papers/Lyu2026_EvoScientist.pdf) | [论文](https://arxiv.org/abs/2603.08127) · [代码](https://github.com/EvoScientist/EvoScientist) | 选题与实验经验的持续积累 |
| 多 Agent 实验管理 | [The Agentic Scientist](papers/Lange2026_The_Agentic_Scientist.pdf) | [论文](https://arxiv.org/abs/2610.18933) · [代码](https://github.com/SakanaAI/AI-Scientist-v3) | 并行实验、基线和阶段核查 |
| 假设生成盲评 | [Si 等，Can LLMs Generate Novel Research Ideas?](papers/Si2024_Can_LLMs_Generate_Novel_Research_Ideas.pdf) | [论文](https://arxiv.org/abs/2409.04109) | 新颖性与可行性的评估设计 |
| 提示词优化 | [DSPy](papers/Khattab2024_DSPy_ICLR2024.pdf) | [论文](https://arxiv.org/abs/2310.03714) · [代码](https://github.com/stanfordnlp/dspy) | 按冻结开发指标优化提示词及示例 |

| 指定论文的复现验收 | [PaperBench](papers/Starace2025_PaperBench.pdf) | [论文](https://arxiv.org/abs/2504.01848) | 逐项核查从论文到代码、执行和可复跑产物 |
| 自动执行与排错 | [AutoSOTA](papers/AutoSOTA2026.pdf) | [论文](https://arxiv.org/abs/2604.05550) · [代码](https://github.com/tsinghua-fib-lab/AutoSOTA) | 从指定论文进入环境配置、代码实现和实验反馈 |

NeuroClaw v3 是这里收录的技术报告。NeuroDiscovery 是后续项目说明所对应的框架，两者的证据按版本阅读。NSD 的数据规格见 [官方在线手册](https://cvnlab.slite.page/p/CT9Fwl4_hc/NSD-Data-Manual)。
