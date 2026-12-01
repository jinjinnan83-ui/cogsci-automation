# LAION 单篇论文自动复现 Agent

输入指定论文、可选图表和官方代码、只读 LAION 数据及预算。一次运行交付锁定计划、冻结代码、干净复跑结果、审计报告与按需绘制的图表。更长期的多论文探索使用同一个命令行入口。

## 三步运行流程

1. **规划与审定。** Kimi 从论文提取待检验主张，为每项主张锁定主指标与所需数据。对照、检查、统计方法、随机种子和图表按设计声明。Python 校验数据边界，并对内置检验做统计分辨率与容量预检。DeepSeek 审计划及适配，审核通过后锁定 `plan.locked.json`。
2. **实现与执行。** Kimi 使用六个通用工具列目录、读文件、写文件、增量编辑、跑小样本检查和全量实验。通过小样本检查的同版代码才可跑全量。沙箱离线执行，计划和资产只读，分片按代码摘要保存。
3. **干净复跑与终审。** 空输出目录和空分片目录重新执行冻结脚本。Python 校验每项主张的指标和对照，允许用 `not_testable` 行说明无法检验的原因。有图表时 Kimi 检查排版，DeepSeek 根据冻结分析代码、正式结果和守卫记录判断科学结论。程序从正式 CSV 渲染报告数值。终审通过后写入 `completion.done.json`，续跑凭它核对计划、代码、报告和产物。

`llm.py` 共用 API 客户端，`primitives.py` 提供统计、数据和脑模型推理，`reproduce_agent.py` 负责顺序编排。两个提示词只放通用规则和数据事实。历史审查与验收材料留在 `reviews/` 和评测目录。

## 上下文与续跑

首次规划读取论文、项目规范和资产。规划修订分为两阶段闭环：① **逐项本地规则校验**：Python 全量检查 Schema、数据边界与统计下限（零 token）；任一条目报错时，仅调用反馈小模型（DeepSeek `deepseek-v4-flash`，复用 `DEEPSEEK_BASE_URL` 和 `DEEPSEEK_API_KEY` 并关闭深度思考）读取该报错与对应局部字段，翻译为简短修订指令交由 Kimi 返回局部补丁；合并后回到本地全量检查，直至所有条目全部合规（全部合规后小模型退场，不再通读整份计划）。② **整份独立科学审查**：本地全检通过后，独立推理审查大模型（`DEEPSEEK_MODEL`，如 `deepseek-reasoner`）通读整份计划与论文原文；若返回 `REVISE`，直接将定位到字段的阻塞项交给 Kimi 做局部修改或 `claims.append` 追加（不经过小模型），合并后再次过本地全检与独立审查大模型，直至 `PASS` 锁定 `plan.locked.json`。未被退回的主张全程由代码逐项比对保护原值与顺序（如十条退回两条，下一版必保留原八条加修订两条；遗漏主张只追加不重写）。不可检验的主张也须进入正式 `claims` 以便结果表逐条登记原因。规划中的完整草案与待修意见原子写入 `planning.state.json`，重启时从该状态继续，锁定计划后删除。规划修订无固定轮数上限，服从 `--seconds` 和 `--tokens` 全局预算。

每项主张使用短指标 ID，检查也使用短 ID。实现代码按锁定 ID 记录结果和检查，完整描述放在计划或报告中。

执行阶段把完整工具轨迹原子保存到 `execution/transcript.json`（原始回复和工具结果），并绑定锁定计划和运行输入。发给模型的是另一份请求视图。`folded_until` 之前的已闭合回合做原位折叠：保留 assistant 的 id、name、`reasoning_content` 和 `tool_calls` 骨架；超过 1,024 字符的 `arguments` 收成仍可被 `json.loads` 的短 JSON；超过 400 字符的工具结果收成一行摘要。读文件的摘要只留路径、行范围和原文字符数。检查和实验的摘要留退出码、日志文件名，以及最多 1,200 字符的报错或日志摘录，因为执行工具读不到沙箱日志。折叠只取决于该回合自己，已经折过的前缀不会因为后来的写文件而改写。`folded_until` 之后的回合保持原文。未闭合的回合（工具结果还没齐）不进入请求，也不推进游标。

游标只增不减，并写回 transcript，续跑时恢复。是否折叠看的是即将发送的那份视图：用上一请求的 `prompt_tokens / 字节数` 乘这份视图的字节数；没有 `prompt_tokens` 时改用字节数 / 4，并在 `usage_totals.prompt_tokens_missing` 里记一次。估计值达到高水位 `EXEC_PROMPT_HIGH`（42,000）时，一次性把更早的已闭合回合往低水位 `EXEC_PROMPT_LOW`（22,000）折，最近一个已闭合回合保持原文。折完仍可能高于低水位，因为思考链不折叠，而且循环停在「只留最近一回合」。这两个数是选定的运行点，不是测得的窗口大小。kimi-k3.1-pro 的上下文窗口没有文档；已记录的成功请求下界是 64,871 token。从上一请求结束到构建下一请求的墙钟，或这一回合全部工具耗时之和，达到 `EXEC_CACHE_TTL_FOLD_SECONDS`（280 秒）时，同样把除最近一个已闭合回合以外的历史折掉。280 秒落在「约 204 秒仍命中、约 388 秒已丢失」这个未闭合区间里，是阈值不是测得的 TTL。每次请求把 `prompt_tokens`、缓存 token（字段缺失不算 0）和账单等效值写入该回合。账单等效值按未缓存 token 加 0.1 倍缓存 token 计算，0.1 来自审查 15 的计价假设，不是发票。供应商以 context length 拒绝时，传输层抛出 `LLMContextLimit`，不把 `max_tokens` 减半；执行循环先折掉更早的回合并保留最近一回合的原文，视图仍被拒绝时才折最近一回合。发送前检查工具配对：带 `tool_calls` 的 assistant 之后必须按相同顺序紧跟对应的 tool 消息，不能有孤儿 tool。

`--context-bytes` 仍被解析，以免旧命令失败，但不再每步改写一条 `Folded N` 摘要。`write_file` 的 `content`、`edit_file` 的 `old` 和 `new` 超过 8,000 字符时工具直接返回错误，与 `read_file` 单次正文上限相同。已锁定且指标名仍是长句的历史计划，只有显式传入 `--legacy-identifiers` 才会跳过短标识符校验。单次源码读取最多返回 8,000 字符，并标记截断。

中断后按原参数和 `--output` 目录启动，会从已保存的执行回合和 `folded_until` 继续。已记录结果的工具调用不会重放。中断时正在执行的工具可能已经写入文件，续跑会告知模型先检查现状。若已达到 `--turns` 上限，调整累计回合上限后可继续。运行输入或版本变化时使用新目录。历史运行没有保存的对话无法恢复。

规划审查核对论文节选、计划及其适用性。终审核对冻结代码、正式复跑结果与锁定计划。终审范围写入 `report.md` 和 `final_audit.json`。

## 响应来源与运行边界

- 服务器默认只读挂载 `~/projects/revision/laion_bundle`。它提供 25,052 张 RGB 刺激、图像 ID，以及预计算的 ResNet-50、CLIP 和 DINOv2。启动校验所有图像 ID 的顺序和矩阵形状，并把可用性写入 `inputs.json` 供规划、执行和审核。通过 `load_stimuli(image_ids)` 分批取像素，通过 `load_features(kind, image_ids)` 直接取特征。
- 挂载精简数据包或其他兼容布局时，可指定 `--allow-root LAION_BUNDLE --asset laion=LAION_BUNDLE` 覆盖默认路径。主分析协议 `main` 覆盖 V1v、FFA1、EBA、PPA。面孔与 legacy 协议使用各自的数据口径。
- 服务器存在 `~/projects/revision/laion_individual_bundle` 时，规划 Agent 自动获得脑模型能力，也可用 `--asset brain=PATH` 和 `--allow-root PATH` 指定兼容权重目录。目录包含 LAION Individual 五位被试 × 四个 ROI 的 20 份 checkpoint。规划 Agent 根据论文选择实测、模型或两者。选择模型时才校验权重内容，执行和复跑沙箱也按锁定计划挂载。
- `predict_roi(images, roi)` 接收 RGB、uint8、形状为 `(N,227,227,3)` 的图像，返回五头逐图预测的等权平均。生成、选择及预处理刺激的策略由论文和计划决定。模型预测的结论需要标明证据范围。
- 只做描述性分析可省略统计检验。库外方法可在计划中标记 `custom`，说明方法、分析单位和判定规则，由 DeepSeek 核对冻结实现与结果。图像特征等不使用脑响应的分析使用 `response_source=none`。不可检验的主张用带理由的记录交付。
- 当统计检验受限于样本量、输入或精确枚举规模时，计划需声明可行的估计方式或如实登记不可检验。无显著效应的有效结果照常交付。

## 命令行入口

```text
python reproduce_agent.py PAPER --output RUN_DIR --runtime PYTHON_ENV \
  --backend bwrap --allow-root PAPER_DIR --seconds SECONDS --tokens TOKENS
```

若需指定其他兼容的脑模型权重路径，追加 `--allow-root BRAIN_BUNDLE --asset brain=BRAIN_BUNDLE`。GPU 运行追加 `--gpu`。接口读取两家模型的 `BASE_URL`、`API_KEY`、`MODEL` 环境变量。代码和输入变更后，新运行使用新输出目录。支持的运行环境、最新验收证据及剩余边界见 [第 06 轮评审](reviews/2026-11-30-06-V1终审续跑与Individual脑模型接入.md)。
