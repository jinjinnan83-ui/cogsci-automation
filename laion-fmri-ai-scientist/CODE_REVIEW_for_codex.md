# 代码审查意见（供 Codex 接手）

审查对象：`llm.py`(150) / `primitives.py`(313) / `reproduce_agent.py`(487) / `prompts/`(19)，合计 950 行。
审查日期 2026-11-29。每条给 `文件:行` + 现象 + 修法。已实测的标 `[实测]`。

---

## 0. 交接前必须先改：进度表与真实仓库不符

规范 §2 写「[NOT STARTED / 0% 代码已写]，总目标规模 ~600 行」。实际全部文件已存在、`test_primitives.py` 是唯一缺失项：

| 文件 | 规范 | 实际 |
|---|---|---|
| `llm.py` | ~120 行 · 0% | 150 行 · 已写 |
| `primitives.py` | ~250 行 · 0% | 313 行 · 已写 |
| `reproduce_agent.py` | ~250 行 · 0% | 487 行 · 已写（近 2 倍） |
| `prompts/*` | 待建 | 已写 |
| `test_primitives.py` | 待建 | **不存在** |

`LAION复现Agent架构.md:82` 的「当前仓库仅存在早期草稿 `deepseek_client.py`」同样过时。

**若按现规范交付 Codex，它会从零重写并覆盖现有 950 行。** 先同步进度表，并把「~600 行」改成真实值或注明会超。

---

## 一、工程极简度

### M1 [好] 砍掉的四刀都对
去掉 AST 审计器、200 次 MC 校准环、SQLite、跨运行零误差比对 —— 方向正确。两处额外收益应写回规范：
- **以 `clean_verify/` 产出为唯一正式真值**（`reproduce_agent.py:394-418`）：根治复跑微差，优于"定容差"。
- **report 数字由程序从 `results.csv` 拼入**（`444-447`）：数值同源从"事后比对"变为"构造保证"。

### M2 950 行零测试 = 零验证
`test_primitives.py` 是唯一未写文件，但它才是"能写成 assert 的绝不交给 LLM"的成立前提。以下全是零依赖纯函数，测试成本最低：
`validate_plan`、`load_results`、`relative_file`、`file_map`、`_stat_resolution`、`_tail_probability`、`holm_adjust`、`paired_inference`。
**极简 = 最小可验证单元，不是最少文件。**

### M3 工具面过小，反而降低效率
`reproduce_agent.py:26-32` 只有 `list_files/read_file/write_file/run_check/run_experiment`，无 `bash`、无增量编辑。
后果：① 无法执行 `python -c "print(x.shape)"`，数值管线只能盲调；② `write_file` 全量覆盖 + `read_file` 限 181 行，改长文件中间一行要整篇重抄，24 轮预算大半耗在重抄。
**修法**：加受限 `bash`（cwd 锁 `/code`，无网络）+ `edit`（old/new 字面替换），约 +25 行。

### M4 死代码
- `primitives.py:31-33` `run_fingerprint` 无调用者；`canonical_sha256`(25-28) 仅被它使用。
- `primitives.py:188-202` TOST power 积分（~15 行）结果只写入 record，不参与任何判定。

### M5 `reproduce_agent.py` 混了六种变化速率
路径白名单 / 资产哈希 / Docker 调用 / 工具分发 / 三步流程 / 报告渲染同处一类。唯一值得拆的是 Docker 封装（~50 行 → `sandbox.py`），因为它可以脱网单测。

---

## 二、边界完备性

### C1 [实测·致命] 「多重校正 × 可达性」算了但不拦
`primitives.py:146-149` 的拦截条件只比对 `minimum_raw_p >= alpha`；`minimum_first_rank_holm_p` 与 `first_rank_holm_reachable`（205-206 行）计算后丢弃。

```
输入 mantel, n=5, two-sided, family_size=6, decision=significance
输出 first_rank_holm_reachable=False, blocking_issues=[]   ← 放行
```

这是规范 §5.1 白纸黑字要求拦截的头号场景。**修法**：`decision=="significance" and not record["first_rank_holm_reachable"]` 也计入 `blocking_issues`。

### C2 [致命] 「强制调用原语」「必跑 preflight + 打乱归零」零执行机制
`reproduce_agent.py:20` 仅 import `atomic_json / check_stat_reachability / sha256_file`。
全仓 grep：`run_preflight_guards`、`load_and_split_laion`、`structured_permutation`、`blind_vlm_classify` 在 runner 中出现 **0 次**。
且 `primitives.py:298-313` `run_preflight_guards` 所有检查均为可选 kwarg，只传 `prediction` 时仅校验 `std > 1e-7`；**打乱标签归零根本不在该函数内**。

后果：不 import primitives、手搓统计的 agent 可通过全部检查 —— `dispatch` 的通过条件仅「`smoke.csv` 存在且列名含 `claim_id, metric, value`」（`339-345`）。

**修法**：`run_check` 额外要求产出 `/out/guards.json`（记录实际调用的原语名 + preflight 结果 + 打乱归零实测值），runner 断言其覆盖 plan 声明的 `statistics[*].test` 集合。

### C3 [致命] 白名单只覆盖 `--asset`；`--paper`/`--figure` 无限制，且 `--asset` 是黑名单式
`reproduce_agent.py:160-167` 的守卫只在 `for entry in args.asset` 内，`args.figure`、`args.paper` 仅做哈希不做路径限制。
`--asset` 的守卫为「禁 ROOT / 禁 ROOT.parents / 禁 output / 禁 REVISION_ROOT」，挡不住兄弟目录：

```
--asset ref=/Users/isa/Desktop/认知科学自动化/LAION复现参考   # 可过
--figure /Users/isa/Desktop/认知科学自动化/上下文备份.md      # 可过，且不校验后缀
```

而规范宣称这是「正向白名单」。**修法**：新增 `--allow-root PATH`（评测侧签发，如 `$REVISION_ROOT/data`），断言所有 `--paper/--figure/--asset` 的 `resolve()` 均在其下。

### C4 [重伤] `shards/<code_sha256>/` 未实现，断点续跑不成立
`reproduce_agent.py:336` `directory = self.work / uuid.uuid4().hex` —— 每次尝试新随机目录，永不复用。
"不混新旧分片"靠"永不复用"实现，代价是分片复用与续跑的收益归零：第 20 轮崩溃 = 全量重跑。

### C5 [重伤] 审计轨迹只记成功，不记失败
`plan_and_audit` 中 REVISE 的 reviewer 意见只进内存变量 `feedback`（`264`），从未落盘；`audit.json` 仅在 PASS 时写（`261`）。
三次全挂后仅剩 `failure.json` 一句 reason。**要评「系统会不会被正确打回」，唯一证据就是 REVISE 记录** —— 现在审计器本身不可审计。
**修法**：每次 reviewer 调用无条件 `atomic_json(root/f"audit.attempt-{i}.json", audit)`。

### C6 [重伤] `design_resolution` 不存在
全仓 grep 为 0。规范 §3 step3.3 要求区分「高功效零效应 `not at all`」与「n=5 分辨率不足 `unclear`」，但程序不向 reviewer 提供任何分辨率证据，只能靠 LLM 猜。

### C7 [重伤] 数字禁令使 n=5 双轨报告无法表达
`reproduce_agent.py:436` `re.search(r"(?<!\w)[+-]?\d+(?:\.\d+|%)", summary)` 禁止 summary 出现任何数字。
但规范要求报告「同向被试计数 + 精确 p（注明下限）+ Fisher-z」。`paired_inference` 返回 `positive/negative/p_exact/p_t`，却无机制要求其进入 `results.csv`；即便进入也被该正则拦截。
**修法**：允许 `results.csv` 承载 `metric ∈ {effect, ci_low, ci_high, n_positive, p_exact, p_t_holm}` 的显式行，数字仍由程序插入，只是从"黑名单禁数字"改为"白名单允许统计量"。

### C8 [中等] 失败时不产出 report.md
`main` 的 except（`474-482`）只写 `failure.json`。而 `复现规范` §4.2 与架构 §2 均要求「保留已验证子结果、未完成项写入局限性」。step2 成功 / step3 失败时 `results.csv` 全在，却无人汇总。
**修法**：失败路径也尝试渲染一份含「已完成步骤 / 阻塞原因 / 未完成项 = technical_failure」的报告。

### C9 [中等] 缺 Dockerfile
`--runtime` 要求预构建镜像 tag，仓库无构建来源。零人工运行下属于未定义依赖。

### C10 [中等] 跨被试池化未"同报两版"
`primitives.py:271` `within_roi_demeaned` 是布尔开关：True 时只返回去均值结果。规范要求"自动同时输出 pooled 与 within_roi_demeaned"。**修法**：返回 `{"pooled": ..., "within_roi_demeaned": ...}` 两个 effect 与两个 p。

### C11 [中等] 其它
- `primitives.py:110` test 平均硬编码 `np.random.default_rng(0)`，未纳入四类种子（val 用 `1000+seed`）。违背 C4 种子解耦。
- `reproduce_agent.py:210` `max_tokens=min(4096, remaining)` 把"剩余总预算"当"单次输出上限"；`remaining=1~10` 时会输出截断 → JSON 解析失败。应 `max(256, min(4096, remaining))`，且预算阈值改为 `remaining < 512`。
- `reproduce_agent.py:268` 容器超时取 `seconds - elapsed`，可能只剩几秒；应为执行阶段预留（如总预算 80%）。
- `paper_text`（`61-71`）依赖外部 `pdftotext`；缺失时应在启动阶段预检，否则每次运行都 technical_failure。
- `inputs`（`171-187`）未含 `base_url`，更换同一模型名的不同部署不触发「Run inputs changed」。

---

## 三、分工实现

### D1 [重伤] 审计反馈回灌被审者 = 审查标准泄露
`plan_and_audit` 把 reviewer 的 `blocking_issues` 原文塞进 kimi 的 user 消息（`264`）。第二轮起 kimi 在**迎合审查者**而非独立设计 —— 模型族隔离做到了，**信息流没隔离**。
**修法**：回灌只给维度编号（如「E5 不通过」），不给 reviewer 原话；或限制第 2 轮只允许字段级修补、不允许重建主张。

### D2 [重伤] reviewer 看不到 `laion_spec.md`
`reproduce_agent.py:255` 只传 `{paper, plan, preflight}`。而 `expert_checklist.md` 第 3、4 条要求核对「数据、刺激、脑区与模型的实际覆盖」「预处理顺序与目标响应尺度」—— 这些事实全在 spec 内，reviewer 手上没有。
**修法**：user 消息加入 `self.spec`。

### D3 [重伤] checklist 缩水，唯一有效的措辞锁丢失
架构文档 §3.1 的 E1–E6 含「TOST 未显著只能说 *did not establish equivalence*」「置换块 3!^5 / 5! / n!」「triu(k=1)」；实际 `prompts/expert_checklist.md`(12 行) 这些具体项全删，只剩「分析单位、指标、聚合和置换结构，多重校正、可达显著性与等效界」。
而 `grade` 由 deepseek 给（`429-435`）—— **六级评级与措辞边界的唯一执行点随之消失**。
**修法**：至少在 checklist 终审段保留「等效性检验未显著时禁止表述为 showed non-equivalence」与六级词表映射两句。

### D4 [重伤] kimi 审自己生成的图
`422-428`：图由 kimi 写的代码产出，再由 kimi 视觉核对，违反「生成 ≠ 审计」。
**修法（二选一）**：① 明写「视觉通道无第二模型，仅作排版核对，不作数值可信度证据」；② 改为确定性：要求绘图脚本产出 `figure_manifest.json`（面板 → claim_id/metric/value），runner 断言其与 `results.csv` 逐行一致（约 +10 行），把软检查换成硬检查。

### D5 [中等] 异构检查只比模型名
`reproduce_agent.py:200-201` 仅比较 `model.lower()`。同模型名 + 不同 base_url（不同厂商）可过；同名不同版本亦可过。
**修法**：比较 `(urlsplit(base_url).hostname, model)` 并断言 host 不同。

### D6 [中等] `blind_vlm_classify` 整条未实现
全仓 grep 为 0。规范 §5.2 与架构 §3.2 均列出，实际不存在，图审直接看图、无 UUID 洗牌。

### D7 [中等] 两次 reviewer 调用共用混合 checklist
`prompts/expert_checklist.md` 前半讲审计划、后半讲终审（「终审以干净重跑的结果表...」），但 `255`（审 plan）与 `430`（给 grade）都整份注入。应按调用注入对应段落。

### D8 [中等] 角色设定被弱化
规范要求 reviewer「固定扮演认知神经科学专家兼计算机科学家」；实际 system 仅为「# 独立方法及报告审核」。角色设定缺失会降低审查严格度。

---

## 四、仅需先修三处

1. **进度表同步真实状态**（否则 Codex 会重写整个仓库），并把「~600 行」改为实际值。
2. **`check_stat_reachability` 接上 `family_size`**（`primitives.py:146`）—— 规范头号卖点当前空转。
3. **`run_check` 增加 `guards.json` 断言**（C2）—— 否则 C1–C6 全部只是文档。

---

## 五、已验证不成立的一条（避免误改）

曾怀疑 `_stat_resolution` 对双侧 `exact_sign_flip` 的下限（0.0625）与实际 `_tail_probability` 不一致。实测 5/5 全同向时 `paired_inference` 返回 `p_exact = 0.0625`，与声明自洽，两处实现一致。**不是 bug，不需修改。**
