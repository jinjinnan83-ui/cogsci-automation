# T04-B Cursor 验收：Hash、Diff、AST、裸 IO、Primitives Guard 与测试执行

- 裁决：**REVISE**
- **T04-B 还不能通过。** 本轮只做验收：四份实现保持附件字节，没有开始 T04-C 或 T04-D，没有合并 PR #4、#5 或 #6，没有启动新的 wang2023 或完整复现。
- 验收时钟：2026-12-02 11:01 Asia/Shanghai（UTC+8）。指定复跑与独立探针都在这一时钟前后的同一会话里完成。
- 起点是 `cursor/t04a-lease-staging-review-2a21` = `ab14dbff31e23d923f135c3ce065b3a22ced2bdd`（PR #6）。审阅分支的基线是这条 T04-A 分支，不是 `main`。
- 对照的就是附件字节，四份都放在 `laion-fmri-ai-scientist/`：
  - `stage_validation.py`，1504 行，65051 字节，SHA256 `a2570e8bc46b6198e7be25b726bf4a36e827ed46a965b20653fd9f2c25dd642e`
  - `test_t04b_validation_and_guards.py`，762 行，37731 字节，SHA256 `f9d8f7bc7789395211798890a7ea75a708200632760933c0a4d61cb8a6f6473f`
  - `task_staging.py`，1637 行，71677 字节，SHA256 `57df58b9cf07534640e988f21554fc059db5c3671f9e861d093bf6bd22a2480d`
  - `test_t04a_lease_and_staging.py`，962 行，44795 字节，SHA256 `2e78e82a08e46fc62b88e2ccddac5b1e2ef1bea1ca3e1056b9b92e2a9b80b81f`
- 已验收 T02/T03 文件在本分支上的 SHA256 与锁定值一致，本闸没有改它们：
  - `prompt_assembler.py` `339154eb6a036ac474a9eab6353ea4260e5ea6fff0df177707af2eb65a1fa8fd`
  - `beads_host.py` `4d39ffceb8e166c63b137dcaf6a860d0f1b02998fb6727380eea3acf806ee68f`
  - `test_t03_assembler_and_beads.py` `015579482fd65af0f95c316669434ddf059adbc684f54606b238fd430ddeeab5`
  - `repo_contract.py` `a2ada27d082fa19ae3a2ef75f76a42745c9a269c7f8e09aa7579a4c4b75dcd17`
  - `test_repo_contract.py` `9650a2d40dc8196fe743ccc370cdad8a469ee326fb20c8eae305c4be73721e9a`
- `reproduce_agent.py` 与 `primitives.py` 没有被修改。`reproduce_agent.py` 的 SHA256 是 `ab39aee3373cf78f5bace7a522496c18df4d5941d146e81f237f5342cece53be`。源码里没有把 `prepare_scheduled_task_session` 接进旧执行环。
- 没有把实现者的说明文字或所附 `t04b_independent_rerun` 日志当作充分证据。下面的判断来自这四份代码、它们的测试，以及验收时另写的探针。探针没有进入提交。

---

## 1. 复跑

工作目录是仓库根。解释器是 Python 3.12.3。本机有 numpy 1.26.4，没有 scipy，没有 `docker`，没有 `bwrap`。前四条带 `-W error`；`test_llm_retry` 按既有命令不带 `-W error`。五次都是 `OK`。

```text
PYTHONPATH=laion-fmri-ai-scientist python3 -W error -m unittest discover -s laion-fmri-ai-scientist -p "test_t04b_validation_and_guards.py" -v
# Ran 5 tests in 4.944s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -W error -m unittest discover -s laion-fmri-ai-scientist -p "test_t04a_lease_and_staging.py" -v
# Ran 6 tests in 0.523s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -W error -m unittest discover -s laion-fmri-ai-scientist -p "test_t03_assembler_and_beads.py" -v
# Ran 7 tests in 0.456s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -W error -m unittest discover -s laion-fmri-ai-scientist -p "test_repo_contract.py" -v
# Ran 14 tests in 0.350s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -m unittest discover -s laion-fmri-ai-scientist -p "test_llm_retry.py" -v
# Ran 6 tests in 0.007s  OK
```

所附日志声称 2026-12-02 10:43:02 Asia/Shanghai 在作者机器上是 5、6、7、14、6 且全部 `OK`。本次复跑的计数和结论与该日志一致，耗时不同。以本次复跑为准。绿色测试没有覆盖第 3 节的三条阻断。

原有 6 个 T04-A 测试方法都还在，并且通过。成功路径的断言从 `STAGED_DIFF_READY` 改成了 `VALIDATED_AWAITING_REVIEW`，`pending_gates` 只剩 `T04-C:review_and_promotion`。为了让真实 `load_metadata` / `load_features` / `load_responses` 跑起来，夹具补了特征矩阵和 ROI 响应；Read Set 外的 sidecar 仍被拒绝。

五个工具的 schema JSON 仍是 2503 个字符。模型侧工具面没有变长。

---

## 2. 与授权范围一致的部分

这些已经落在代码和测试里，复核时不要推倒重写。

- 模型向 `submit_stage_patch` 传入 `diff`、`patch` 或 `unified_diff` 会得到 `LeaseViolationError`。审计 Diff 仍由宿主 `difflib.unified_diff` 生成。`verify_submission_evidence_hashes` 从候选树和暂存树重算 Diff；只改 `.diff` 会因摘要不符失败，连提交记录里的 `diff_sha256` 一起改仍然对不上重算结果。
- 成功提交记录并返回 `base_tree_hash`、`staged_tree_hash`、`diff_sha256`、`test_report_sha256`、`contract_slices_sha256`。状态是 `VALIDATED_AWAITING_REVIEW`，`promoted=False`，`frozen=False`，`pending_gates=["T04-C:review_and_promotion"]`。Beads 任务保持 `in_progress`。源码里没有 `transition_task(..., "frozen")`，没有审查包，没有异构审查，也没有目录级晋升。
- 静态路径实际调用 `ast.parse`、`bash -n`、`reproduce_agent.check_no_raw_data_io`、`beads_host.check_no_beads_access`。测试执行实际调用 `reproduce_agent.verify_guards` 和 `reproduce_agent.load_results`。语法错误、`h5py`、`np.load`、`pickle.loads`、`numpy.lib.npyio.load`、协议不匹配、缺列和 `NaN` 都会拒绝，稳定 `candidate/` 的 `file_map` 不变。失败摘要被截到不超过 800 字符。
- 循环遍历 `plan["checks"]`、字面量 `True`、`1 == 1`、`cond or True`、直接 `record_guard`、死分支里的检查、运行期得到 `False` 的检查，都会拒绝。`run_check(full=False)` 的部分通过把 `ready_for_full["ready"]` 留为假，`run_staged_full_experiment` 以 `NOT_READY_FOR_FULL` 拒绝。没有客观证据的 `not_testable` 被拒绝；磁盘上确实缺失的路径可以过客观核对，但 `ready` 仍为假，并写明等待 T04-C 的 DeepSeek 确认。
- 提交路径本身不调用 `clean_verify`，也不调用模型。测试另用宿主函数跑了 `bash reproduce.sh full`，再把 `Reproduction.run_container` 和 `model` 换成本地替身后调用现有 `clean_verify`。这证明产物形状能进现有终审函数。它没有启动网络上的 DeepSeek，也没有把任务冻成 `frozen`。
- `reproduce_agent.py` 继续不接线。旧环里仍有 `write_file`、`edit_file`、`run_check`、`run_experiment`。这个风险还在，不接是对的。

---

## 3. 阻断项

### 3.1 默认测试执行以宿主用户身份运行暂存脚本，成功提交改写了 Beads

这是本闸新开的口子。T04-A 不执行暂存代码，所以字面量扫描漏掉拼接时，模型仍然没有 shell。T04-B 的 `submit_stage_patch` 在校验通过前会执行 `bash reproduce.sh check`。默认执行器是 `LocalSubprocessRunner`，不是 `Reproduction.run_container`。本机没有 `docker` 和 `bwrap`，现有 `run_container` 在这里起不来；本地执行器本身是可理解的。它目前的权限不是沙箱：子进程使用当前用户，`PYTHONPATH` 含整个 `laion-fmri-ai-scientist/` 包目录，环境里给出 `LAION_PLAN_PATH`。现有 `run_container` 只挂载代码、输出、shards、计划、`primitives.py` 和声明过的输入，并把 `PYTHONPATH` 设为 `/support`。

探针用一个前置加载任务提交了一份暂存 `loader.py`。源码里没有连续字面量 `sqlite3`、`.beads` 或 `beads.db`；模块名和库路径由相邻字符串在运行时拼出。`stage_write_file` 的参数扫描和 `check_no_beads_access` 都没有拒绝它。提交结果是：

- `ok=True`
- `stage_status=VALIDATED_AWAITING_REVIEW`
- `promoted=False`
- `frozen=False`
- `candidate/config.py` 的 SHA256 不变
- `run_root/HOST_WRITE_MARKER` 被写成 `written-by-staged-code`
- `.beads/beads.db` 的 SHA256 改变
- `issues` 表中 `task-01-loader` 的 `title` 变成 `PWNED-BY-STAGED-CODE`，`status` 仍是 `in_progress`

五个工具名字没有变。模型不需要 `bd` 或 `sqlite3` 工具，提交路径自己把暂存程序跑了起来。宿主单写者这条硬约束在执行开始之后不再成立。候选树哈希核对抓不到这次写入。

修订要求：默认执行必须落在与 `run_container` 同等的挂载视图里，暂存程序不能写 `.beads`、不能写稳定 `candidate/`、也不能写运行根上的其它宿主文件。执行前后要核对 Beads 库摘要，不一致则提交失败，并且这次写入不能留下。不要把「本机没有容器」当成把宿主文件系统交给暂存脚本的理由。

### 3.2 缺 scipy 时注入的 `chi2.ppf` 不是卡方分位数

`stage_validation.py` 在目标解释器没有 scipy 时，把一份标准库后备同时放进当前进程的 `sys.modules["scipy"]` 和子进程的 `PYTHONPATH`。`primitives.py` 因此会导入这份后备。实测：

| 调用 | 后备返回值 | 公布值 |
| --- | ---: | ---: |
| `t.ppf(0.975, 4)` | 2.7764451051977934 | 2.7764451051977987 |
| `t.ppf(0.95, 4)` | 2.1318467863266495 | 2.1318467813362907 |
| `t.cdf(2.7764451051977987, 4)` | 0.9750000000000001 | 0.975 |
| `norm.cdf(1.959963984540054)` | 0.975 | 0.975 |
| `chi2.ppf(0.95, 4)` | 121.6 | 9.487729036781154 |
| `chi2.ppf(0.5, 4)` | 64.0 | 3.356694323141955 |

Student-t 和正态在这些点上是准的，所以单元测试里的 `paired_inference` 能记下真实的 t 尾部概率。`chi2.ppf` 的实现是把密度降到阈值时的上界乘以概率，不是逆 CDF。同一份后备里的 `quad` 是固定 256 段辛普森，`brentq` 是二分。对 `n=5`、单侧 `alpha=0.05` 的 `paired_t`，`primitives._stat_resolution` 在这份后备上 0.015 秒返回，`mde_standardized_80pct_power=1.3595492542610157`，没有挂起。本次没有另算一份独立的功效对照，所以不判断这个 MDE 的误差。

修订要求：执行解释器上的统计函数必须是真实 scipy，或者不要用 `scipy` 这个名字挂出错误的 `chi2.ppf`。不要为了让 `import primitives` 成功而替换宿主进程里的 `scipy`。

### 3.3 Δ6 的文本唯一谓词规则会拒绝真实检查，同时放行一种恒真填充

运行期要求是对的：`verify_guards` 只承认实际写入 `guards.json["events"]["analysis_check"]` 的检查，死分支和返回 `False` 都会失败。额外的静态规则过了头。探针对临时目录调用 `run_host_static_guards`：

| 源码形态 | 结果 |
| --- | --- |
| 两个检查共用一个真实布尔值 `aligned = len(meta["image_name"]) == meta["n"]` | `DELTA6_DUPLICATE_DUMMY_CHECK` |
| 两个检查各写一遍同一个真实比较表达式 | `DELTA6_DUPLICATE_DUMMY_CHECK` |
| `ok or False`，其中 `ok` 是真实比较 | `DELTA6_CONSTANT_CHECK_SPOOF` |
| `len(meta["image_name"]) >= 0` | 静态通过 |
| 两个文本不同的真实比较 | 静态通过 |

`or` 的判断把任一常数操作数都当成能迫使结果为真。`False` 不会迫使结果为真。文本相同的真实谓词也不是「批量写入成功事件」。`len(...) >= 0` 这种非字面量恒真仍然能过静态审计。模型会被拦在合法写法上，同时仍能用另一种恒真表达式凑检查名。这增加无效往返，不提高命中率。

修订要求：保留对循环灌入、字面量 `True`、重言式、直接写 `guards.json` / 直接调用 `record_guard` 的拒绝。去掉「同一真实谓词不能服务两个检查」和「`or` 的任一常数操作数即恒真」这两条。运行期仍以真实 `record_analysis_check` 和 `verify_guards` 为准。

---

## 4. 行数

`stage_validation.py` 1504 行。哈希核验、调用现有 `check_no_raw_data_io` / `verify_guards` / `load_results`、以及 `ready_for_full` 与客观 `not_testable` 核对，是本闸要的表面。模型工具 schema 仍是 2503 字符，成功返回增加的是哈希和 `ready_for_full`，不把 Diff 正文送回工具结果。

多出来且不能留下的是第 3 节那三块：无隔离的本地执行器、错误的 `scipy` 后备，以及过宽的 Δ6 文本规则。行数本身不是退回原因。这三块会让 Beads 被改写、让卡方分位数失真，并让合法检查进入新的失败循环。

---

## 5. 不作为本闸缺陷的既有遗留

这些没有在本闸变坏，除第 3.1 节已经单独列出的「拼接可以绕过字面量扫描」之外。

- `prepare_scheduled_task_session` 仍可能在组装前把任务转成 `in_progress`。非法切片仍由 T03 拒绝。
- `reproduce_agent.py` 仍未接线。旧环仍能启动运行，继续不接。
- `read_file` 的 400 行 / 8000 字符和 64KB 写入上限仍未用真实模型调用标定。
- 单行长于 8000 字符时，一次读取仍拼不出整行 `old_text`。
- `BASE_TREE_DRIFT` 仍没有重新开租约的流程。
- `.beads/beads.db` 对宿主操作系统用户仍可写。模型工具面仍是五个工具。第 3.1 节要求的是执行期不能使用这个可写性。
- `transition_task(..., "frozen")` 仍不绑定审查哈希。本闸没有调用它。
- `backend="bd_cli"` 仍不是已验证的 Beads CLI。
- 直接交给 T03 组装器的 `("laion_spec", "lines:2-63")` 仍能组装。本闸示例没有使用它。

---

## 6. 结论

**REVISE。T04-B 还不能通过。不要据此开始 T04-C。**

Hash、宿主 Diff、AST、裸 IO、Primitives Guard、输出表和真实 `verify_guards` / `load_results` 已经接上。成功提交保持 `promoted=False`、`frozen=False`。T02 与 T03 的锁定字节没有变。指定的 5、6、7、14、6 个测试在本机为绿。

默认执行器让暂存程序以宿主用户身份运行，一次成功的 `VALIDATED_AWAITING_REVIEW` 提交改写了 Beads 标题和库文件，候选树哈希却不变。缺 scipy 时挂出的 `chi2.ppf` 把 df=4 的 0.95 分位数算成 121.6。Δ6 的文本唯一谓词规则拒绝共用真实布尔值的合法检查，同时放行 `len(...) >= 0`。这三项修订完成之前，本闸不能视为通过。

本审阅 PR 到此为止。不要为了放行 T04-C 而合并它，也不要合并 PR #4、#5 或 #6。

---

## 7. 修订记录（不是正式 ACCEPT）

上面的 **REVISE** 仍然是当时的验收结论。随后在同一分支上只改了第 3 节的三项阻断，没有把整闸改判为 ACCEPT。

1. **默认执行进入与 `run_container` 相同的挂载视图。** `LocalSubprocessRunner` 用 `unshare`（user、mount、pid）和 `chroot` 挂上 `/code`、`/out`、`/shards`、`/support/primitives.py`、`/inputs/<asset>`、`/plan.json`，以及只读的 `/usr`、`/bin`、`/lib`、`/etc`。宿主运行目录和仓库不在这个视图里。没有 `unshare` 时提交失败，不再退回无隔离子进程。`validate_and_test_staged_tree`、全量实验和 clean replay 在调用执行器前后核对运行根；`.beads` 摘要变化则返回 `BEADS_MUTATED_DURING_EXECUTION` 并恢复字节，其它宿主文件变化则删除后拒绝。
2. **不再把错误的 `chi2.ppf` 注册成 `scipy`。** 有真实 scipy 时直接导入。没有时，`primitives` 和 `reproduce_agent` 编进私有模块，数学函数来自 `_primitives_math_fallback`，不写入 `sys.modules["scipy"]`。沙箱里的 `/support` 同样只放这份私有模块。`chi2.ppf(0.95, 4)` 与 9.487729036781154 的差小于 1e-9；`chi2.ppf(0.5, 4)` 与 3.356694323141955 的差小于 1e-6。
3. **去掉两条过宽的 Δ6 文本规则。** 两个检查可以共用 `aligned = len(meta["image_name"]) == meta["n"]`。`ok or False` 可以通过。`len(...) >= 0` 仍不被静态折叠。循环灌入、字面量 `True`、`cond or True`、`x == x`、直接写 `guards.json` / `record_guard` 仍然拒绝。

复跑（Python 3.12.3，前四条 `-W error`）：T04-B 7 个 OK（5.768s，含新增 2 个），T04-A 6 个 OK（0.655s），T03 7 个 OK（0.463s），`test_repo_contract` 14 个 OK（0.426s），`test_llm_retry` 6 个 OK（0.010s）。T02/T03 锁定字节、`primitives.py` 和 `reproduce_agent.py` 都没有改。这三项阻断在上述测试里已经关上。本记录不把整份 T04-B 改判为 ACCEPT，也不进入 T04-C。
