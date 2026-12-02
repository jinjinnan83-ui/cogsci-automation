# T04-A Cursor 验收：租约、Read/Write Set、暂存与五个 MVP 工具

- 裁决：**ACCEPT**
- **T04-A 可以通过。** 本轮只做验收：两份实现保持附件字节，没有开始 T04-B、T04-C、T04-D，没有合并 PR #4 或 PR #5，没有启动新的 wang2023 或完整复现。
- 验收时钟：2026-12-02 08:19:12 Asia/Shanghai（UTC+8）。指定复跑与独立探针都在这一时钟之前的同一会话里完成。
- 起点是 `cursor/t03-assembler-beads-e4a5` = `77f09894ae373c91c7d0cd21a6374b41e40b1849`（PR #5）。审阅分支是 `cursor/t04a-lease-staging-review-2a21`，PR 基线是这条 T03 分支，不是 `main`。
- 对照的就是附件字节，两份都放在 `laion-fmri-ai-scientist/`：
  - `task_staging.py`，1569 行，68162 字节，SHA256 `4a389cfd332856bed619460aa7fd0d74fdcf2f4d8377519a5c60842471c9279a`
  - `test_t04a_lease_and_staging.py`，885 行，40575 字节，SHA256 `ed5c0cddfc959e720161bf17d09847f7e590fcceaa940a94445d286834d1ce3b`
- 已验收 T02/T03 文件在本分支上的 SHA256 与 T03 ACCEPT 记录一致：
  - `repo_contract.py` `a2ada27d082fa19ae3a2ef75f76a42745c9a269c7f8e09aa7579a4c4b75dcd17`
  - `test_repo_contract.py` `9650a2d40dc8196fe743ccc370cdad8a469ee326fb20c8eae305c4be73721e9a`
  - `prompt_assembler.py` `339154eb6a036ac474a9eab6353ea4260e5ea6fff0df177707af2eb65a1fa8fd`
  - `beads_host.py` `4d39ffceb8e166c63b137dcaf6a860d0f1b02998fb6727380eea3acf806ee68f`
  - `test_t03_assembler_and_beads.py` `015579482fd65af0f95c316669434ddf059adbc684f54606b238fd430ddeeab5`
- `reproduce_agent.py` 没有被修改，也没有引用 `task_staging`。
- 没有把实现者的说明文字或所附 `t04a_independent_rerun_0806` 日志当作充分证据。下面的判断来自这两份代码、它们的测试，以及验收时另写的探针。探针没有进入提交。

---

## 1. 复跑

工作目录是仓库根。解释器是 Python 3.12.3。前三条带 `-W error`，与 T03 验收的跑法一致；`test_llm_retry` 按既有命令不带 `-W error`。四次都是 `OK`，`-W error` 没有把任何警告变成失败。

```text
PYTHONPATH=laion-fmri-ai-scientist python3 -W error -m unittest discover -s laion-fmri-ai-scientist -p "test_t04a_lease_and_staging.py" -v
# Ran 6 tests in 0.163s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -W error -m unittest discover -s laion-fmri-ai-scientist -p "test_t03_assembler_and_beads.py" -v
# Ran 7 tests in 0.459s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -W error -m unittest discover -s laion-fmri-ai-scientist -p "test_repo_contract.py" -v
# Ran 14 tests in 0.333s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -m unittest discover -s laion-fmri-ai-scientist -p "test_llm_retry.py" -v
# Ran 6 tests in 0.007s  OK
```

所附日志声称 2026-12-02 08:08:05 Asia/Shanghai 在作者机器上同样是 6、7、14、6 且全部 `OK`。本次复跑的计数和结论与该日志一致，耗时不同。以本次复跑为准。

6 个 T04-A 测试覆盖：租约不能自扩权、工具面只有五个、Read Set 与 `/inputs/` sidecar、宿主判断新建和 `allow_overwrite`、`base_file_hash` 与 ±2 精确匹配、重叠编辑、64KB、二进制、符号链接、删除和重命名、`difflib` 提交且 `promoted`/`frozen` 为假、SQLite Beads 与只读视图。

---

## 2. 实现者事后三处修复

交付字节里这三处都在，而且和测试、探针一致。

1. **64KB 文案。** `stage_edit_blocks` 先检查本批 `new_text` 的字节数，再检查改完后的整文件。探针里把 65536 字节的单行再追加 `extra`，异常文本就是 `Batch new_text payload (65540 bytes) exceeds cap (65536 bytes)`，暂存哈希不变。另一条用 3 字节的 `a` → `abc` 去撑破已经正好 64KB 的两行文件，异常文本含 `exceeds module cap`，哈希同样不变。测试分别用这两条正则。上限本身会拒绝，失败不会留下半截写入。
2. **切片列表转回元组。** `prepare_scheduled_task_session` 只把「两个字符串组成的列表」转成元组，其它形状原样交给 `assemble_prompt`。`prompt_assembler.py` 的 SHA256 没有变。直接把 `[["laion_spec", "section:3"]]` 交给 `assemble_prompt` 仍然是 `ValueError: Invalid slice spec`。Beads 导入后，元数据里的五条切片都是两元素列表，第一条是 `["repo_contract", "symbol:load_metadata"]`。再把 `[["primitives", "lines:1-30"]]` 交回 `prepare_scheduled_task_session`，T03 原文仍在：`Selector 'lines:1-30' on primitives.py is forbidden`。这次失败没有写 `prompt_manifest.json`。
3. **`submit_stage_patch` 的函数名。** 当前成功路径调用的是 `normalize_candidate_path`。源码里没有 `norm_candidate_path(`。本次交付字节里看不到修复前的那一版；能确认的是现在这条路径会生成真实 unified diff。探针和单元测试都拿到了 `ok=True`、`stage_status=STAGED_DIFF_READY`，以及含 `--- a/upstream_loader.py` / `+++ b/...` 的 diff 文件，`diff_sha256` 等于该文件的 `sha256_text`。

---

## 3. 租约、读写集和五个工具

宿主经 `create_task_lease` 签发租约。模型角色和直接构造 `TaskLease` 都会被拒绝。租约带 Write Set、`allow_overwrite` 子集、候选树与 `/inputs/` 的 Read Set、`file_map` 得到的 `base_tree_hash`、锁定契约的 `contract_hash`，以及 `execution/staging/<task_id>/<lease_id>/`。`allow_overwrite` 超出 Write Set 时，租约创建失败。

不可自扩权有两层。普通赋值、删除和映射写入会被挡住。`object.__setattr__` 改槽位后，每次 `dispatch` 都按落盘 `lease_sha256` 复核。探针又把内存和落盘记录一起改成同一份新摘要，使 `verify_integrity()` 通过；网关仍因初始快照不一致拒绝，错误文本含 `diverged`。Write Set 外的 `execution/leases/evil.json` 不会写到真实租约目录旁边。

五个工具的名字是 `read_file`、`search_code`、`stage_write_file`、`stage_edit_blocks`、`submit_stage_patch`。schema JSON 是 2503 个字符。`write_file`、`edit_file`、`run_check`、`run_experiment`、`read_validation_report`、`bash` 都不在清单里，`dispatch` 会拒绝。写入只落在暂存目录。稳定 `candidate/` 在创建、覆盖、编辑和提交之后字节不变。

`stage_write_file` 是否新建只看路径在不在 `base_file_map`。模型传入 `is_new`、`create`、`overwrite`、`allow_overwrite` 会被拒绝。没有 `allow_overwrite` 时不能整文件覆盖上游文件；本租约新建且不在基准树里的文件可以反复覆盖。嵌套路径 `sub/helper.py` 只出现在暂存目录。

`stage_edit_blocks` 拒绝 `expected_range_hash`，并在写入前比较整文件 `base_file_hash`。`old_text` 必须在声明行的 ±2 行窗口内整行精确命中一次。0 次、2 次、空白变体和 CRLF 都拒绝，而且不改文件。窗口是按声明区间的两端各 ±2 行收束的，所以把单行 `old_text` 配上 `start_line=1, end_line=12` 仍然是 0 次命中。十行以外的相同文本不参与这次唯一性判断，近处那一次可以应用，远处重复行保持原样。这符合「窗口内唯一」，不是全文件唯一。

非重叠的三处编辑自下而上一次应用。探针把结果与手工拼出的全文逐字节比较，包括行数变多的那一处，二者相同，返回的 `staged_file_hash` 等于文件字节的 SHA256。重叠编辑在写入前拒绝，原文件哈希不变。用过的旧 `base_file_hash` 会得到 `StaleBaseHashError`。

Read Set 与 `plan.data_access` 要同时通过。Read Set 外的候选文件读不到，`search_code` 也搜不到它的标记。`inputs/...` 和 `/inputs/...` 都能读 JSON sidecar、CSV 和单文件资产，并返回整文件哈希。探针把计划收紧成只声明 `stimuli/task-images_metadata.csv` 后，该 CSV 仍可读，同资产下已写入 Read Set 的 `private_notes` sidecar 被 `data_access` 拒绝，搜索也不返回其中的标记。`response_source=measured` 时 brain 资产不可读。二进制扩展名、NUL、控制字节和符号链接会被拒绝。

`read_file` 单次最多 400 行，返回文本最多 8000 字符，同时仍返回整文件哈希。探针读一份 36000 字符的暂存文件，返回正好 8000 字符且 `truncated=true`；从第 300 行再读可以得到后续短行。这个上限挡住大段原文进入提示。单行长于 8000 字符时，单次回读拼不出整行 `old_text`；模型若还保留自己上一轮写入参数，仍可以用那份全文。正常短行源码不受这个限制。

默认 Beads 后端仍是 `open_host_beads(..., backend="sqlite")` 的 `_SqliteBeadsBackend`。本闸没有把 `bd_cli` 当成真实 `bd`。执行网关拒绝 `HostBeadsStore`，会话只交出 `BeadsReadOnlyView`。`.beads` 不能进入 Read Set 或 Write Set。`prepare_scheduled_task_session` 使用任务元数据里的 `owned_files` 作为 Write Set。示例切片是 `symbol:`、`manifest:`、`column:`、`section:3`、`claim:`。组装出的提示是 4592 字符，含 `load_metadata` 和主张 C1，不含 `lines:2-63` 或 `lines:1-62`。

直接交给 T03 组装器的 `("laion_spec", "lines:2-63")` 仍能组装，本次探针里提示是 4440 字符。T04-A 没有为这条缝再加字符上限，也没有放宽 T03 的形状检查。交付的任务切片示例没有使用这条选择子。

---

## 4. `submit_stage_patch` 停在本闸

成功结果固定是 `promoted=False`、`frozen=False`、`pending_gates=["T04-B:validation_and_tests", "T04-C:review_and_promotion"]`，状态名是 `STAGED_DIFF_READY`。diff 由宿主 `difflib.unified_diff` 生成并写入租约目录，只作审计。提交后候选树字节与提交前相同，暂存树里的修改还在。

失败返回内联 `failure_summary`。默认上限 800 字符；超长钩子细节会被截成正好 800 字符并带 `...[truncated]`。空补丁是 `EMPTY_PATCH`。暂存区里 Write Set 外的改动是 `WRITE_SET_VIOLATION`。删除和重命名分别是 `UNAUTHORIZED_DELETION` 和 `UNAUTHORIZED_RENAME`。这些路径都不改 `candidate/`。

`task_staging.py` 里没有 `subprocess`、`ast.parse`、`shutil.move`、`run_experiment` 或 `worktree`。`post_stage_validator` 默认是 `None`，成功返回值不会因此变成已验证或已晋升。测试只用它制造一条超长失败摘要。`prepare_scheduled_task_session` 只会把就绪任务转到 `in_progress`。提交之后 Beads 状态仍是 `in_progress`。

`reproduce_agent.py` 仍是旧执行环，里面还有 `write_file`、`edit_file`、`run_check` 和 `run_experiment`。本闸把它留在未接线状态是合适的：现在接进旧环，有机会在五个工具之外继续跑实验。`prepare_scheduled_task_session` 是可调用的宿主入口，返回 `{lease, gateway, prompt, tools, beads_view}`。探针里的运行目录没有因此出现候选树里的新实现文件，也没有启动容器或复现。

---

## 5. 行数和令牌

1569 行对应的是本闸要求的表面：路径与纯文本拒绝、租约摘要、隔离暂存、五个工具、`/inputs/` 与 `data_access`、编辑窗口，以及不启动运行的宿主接线。`file_map` 在本地按 POSIX 相对路径重新实现，避免导入会拉起旧执行器的 `reproduce_agent.py`。对照该文件第 94–103 行的算法，嵌套路径和非 ASCII 文件名的映射一致。导入 `reproduce_agent.py` 会连带导入需要 `scipy` 的 `primitives.py`；本环境没有 `scipy`，因此没有为了对照而去导入执行器。

模型侧增加的提示量是有界的。五个工具 schema 约 2503 字符。授权窄切片的一次组装是 4592 字符。单次读取最多 8000 字符，搜索默认最多 50 条、每条最多 240 字符。成功的 `submit_stage_patch` 返回哈希和文件清单，不把 diff 正文放回工具结果。这些限制降低的是大文件进入提示的机会。没有看到第二套审查、晋升或测试执行器。

`guard_model_tool_call` 仍扫描参数文本。`dispatch("sqlite3", {})` 因为不在五个工具内被拒绝。`stage_write_file` 写入 `import sqlite3` 会在落盘前被这条既有扫描拒绝；`def load_metadata()` 可以写入。这是 T03 工具边界的延续，会挡住含 `sqlite3` 这个词的源码，不会挡住本仓库正常的加载代码。

---

## 6. 留给后续闸门的事项

这些不推翻 ACCEPT。

- `prepare_scheduled_task_session` 在组装前提前调用 `transition_task(..., "in_progress")`。`primitives` 的 `lines:1-30` 仍被拒绝，清单也不写，但任务状态已经变成 `in_progress`。用合法切片再调一次可以完成会话。这里没有模型侧的无效循环，也没有放宽 T03。
- `reproduce_agent.py` 仍未接线。接线点是 `prepare_scheduled_task_session`。旧环还保留会启动运行的工具，所以这道接线可以继续等。
- `read_file` 的 400 行 / 8000 字符，以及 64KB 写入上限，代码已经执行。它们仍然是可配置起点，还没有用真实模型调用标定。
- 基准树在租约期间变化时，提交返回 `BASE_TREE_DRIFT`。重新开租约或变基的流程不在本闸。
- `submit_stage_patch` 接受 `note`，成功记录里不保存它。
- `.beads/beads.db` 对宿主操作系统用户仍可写。模型侧拿到的是只读视图和五个工具。
- `transition_task(..., "frozen")` 仍不绑定审查哈希。本闸没有调用它。审查绑定仍属于 T04-C。
- `backend="bd_cli"` 仍不是已验证的 Beads CLI。本闸默认路径是 SQLite。

---

## 7. 结论

**ACCEPT。T04-A 可以通过。不要据此开始 T04-B。**

租约由宿主签发，Write Set、Read Set、基准树哈希、契约哈希和隔离暂存目录绑在一起；模型改内存或连同落盘摘要一起改，工具调用仍进不了扩大后的权限。五个工具只写暂存树。新建与否由基准树决定。编辑校验整文件哈希，在 ±2 行内做唯一精确匹配，拒绝模糊和空白修正，不重叠的修改自下而上一次应用并返回新的 `staged_file_hash`。64KB、二进制、符号链接、未授权删除和重命名会失败，失败不改候选树。`submit_stage_patch` 只生成 `difflib` 审计 diff 和不超过 800 字符的失败摘要，`promoted` 与 `frozen` 保持为假。

T02 与 T03 的已验收字节没有变。T03 仍拒绝两元素列表和 `primitives` 的 `lines:`。本闸示例用的是 `section:`、`symbol:`、`manifest:`、`column:` 和 `claim:`。`reproduce_agent.py` 未接入旧执行环，宿主入口本身不启动复现。

本审阅 PR 到此为止。不要为了放行 T04-B 而合并它，也不要合并 PR #4 或 PR #5。
