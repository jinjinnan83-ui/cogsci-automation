# 2026-12-08 宿主执行模块收敛与二轮 REVISE 修复审查日志（致 Codex）

- **工作树**：`/Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1`
- **分支 / 基线 HEAD**：`fix/staged-audit-p0-p1` @ `c9a2c4f52c5aca72b6fbc94bcd885477ff718c31`（未提交、未合并、未推送）
- **Codex 复审原文**：[2026-12-08-codex-rereview-of-host-execution.md](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/reviews/2026-12-08-codex-rereview-of-host-execution.md)（结论 `REVISE`）

---

## 1. 对 Codex 复审两项必须修改的落实情况

> Codex 已确认上一轮的两项修改（`submit_verified_checked_attempt` 同一把 `_serial_lock` 内重读 `host_state.json` 并复核全部哈希；`reproduce_agent.py` 已把 `host_execution.py` 加入 `stage_modules`）已落实，本轮**未改动**这两处。

### 意见 1：防止旧 lease 回调（检查成功 / 写入 / 检查失败 / 审核失败）覆盖新 lease
- **实际改动**：
  1. [host_execution.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py#L580-L638)（`record_attempt_checked_unlocked`）：在调用方已持有的 `_serial_lock` 内读取 `attempts[lease.task_id]`；若不存在或 `lease_id != lease.lease_id`，直接返回 `None` 而不写入 `host_state.json`。
  2. [host_execution.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py#L507-L578)（`demote_attempt_to_draft_unlocked` / `demote_attempt_to_draft`）：将 `only_if_same_lease` 默认值从 `False` 改为 `True`，当活动 attempt 已换为其他 `lease_id` 时直接返回 `None`，不重建旧 attempt。
  3. [staged_execution.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/staged_execution.py#L349-L364) 与 [L403-L410](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/staged_execution.py#L403-L410)、[L506-L514](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/staged_execution.py#L506-L514)：
     - `_on_staging_mutated`（在 `dispatch()` 已持 `_serial_lock` 内运行，未二次加锁）显式传 `only_if_same_lease=True` 调用 `demote_attempt_to_draft_unlocked`；
     - `_on_check_completed` 检查失败分支及 `submit_stage_patch` 审阅拒绝分支显式传 `only_if_same_lease=True`；
     - `_finish_unfrozen`（已有 `_serial_lock`）在 `in_progress -> open` 前核对活动 `attempts[tid]["lease_id"]` 仍归属当前 `lease`（或无不同活动 lease）。
- **新增回归测试**：`test_kimi_coordinator.py::KimiCoordinatorTests::test_stale_check_and_mutation_callbacks_do_not_overwrite_newer_lease`  
  - 在 `stage_run_check` 沙箱执行完毕后、`_finish_check_result` 触发 `_on_check_completed` 之前，新 `lease_new` 接管 `host_state.json["attempts"]["final_only"]`；随后继续触发旧 lease 的 `_on_check_completed`、`_on_staging_mutated` 以及显式 `demote_attempt_to_draft` 退回，断言 `attempts["final_only"]` 始终保留 `lease_new`、`status == "DRAFT"` 且不被旧 lease 覆盖。

### 意见 2：`submit_checked_attempt` 失败/被拒后必须在同一把锁内核对活动 lease 再变更 Beads 与 attempt
- **实际改动**：
  - [host_execution.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py#L1200-L1299)（`HostExecutionEngine.apply` 的 `submit_checked_attempt`）：
    1. 提交前在 `_serial_lock` 内复核当前活动 attempt 仍属于该 `lease_id` 且为 `CHECKED`，才将 `open` 转为 `in_progress`；否则直接返回 `ATTEMPT_LEASE_SUPERSEDED` / `ATTEMPT_NOT_CHECKED`。
    2. 当 `submit_verified_checked_attempt` 未返回 `VALIDATED_AWAITING_REVIEW` 时，重新加同一把 `_serial_lock` 并读取 `host_state.json`，仅在活动 attempt 的 `lease_id` 仍等于本次 `lease.lease_id` 时才把 `in_progress` 的 Beads 任务重开为 `open`（若不是 `STALE_LEASE` 再调用无锁变体 `demote_attempt_to_draft_unlocked`）；若已被取代，对 Beads 与 `host_state` 均不做任何改动。
    3. 当 `promote(...)` 审阅未通过（非 `promoted_frozen`）时，同样在同一把 `_serial_lock` 内复核当前活动 attempt 仍属于 `lease.lease_id` 后，再把 Beads 任务从 `in_progress` 改回 `open` 并调用 `demote_attempt_to_draft_unlocked(..., only_if_same_lease=True)`；若已被新 lease 取代，同样完全保留新 attempt 与新任务的 Beads 状态。
- **新增回归测试**：`test_kimi_coordinator.py::KimiCoordinatorTests::test_superseded_checked_submission_preserves_new_attempt_and_beads_status`  
  - Part A：在 `HostExecutionEngine` 校验通过后、`submit_verified_checked_attempt` 加锁前由 `lease_new_a` 接管；断言返回 `ATTEMPT_LEASE_SUPERSEDED`、无旧 `.submission.json`、`host_state` 保持 `lease_new_a`、Beads 保持 `in_progress`。
  - Part B：在 `promote()` 返回 `review_rejected` 期间由 `lease_new_b` 接管；断言 `host_state` 保持 `lease_new_b`（`DRAFT`、无 `last_review`）且 Beads 保持 `in_progress`。

---

## 2. 相对基线 `c9a2c4f` 的文件清单

`git status --short` / `git diff --stat c9a2c4f`：

| 状态 | 文件 | 职责与改动量 |
| --- | --- | --- |
| `??` | `laion-fmri-ai-scientist/host_execution.py` | 统一宿主控制引擎与 `attempt`/`host_state.json`/冻结产物清单 |
| `M` | `laion-fmri-ai-scientist/kimi_coordinator.py` | `+140 / -591`（收缩为 `snapshot -> model -> apply`） |
| `M` | `laion-fmri-ai-scientist/reproduce_agent.py` | `+3 / -2`（`stage_modules` 加入 `host_execution.py`） |
| `M` | `laion-fmri-ai-scientist/stage_review.py` | `+18 / -4`（崩溃恢复先核对并保留有效 `attempt` lease） |
| `M` | `laion-fmri-ai-scientist/stage_validation.py` | `+17 / -2`（`report_filename` 与纯 docstring 豁免） |
| `M` | `laion-fmri-ai-scientist/staged_execution.py` | `+120 / -84`（共享清单、预算预留、`resume_lease`、`±20` 窗口、同 lease 回调保护） |
| `M` | `laion-fmri-ai-scientist/task_staging.py` | `+483 / -230`（`/stages/` 只读、lease 重载、锁内复验 `submit_verified_checked_attempt`） |
| `M` | `laion-fmri-ai-scientist/test_kimi_coordinator.py` | `+1111 / -7`（全部新增专项与回归测试） |

---

## 3. 实际测试命令、通过/失败/跳过数量与 T04-A 诊断证据

### 运行命令（120 秒 Python 超时监控）
```bash
cd /Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist
/opt/anaconda3/bin/python -m pytest -v \
  test_kimi_coordinator.py \
  test_t03_assembler_and_beads.py \
  test_t04a_lease_and_staging.py \
  test_t04b_validation_and_guards.py \
  test_t04c_review_promotion_freeze.py \
  test_t04d_negative_and_stale.py
```

### 统计结果（共 89 项，耗时 4.54s）
- **通过（76 passed）**：
  - `test_kimi_coordinator.py`：**23 passed, 1 skipped**（包含死锁、竞态、旧检查回调不覆盖新 lease、被取代提交保留新 attempt 与 Beads 状态、崩溃同 lease 恢复、零预算提交、三条路径篡改拒绝、`±20`/docstring 与 provenance 全部测试）
  - `test_t03_assembler_and_beads.py`：**7 passed**
  - `test_t04a_lease_and_staging.py`：**4 passed, 2 failed**
  - `test_t04b_validation_and_guards.py`、`test_t04c_review_promotion_freeze.py`、`test_t04d_negative_and_stale.py`：**42 passed, 10 failed**
- **跳过（1 skipped）**：
  - `test_kimi_coordinator.py::KimiCoordinatorTests::test_kimi_coordinator_multistage_and_split_in_bwrap`（本机 macOS 无 Linux `bwrap` / runtime）
- **失败（12 failed —— 下方全部逐项列出，均未声称通过）**：
  1. **2 项 T04-A 失败的实测原样 `error_code` / `failure_summary`**（在同一次测试运行脚本中单独调用 `_tool_submit_stage_patch` 捕获）：
     - `test_t04a_lease_and_staging.py::StageEditBlocksAndPatchTests::test_model_beads_isolation_and_host_scheduled_session_wiring`（`task=task-01-loader`）：  
       `ok=False error_code=SANDBOX_UNAVAILABLE failure_summary='[SANDBOX_UNAVAILABLE] bwrap or unshare is required for isolated stage execution'`
     - `test_t04a_lease_and_staging.py::StageEditBlocksAndPatchTests::test_size_64kb_binary_symlink_deletion_rename_rejections_and_difflib_patch_submission`（`task=task-limits`）：前序负面断言均按预期返回 `STAGING_INTEGRITY_ERROR` / `UNAUTHORIZED_RENAME` / `UNAUTHORIZED_DELETION` / `HOOK_ERR`，最终第 796 行合规提交返回：  
       `ok=False error_code=SANDBOX_UNAVAILABLE failure_summary='[SANDBOX_UNAVAILABLE] bwrap or unshare is required for isolated stage execution'`
  2. **其余 10 项失败**（全部断言/报错输出 `SANDBOX_UNAVAILABLE`）：
     - `test_t04b_validation_and_guards.py`（7 项）：`test_ast_raw_io_primitives_guard_and_table_schema_failures_reject_without_mutating_candidate`、`test_delta6_requires_real_executed_checks_and_blocks_batch_or_constant_padding`、`test_host_difflib_hashes_are_verifiable_and_model_unified_diff_is_rejected`、`test_prerequisite_loader_task_checks_and_strict_beads_readonly_boundary`、`test_proc_pid1_root_and_cwd_cannot_reach_the_host`、`test_smoke_check_is_not_treated_as_full_completeness_and_full_output_enters_clean_verify`、`test_staged_execution_cannot_keep_a_beads_or_host_write`
     - `test_t04c_review_promotion_freeze.py`（2 项）：`test_confirmed_not_testable_clears_the_existing_full_gate`、`test_promoted_tree_passes_existing_clean_verify_contract`
     - `test_t04d_negative_and_stale.py`（1 项）：`test_failed_sandbox_execution_and_reviewer_revise_never_promote`

### 未运行的测试（已更新见第 4 节 Linux CI 实测结果）
1. 第 3 节记录的仅限**本机 macOS**当时未运行的那 6 个测试文件与 Linux 沙箱测试，已于第 4 节在 `hinton` 上补跑全套通过。

---

## 4. Linux CI 全套实测结果（`hinton`，真实 `bwrap` 沙箱）

将最新工作树 `laion-fmri-ai-scientist`（含第 5 节两项 `lease_id` 闭环加固与回归测试）打包至 `hinton` 临时目录 `/tmp/ci-host-exec2-1796728233` 后执行全套测试（测试完成后已删除该临时目录）：

- **运行环境**：`Python 3.10.22`、`bubblewrap 0.4.0`、`pytest 9.1.1`、`TEST_BWRAP_RUNTIME=/nfs/t1/userhome/zzl-jinjinnan/pytorch`
- **命令 1**：
  ```bash
  TEST_BWRAP_RUNTIME=/nfs/t1/userhome/zzl-jinjinnan/pytorch \
    /nfs/t1/userhome/zzl-jinjinnan/pytorch/bin/python -B -m unittest discover -s . -p "test_*.py" -v
  ```
  - **结果**：`Ran 122 tests in 81.581s` → **`OK`**（`RC_UNITTEST=0`，**122 passed, 0 failed, 0 skipped**）
- **命令 2**：
  ```bash
  TEST_BWRAP_RUNTIME=/nfs/t1/userhome/zzl-jinjinnan/pytorch \
    /nfs/t1/userhome/zzl-jinjinnan/pytorch/bin/python -B -m pytest -v
  ```
  - **结果**：**`188 passed, 80 subtests passed in 87.59s (0:01:27)`**（`RC_PYTEST=0`，**0 failed, 0 skipped**）
- **结论**：此前在本机 macOS 因缺 `bwrap`/`unshare` 失败的 12 项（T04-A 2 项 + T04-B 7 项 + T04-C 2 项 + T04-D 1 项）与跳过的 1 项（`test_kimi_coordinator_multistage_and_split_in_bwrap`），以及其余 6 个此前未在本机运行的测试文件（`test_fit_pipeline.py`、`test_llm_retry.py`、`test_plan_repair.py`、`test_primitives.py`、`test_repo_contract.py`、`test_report_writer.py`）和新增两项所有权加固回归测试，在 `hinton` 真实 Linux `bwrap` 环境下已**全部执行且 0 失败、0 跳过**。

---

## 5. 补充加固：晋升清理与普通提交/晋升链路的 `lease_id` 所有权闭环

针对三方补充审计指出的两条潜在竞态路径完成防御性加固（同时保持独立 T04-A/B/C/D 调用与崩溃后 `installed` 恢复契约不受破坏）：

1. **`clear_task_attempts(..., expected_lease_id=...)` 条件清理**：
   - [host_execution.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py#L658-L702) 为 `clear_task_attempts` 增加 `expected_lease_id: str | None = None` 并返回 `bool`；仅当 `attempts[tid]["lease_id"] == expected_lease_id` 时才移除。
   - [host_execution.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py#L1170-L1173)、[L1272-L1275](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py#L1272-L1275) 与 [staged_execution.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/staged_execution.py#L521-L523) 在 `promoted_frozen` 后均传入当前 `lease_id`；`split_task` / `invalidate_task` 保持全清语义。
2. **普通 `submit_stage_patch` 与 `review_promote_and_freeze` 的取代保护**：
   - [host_execution.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py#L640-L655) 提取 `find_superseding_lease_unlocked`（仅当 `host_state.json` 存在且 `attempts[tid]["lease_id"]` 明确指向另一不同 `lease_id` 时返回取代者）。
   - [task_staging.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/task_staging.py#L1940-L1955)（`_tool_submit_stage_patch` 写盘同一把 `_serial_lock` 内）与 [stage_review.py](file:///Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/stage_review.py#L1432-L1447)（`review_promote_and_freeze` 的 `not installed` 分支 `_serial_lock` 内）统一调用该校验，被取代时直接返回 `ATTEMPT_LEASE_SUPERSEDED` 且不写入提交文件或进入审阅；缺 `host_state.json` 的独立 T04 调用与已 `installed` 的崩溃恢复均按原契约放行。
3. **新增回归测试（`test_kimi_coordinator.py`）**：
   - `test_clear_task_attempts_expected_lease_id_preserves_newer_lease_after_promote`
   - `test_submit_stage_patch_and_promote_reject_when_superseded_by_active_lease`
   - 本地快速验证：`python -m pytest -v test_kimi_coordinator.py test_t03_assembler_and_beads.py` → `32 passed, 1 skipped in 3.54s`；`hinton` 完整 Linux CI 见第 4 节（**122 unittest / 188 pytest + 80 subtests 全通过**）。
