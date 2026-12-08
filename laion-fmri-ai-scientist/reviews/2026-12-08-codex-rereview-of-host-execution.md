## 结论：REVISE

上一轮两项必须修改已落实：[task_staging.py](/Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/task_staging.py:1991) 在写提交证据的同一把 `_serial_lock` 内重读 `host_state.json`，确认 lease 仍为 `CHECKED`，并复核 staged tree、生成的 diff、检查报告、contract slices 和输出；锁内拒绝路径没有再次加锁。[reproduce_agent.py](/Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/reproduce_agent.py:927) 也已将 `host_execution.py` 加入指纹。

**仍需修复旧 lease 覆盖新 lease 的路径：**

1. [host_execution.py](/Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py:590) 的 `record_attempt_checked_unlocked` 在检查完成后直接写入 `attempts[task_id]`，没有确认当前活动 attempt 仍属于该 lease。检查运行期间若新 lease 接管，旧检查回调可将新 attempt 覆盖为旧 lease 的 `CHECKED`。[staged_execution.py](/Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/staged_execution.py:349) 的写入、检查失败及审核失败回调也以默认参数退回 `DRAFT`，同样可能重建旧 attempt。**最小修复：**各回调在已有锁内核对活动 `lease_id`；不一致时拒绝或忽略旧结果，且不得替换当前 attempt。补一个旧检查晚于新 lease 完成的回归测试。

2. [host_execution.py](/Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py:1215) 虽以 `only_if_same_lease=True` 保护了失败后的 *host state*，却仍在未核对 lease 的情况下把 `in_progress` Beads 任务改为 `open`。旧提交返回 `ATTEMPT_LEASE_SUPERSEDED` 后，可能把新 lease 正在执行的任务重开。**最小修复：**在同一把锁内核对当前活动 lease 后再转换任务状态；增加被取代 lease 提交失败的测试，同时断言新 attempt 和 Beads 状态均保留。

专项测试确实覆盖了提交前退回 `DRAFT`、崩溃后同 lease 恢复和零预算提交。产物测试的断言从 `tampered` 改为 `diverged|tampered` **没有掩盖放行**：`search_code` 的目录哈希校验先抛出 `LeaseViolationError`，测试随后仍分别断言 coordinator 读取和冻结目录解析拒绝篡改。三条读取路径均被执行；报错文案并不相同。

原始 pytest 输出为 **12 failed、74 passed、1 skipped**。其中 10 个失败的断言或错误信息明确显示 `SANDBOX_UNAVAILABLE`；另两个 T04-A 失败只显示 `ok` 为 false，输出没有打印其 `error_code`，所以“12 个全部由缺少 bwrap/unshare 导致”**无法仅凭这份输出核实**。这 12 项及跳过项均不能算通过，需在 Linux 沙箱环境验证；本轮没有重跑测试或完整复现，也没有修改文件。其余所列设计约束在静态审查中未见偏离。