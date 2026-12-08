## 结论：REVISE

我阅读了审查日志，并核对了基线 `c9a2c4f` 上的未提交代码。**有两项必须先修：**

1. **`CHECKED` 提交存在校验与写入之间的竞态。** [host_execution.py](/Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/host_execution.py:1184) 在锁外读取并校验 attempt；[task_staging.py](/Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/task_staging.py:1979) 又在锁外校验 staged tree、报告和输出，直到第 2073 行才加锁写提交记录。两次校验之间若有成功编辑，attempt 会退回 `DRAFT`，但提交路径没有在锁内复核这一状态及绑定。这不符合约定的“返回后重新加锁、校验 lease 与哈希，再提交结果”。**最小修复：**在写提交记录的同一把 `_serial_lock` 内，重新读取当前 host state，确认该 lease 仍为 `CHECKED`，并复核 staged tree、diff、检查报告及输出绑定。

2. **新宿主模块未进入 provenance 指纹。** [reproduce_agent.py](/Users/isa/Desktop/认知科学自动化/.worktrees/staged-audit-p0-p1/laion-fmri-ai-scientist/reproduce_agent.py:927) 的 `stage_modules` 未列入 `host_execution.py`。宿主控制逻辑变化因此不会改变该项输入指纹。**最小修复：**将文件加入清单。

其余设计要点在静态审查中相符：Beads schema 未改，`host_state.json` 用于宿主控制状态；恢复路径复用现有 `lease_id`；冻结产物共用清单和哈希校验，worker 文本读取与沙箱挂载保留不同权限；TaskLease 默认窗口为 ±2，staged 派发显式用 20；派发上限由宿主计算为 `min(worker_turns, global_remaining)`。`_serial_lock` 仍是非重入 `flock`；写入回调调用 unlocked 变体，而 `on_check_completed` 从未持该锁的检查路径调用带锁函数。

**测试证据的边界：**日志所列 68 passed、12 failed、1 skipped 在数量上自洽，但工作树中没有可供独立核对的原始 pytest 输出。我没有重跑测试或启动完整复现，因此不能确认 12 个失败全是 `SANDBOX_UNAVAILABLE`，也不能据此排除行为回归。接受前应补针对上述竞态、崩溃后同 lease 恢复、零预算提交及三条产物读取路径篡改拒绝的专项测试，并在 Linux 沙箱环境验证。日志列出的其余测试尚未运行，不能算通过；±20 窗口和 docstring 豁免的细分测试可随专项回归补齐。