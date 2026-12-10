# 项目开发与维护规范 (`DEVELOPMENT.md`)

本文档面向参与 `cogsci-automation`（`laion-fmri-ai-scientist/`）后续维护与功能扩展的开发者，说明当前系统架构、状态边界、不可违背的安全/工程红线，以及扩展与测试发布规范。

---

## 一、系统总体架构

系统采用**“宿主单一权威状态机 + 异构双模型协作 + 只读隔离沙箱”**的分层设计。模型只提出意图（计划、DAG、代码修改、提交命令），所有权限校验、预算扣减、哈希绑定、沙箱运行与冻结晋升均由 Python 宿主裁决。

```mermaid
flowchart TB
    CLI["reproduce_agent.py<br/>CLI / plan_and_audit / clean_verify"]

    subgraph Control["宿主控制中枢（唯一裁决与状态边界）"]
        HE["host_execution.py<br/>HostExecutionEngine (snapshot / apply)"]
        KC["kimi_coordinator.py<br/>Kimi 协调器（只提意图）"]
        KC <-- "snapshot() / apply(cmd)" --> HE
    end

    subgraph Stores["持久化单一权威状态（_serial_lock 保护）"]
        BD[("beads_host.py<br/>.beads/beads.db<br/>DAG / 状态 / produces")]
        HS[("host_state.json<br/>全局轮数 / 活动 lease / DRAFT·CHECKED")]
        TM[("task_memory.py<br/>双层记忆 / 7 项复杂度诊断")]
        PP[("performance_profiler.py<br/>性能画像 / 瓶颈信号 / 等价基线")]
        FM[("freeze_manifest.json<br/>冻结哈希 + bound_hashes")]
    end

    subgraph Exec["沙箱执行与验证闭环（锁外运行）"]
        SE["staged_execution.py<br/>DeepSeek Worker 会话"]
        TS["task_staging.py<br/>TaskLease / ExecutorToolGateway"]
        SV["stage_validation.py<br/>AST / Δ6 / Δ7 / ReadyForFull"]
        DC["declarative_checks.py<br/>artifact_id + close_check_coverage"]
        PR["primitives.py<br/>只读数据层 / 统计原语 / guards.json"]
        SE --> TS --> SV --> DC
        SV --> PR
    end

    subgraph Governance["独立审阅、发现与报告"]
        SR["stage_review.py<br/>异构审阅 / 事务日志晋升 / 级联 stale"]
        CC["capability_catalog.py + repo_contract.py<br/>资产发现 / 契约切片"]
        RW["report_writer.py<br/>槽位渲染 / 零数字幻觉门禁"]
    end

    CLI -- "锁定计划后启动" --> KC
    CLI -- "独立复跑后生成" --> RW
    CLI -. "clean_verify 失败退回 repair_note" .-> HE

    HE <--> BD
    HE <--> HS
    HE <--> TM
    HE <--> PP
    HE <--> FM
    HE --> CC

    HE -- "dispatch_coder / 续派草稿" --> SE
    TS -. "写回 DRAFT/CHECKED（unlocked 回调）" .-> HS
    SV -. "记录 check 性能" .-> PP
    SE -- "暂停 / blocked / 校验通过" --> HE

    HE -- "submit / invalidate" --> SR
    SR -- "PASS 原子晋升" --> FM
    SR -- "REVISE 写回意见 / stale 级联" --> HE
```

### 核心状态的单一权威来源（Single Source of Truth）

严禁在多个文件中双写同一类权威状态。各持久文件的职责边界严格划分如下：

| 持久化文件 | 唯一权威内容 | 写入方 |
| --- | --- | --- |
| `<run>/.beads/beads.db` | 任务 DAG 拓扑、依赖关系、任务状态（`open`/`in_progress`/`frozen`/`stale`/`blocked`）、`owned_files`、`claims`、`checks`、`produces` | 仅 `beads_host.py`（模型只读视图，AST 禁止访问） |
| `<run>/execution/host_state.json` | 全局已消耗 Worker 轮数、每任务活动 `lease_id`、Attempt 状态（`DRAFT`/`CHECKED`）及检查绑定哈希 | 仅 `host_execution.py`（在 `_serial_lock` 下更新） |
| `<run>/execution/leases/<lease_id>.json` | 租约写集/读集、`base_tree_hash`、`contract_hash`、`stale` 状态、草稿目录路径 | 仅 `task_staging.py` / `stage_review.py` |
| `<run>/execution/freeze_manifest.json` | 已冻结文件清单、所属 `task_id`/`lease_id` 及 `bound_hashes`（含 `test_report_sha256`） | 仅 `stage_review.py`（通过原子事务日志晋升） |
| `<run>/execution/task_memory/<task_id>.json` | 双层任务记忆：`authoritative`（宿主）、`verified_facts`（带文件哈希绑定）、`advisory`（Worker 建议性便签） | 仅 `task_memory.py` |
| `<run>/execution/performance_profile.json` | 各阶段 `check`/`full`/`clean_verify` 耗时、CPU/RSS、缓存命中率与优化基线记录 | 仅 `performance_profiler.py` |

### 任务与租约状态机

```mermaid
stateDiagram-v2
    [*] --> open: propose_task_graph / split_task
    open --> in_progress: dispatch_coder / submit_checked_attempt
    in_progress --> DRAFT: 写入/编辑 staging（自动退回 DRAFT）
    DRAFT --> CHECKED: stage_run_check 通过（绑定 tree/diff/report 哈希）
    CHECKED --> DRAFT: 任意新写入或检查绑定漂移
    CHECKED --> frozen: 异构独立审阅 PASS + 原子晋升
    in_progress --> open: 轮数耗尽（保留草稿）或审阅 REVISE
    in_progress --> blocked: Worker report_blocker
    frozen --> stale: invalidate_task（级联下游全部 stale）
    stale --> open: 重新派发或拆分
```

---

## 二、不可破坏的工程与安全红线

修改任何核心模块时，以下 6 条红线**不得削弱**：

1. **`_serial_lock` 锁纪律（防死锁）**
   - `stage_review._serial_lock(run_root)` 基于进程级 `fcntl.flock`，**不可重入**。
   - 任何已经持有 `_serial_lock` 的路径，内部回调必须调用 `*_unlocked` 版本（如 `demote_attempt_to_draft_unlocked`、`record_attempt_checked_unlocked`、`record_stage_performance_unlocked`）。
   - 所有长耗时操作（LLM API 请求、`bwrap`/`docker` 沙箱执行）必须放在锁外；返回后重新加锁、核对活动 `lease_id` 与哈希，再落盘。
   - **禁止**通过把 `_serial_lock` 改成可重入锁来掩盖嵌套锁缺陷。

2. **异构独立审阅与防自审**
   - `stage_review.assert_heterogeneous_review` 强制生成者与审阅者来自不同主机名、不同模型名、不同模型家族（`kimi` ↔ `deepseek`）。
   - `--lock-and-check` 写出的结构锁（`independent_model_review: false`）不得被 `plan_and_audit()` 当作正式独立审阅结果复用。

3. **沙箱隔离、路径安全与 `guards.json` 保护**
   - 沙箱中 `/code`（`full`/`clean_verify`）、`/inputs/*`、`/stages/*`、`/plan.json`、`/support/primitives.py` 必须只读挂载。
   - 所有文件读取与比较必须拒绝符号链接链（`_assert_no_symlink_chain`）与路径穿越（`..`）。
   - `guards.json` 只能由 `/support/primitives.py` 在沙箱运行期间写入；工具层（`read_file`、`inspect_stage_artifact`、`inspect_artifact`、`declarative_checks`）一律禁止读取或引用 `guards.json`。
   - 严禁绕过 Δ6（反批量/反恒真 `record_analysis_check` AST 审计）和 Δ7（`not_testable` 客观证据 + 独立审阅确认）。

4. **检查覆盖闭合与 `clean_verify` 独立性**
   - 声明式检查必须通过 `declarative_checks.close_check_coverage()` 闭合（预期集合 == 实际执行集合、唯一证据、当前文件哈希匹配），`evaluate_ready_for_full` 只采信当前活动 DAG 且被 `freeze_manifest.json` 点名、且文件哈希匹配 `bound_hashes.test_report_sha256` 的租赁报告。
   - `clean_verify` 必须**始终跳过阶段缓存与优化基线**，从原始只读输入独立重跑全流程。

5. **模块指纹一致性（`stage_modules`）**
   - 新增任何参与宿主执行/验证的 Python 模块，必须将其文件名加入 `reproduce_agent.py` 中 `self.inputs["stage_modules"]`，确保旧运行目录能检测到核心引擎版本变化。

6. **跨平台路径兼容（macOS / Linux）**
   - 凡调用 `path.relative_to(root)`，必须对**两端都先 `.resolve()`**（`path.resolve().relative_to(root.resolve())`），避免 macOS 上 `/var` → `/private/var` 软链接导致 `ValueError`。

---

## 三、扩展功能开发规范

### 1. 反过拟合原则（首要原则）
- **不要为单篇论文写特例逻辑**：禁止在核心引擎中硬编码某篇论文的英文短语匹配、特定任务名分支或单一论文的字段补丁。
- 论文特定的分析流程应体现在 `plan.locked.json` 与 `prompts/`；跨论文共性需求才进入 Python 宿主。

### 2. 新增数据读取或统计原语（`primitives.py`）
- **输入读取器**：统一经 `_resolve_input_asset_file()` 做 `data_access` 授权校验、符号链接拒绝与根目录隔离；禁止 `allow_pickle=True`；读取成功后必须调用 `record_guard("load_input_<type>", ...)` 写入 SHA-256 与 schema 证据。
- **统计原语**：
  1. 在 `primitives.py` 实现纯函数并调用 `record_guard("<test_name>", ...)`；
  2. 注册到 `SUPPORTED_TESTS`；
  3. 同步在 `check_stat_reachability()` 补齐分辨率预检，在 `stage_validation.py` 补齐 `verify_statistical_events()` 映射。

### 3. 新增声明式验证规则（`declarative_checks.py`）
1. 将规则名加入 `DECLARATIVE_RULE_TYPES`；
2. 在 `validate_declarative_checks_spec()` 中补齐参数静态校验（所有 artifact 引用必须过 `_validate_artifact_ref`，自动封禁 `guards.json` 与路径穿越）；
3. 在 `_eval_single_rule()` 实现纯确定性求值，返回 `(passed, message, hashes)`；
4. 规则自动接入 `close_check_coverage()` 覆盖闭合，无需改动 `stage_validation.py` 或 `reproduce_agent.py`。

### 4. 扩展协调器命令或 Worker 工具
- **协调器命令**：必须在 `host_execution.py` 的 `HostExecutionEngine._compute_snapshot()`（`allowed_actions`）与 `apply()` 中统一实现，并在 `kimi_coordinator.py` 的 `COORDINATOR_TOOLS` 同步 schema；不要在 `kimi_coordinator.py` 里绕过 `HostExecutionEngine` 直接改磁盘或 Beads。
- **Worker 工具**：保持 `task_staging.MVP_TOOL_NAMES` 默认集合不变（维持 T04-A 契约测试兼容）；新工具作为可选开关（如 `include_probe_tool`、`include_memory_tool`）注入 `ExecutorToolGateway`。

### 5. 扩展 Task Memory / 复杂度 / 性能信号
- 所有复杂度警报（`task_memory.evaluate_task_complexity`）与性能瓶颈信号（`performance_profiler.evaluate_performance_bottlenecks`）**必须保持纯建议性（advisory）**，不得硬阻塞 `dispatch_coder`、`run_full_pipeline` 或 `clean_verify`，且严禁对 `CHECKED` / `frozen` 任务机械触发拆分警报。

---

## 四、维护、测试与发布工作流

### 1. 分支与工作区管理
- 较大改动在 `.worktrees/<feat-name>` 独立 worktree 中开发，保持主目录 `main` 干净；不要把 `pilot_runs/`、临时报告或本地实验缓存提交进仓库。
- 不要修改已完成的旧测试检出目录或服务器上的历史实验结果目录。

### 2. 三级必跑验证清单（每次提交前）
1. **静态检查（0 警告）**：
   ```bash
   python -m pyflakes <modified_files.py>
   ```
2. **本地快速回归（macOS / Linux）**：
   ```bash
   cd laion-fmri-ai-scientist
   python -m pytest -q test_kimi_coordinator.py test_t03_assembler_and_beads.py \
     test_t05_memory_and_complexity.py test_t05_adapters_and_declarative_checks.py \
     test_t05_perf_and_cross_paradigm.py test_generic_domain_decoupling.py
   ```
3. **Linux 真实沙箱全量 CI（合并/推送 `main` 前必跑）**：
   在带 `bwrap` 的 Linux 服务器临时目录中同步代码并运行全量测试（测试完成后清理临时目录）：
   ```bash
   cd /tmp/<ephemeral_ci_dir>/laion-fmri-ai-scientist
   TEST_BWRAP_RUNTIME=$HOME/pytorch ~/pytorch/bin/python -m unittest discover -s . -p 'test_*.py' -q
   TEST_BWRAP_RUNTIME=$HOME/pytorch ~/pytorch/bin/python -m pytest -q
   ```
   - 必须确认 `test_t06_batch1` 与 `test_kimi_coordinator_multistage_and_split_in_bwrap` 等真实 `bwrap` 测试真正执行并通过（不得因缺沙箱跳过而宣称通过）。

### 3. 提交与缺陷修复规范
- 每个功能修复或缺陷修复必须附带**能复现该问题的回归测试**（如竞态、死锁、哈希篡改、覆盖缺口）。
- 提交信息使用清晰前缀（`feat:`、`fix:`、`refactor:`、`docs:`、`test:`），小步提交，避免将无关重构与缺陷修复混在同一提交中。
