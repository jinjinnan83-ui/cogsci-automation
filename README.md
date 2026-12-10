# LAION 自主认知神经科学复现 Agent (`cogsci-automation`)

面向 LAION-fMRI（并支持显式挂载其他只读数据束）的单篇认知神经科学论文自动复现系统。系统由**异构双模型**协作完成：规划与独立审查、动态多阶段任务拆解、沙箱隔离执行、冻结晋升、独立干净复跑（`clean_verify`）以及防数字幻觉的实证报告生成。

```mermaid
flowchart TB
    Inputs["输入：论文 PDF/MD + 图表 + 只读资产 /inputs/*"]

    subgraph Phase1["阶段一：规划与独立科学审查闭环"]
        direction TB
        Plan["Kimi 规划器"] --> Gate1{"宿主校验<br/>validate_plan / preflight"}
        Gate1 -- "Schema/统计不通过" --> Repair["局部 Schema Repair"] --> Plan
        Gate1 -- "通过" --> PlanRev["DeepSeek 独立规划审阅"]
        PlanRev -- "REVISE（带字段定位）" --> Plan
        PlanRev -- "PASS" --> Locked["锁定 plan.locked.json + audit.json"]
    end

    subgraph Phase2["阶段二：宿主中枢驱动的动态 DAG 与多闭环执行"]
        direction TB
        State[("持久化权威状态<br/>Beads DAG / host_state<br/>task_memory / freeze_manifest<br/>performance_profile")]
        Host["宿主执行引擎 HostExecutionEngine<br/>snapshot() / apply()"]
        Coord["Kimi 协调器<br/>（读 snapshot，提命令）"]

        State <--> Host
        Host -- "状态锚点 + 复杂度/性能信号" --> Coord
        Coord -- "propose / split / invalidate" --> Host

        subgraph WorkerLoop["单任务编码与沙箱校验内闭环（TaskLease）"]
            Worker["DeepSeek Worker<br/>编辑 staging 草稿"] --> Check["真实 bwrap/Docker check<br/>AST / Δ6 / Δ7 / 声明式检查"]
            Check -- "失败 → 退回 DRAFT + 记录记忆" --> Worker
            Check -- "通过 → CHECKED（绑定哈希）" --> Submit["提交审阅"]
        end

        Host -- "dispatch_coder（可续派同一草稿）" --> Worker
        Worker -- "轮数用尽暂停 / report_blocker" --> Host
        Host -- "submit_checked_attempt（0 轮收尾）" --> Submit

        Submit --> CodeRev["Kimi 异构独立代码审阅"]
        CodeRev -- "REVISE → 意见写回草稿" --> Host
        CodeRev -- "PASS → 原子晋升并冻结" --> Host

        Host -- "全部任务 frozen → run_full_pipeline" --> Full["全量拓扑执行 full<br/>+ close_check_coverage"]
        Full -- "某阶段失败 → invalidate_task 级联 stale" --> Host
    end

    subgraph Phase3["阶段三：独立干净复跑与实证报告"]
        direction TB
        Clean["clean_verify<br/>跳过缓存从原始输入重跑"] --> FinalRev["独立终审 + 图表核验"]
        FinalRev -- "PASS" --> Report["report_writer 槽位渲染<br/>零数字幻觉门禁 → report.md"]
    end

    Inputs --> Plan
    Locked --> Host
    Full -- "全量通过 → finish_execution" --> Clean
    FinalRev -- "失败 / REVISE → repair_note 退回修复" --> Host
```

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `laion-fmri-ai-scientist/` | 核心运行器与测试套件（主入口 `reproduce_agent.py`） |
| `laion-fmri-ai-scientist/prompts/` | 规范与审查清单（`laion_spec.md`、`expert_checklist.md`、`generic_neuro_spec.md`、`generic_checklist.md`） |
| `laion-fmri-ai-scientist/primitives.py` | 沙箱内唯一受信任的数据读取、阶段产物交换、统计原语与 `guards.json` 记录层 |
| `laion-fmri-ai-scientist/host_execution.py` | 宿主统一状态机（`snapshot/apply`）、预算控制、持久化租约与冻结产物清单 |
| `laion-fmri-ai-scientist/kimi_coordinator.py` | Kimi 动态任务规划、拆分、派发与收尾协调器 |
| `laion-fmri-ai-scientist/staged_execution.py` | DeepSeek Worker 会话管理与阶段执行 |
| `laion-fmri-ai-scientist/stage_validation.py` | 静态 AST / Shell 守卫、Δ6 反作弊检查、Δ7 `not_testable` 证据与 `ReadyForFull` 门禁 |
| `laion-fmri-ai-scientist/stage_review.py` | 异构独立审阅、原子晋升、冻结清单与失效级联传播 |
| `laion-fmri-ai-scientist/declarative_checks.py` | 声明式产物约束与 `artifact_id` 覆盖闭合（`close_check_coverage`） |
| `laion-fmri-ai-scientist/task_memory.py` | 双层持久化任务记忆、7 项动态复杂度诊断与 `split_task` 草稿继承 |
| `laion-fmri-ai-scientist/performance_profiler.py` | 阶段性能画像、瓶颈反馈与数值等价门禁 |
| `laion-fmri-ai-scientist/report_writer.py` | 零数字幻觉槽位校验报告生成器 |
| `DEVELOPMENT.md` | [项目开发与维护规范](DEVELOPMENT.md)（系统架构、状态边界、安全红线、扩展与测试发布流程） |

---

## 一、环境要求与接入其他环境运行

### 1. 宿主机要求
- **操作系统**：**Linux**（生产运行必需，需要 `bwrap` 或 `docker` 做只读沙箱隔离；macOS 仅适合编辑代码与跑非沙箱单元测试）。
- **Python**：3.10+（推荐独立 Conda / Mamba 环境，**不要**把仅含软链接的薄 `.venv` 直接传给 `--runtime`，详见常见错误 #2）。
- **隔离后端（二选一）**：
  - **`bwrap`（推荐，无 root 权限）**：安装 `bubblewrap`（如 `apt install bubblewrap` 或系统预装 `/usr/bin/bwrap`）。
  - **`docker`**：宿主机可用 `docker` 守护进程，使用 `laion-fmri-ai-scientist/Dockerfile` 构建镜像。
- **PDF 解析（当输入论文为 `.pdf` 时必需）**：安装 `poppler-utils` 以提供 `pdftotext` 命令。

### 2. 准备 Python 运行时环境

#### 方案 A：Linux + `bwrap`（无 root 服务器推荐）
创建一个自包含的 Conda/Mamba 环境（所有依赖与 `python` 实体二进制均在该目录内）：

```bash
conda create -y -p ~/laion-runtime python=3.10
~/laion-runtime/bin/pip install --no-cache-dir \
  numpy scipy scikit-learn pandas matplotlib pillow h5py nibabel pytest
# 如需 GPU / predict_roi 脑编码器预测，额外安装对应 CUDA 版本的 PyTorch 与 torchvision：
# ~/laion-runtime/bin/pip install torch torchvision
```

运行测试与主程序时，将该环境根目录传给 `--runtime ~/laion-runtime --backend bwrap`。

#### 方案 B：Docker
```bash
cd laion-fmri-ai-scientist
docker build -t laion-scientist:latest .
```
运行时传入 `--runtime laion-scientist:latest --backend docker`。

### 3. 数据资产挂载与目录隔离
系统使用**正白名单**（`--allow-root`）控制可访问路径，并禁止挂载目录内包含参考答案/跨数据集污染条目（如 `paper_source`、`LAION复现参考` 等）。

- **LAION 数据束默认自动挂载**（`--domain laion_fmri` 或默认 `auto` 未传非 LAION 资产时）：
  - 若宿主机存在 `~/projects/revision/laion_bundle`，自动挂载为 `/inputs/laion`；
  - 若存在 `~/projects/revision/laion_individual_bundle`，自动挂载为 `/inputs/brain`。
- **在其他机器上显式指定数据路径（推荐）**：
  ```bash
  --allow-root /data/papers \
  --allow-root /data/laion_bundle \
  --asset laion=/data/laion_bundle \
  --asset brain=/data/laion_individual_bundle
  ```
- **挂载自定义/非 LAION 只读数据**：
  只要传入非 LAION 的 `--asset NAME=PATH`（或显式 `--domain generic`），宿主不会再静默挂载本地 LAION/brain 数据束，沙箱内通过 `primitives.load_input_*` 读取 `/inputs/<NAME>/...`。

---

## 二、API 接入方法

系统通过标准 OpenAI 兼容接口（`POST <BASE_URL>/chat/completions`）调用两个**异构模型**。

### 1. 必选环境变量
启动前必须导出以下 6 个环境变量：

```bash
# 角色 1：Kimi（默认负责：规划、DAG 协调、阶段代码独立审阅、终审、报告撰写）
export KIMI_BASE_URL="https://api.moonshot.cn/v1"
export KIMI_API_KEY="sk-your-kimi-key"
export KIMI_MODEL="kimi-k2.5"

# 角色 2：DeepSeek（默认负责：计划独立审阅、Schema 修复、阶段代码编写 Worker）
export DEEPSEEK_BASE_URL="https://api.deepseek.com/v1"
export DEEPSEEK_API_KEY="sk-your-deepseek-key"
export DEEPSEEK_MODEL="deepseek-reasoner"
```

### 2. 异构审阅硬性约束（重要）
为杜绝"自己审自己"，`reproduce_agent.py` 与 `stage_review.py` 在启动和审阅门禁处强制校验：
1. **Hostname 必须不同**：`KIMI_BASE_URL` 与 `DEEPSEEK_BASE_URL` 的域名（hostname）不能相同。
2. **模型名必须不同**：`KIMI_MODEL` 与 `DEEPSEEK_MODEL` 不能相同。
3. **模型家族必须异构（`kimi` ↔ `deepseek`）**：
   - `KIMI_MODEL` 或 `KIMI_BASE_URL` 主机名中需包含 `kimi` 或 `moonshot`；
   - `DEEPSEEK_MODEL` 或 `DEEPSEEK_BASE_URL` 主机名中需包含 `deepseek`。
   - 如果通过第三方兼容中转/云平台接入，请确保两个端点使用不同域名，且模型名分别包含 `kimi`/`moonshot` 与 `deepseek`（例如 `kimi-k2.5` 与 `deepseek-reasoner` / `deepseek-chat`）。

### 3. 切换编码与审阅角色
默认 `--staged-coder deepseek`（DeepSeek 写代码，Kimi 协调并审阅代码）。如需反转（Kimi 写代码，DeepSeek 审阅），传入 `--staged-coder kimi`。

### 4. 可选环境变量
| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `REVISION_ROOT` | `/Users/isa/Desktop/revision` | 禁止直接挂载为资产的宿主机根目录保护项 |
| `TEST_BWRAP_RUNTIME` | 无 | 运行包含真实 `bwrap` 的单元测试/CI 时指定自包含 Python 运行时路径（如 `$HOME/laion-runtime`） |

---

## 三、运行配置与命令行参数

### 1. 标准运行命令示例（LAION 论文）

```bash
cd laion-fmri-ai-scientist

~/laion-runtime/bin/python reproduce_agent.py \
  /data/papers/target_paper.pdf \
  --output /data/runs/paper_run1 \
  --runtime ~/laion-runtime \
  --backend bwrap \
  --allow-root /data/papers \
  --allow-root /data/laion_bundle \
  --asset laion=/data/laion_bundle \
  --execution-mode staged \
  --staged-coder deepseek \
  --staged-scheduler kimi \
  --turns 120 \
  --worker-turns 12 \
  --seconds 14400 \
  --tokens 8000000 \
  --gpu
```

### 2. 核心参数表

| 参数 | 必选 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `paper` | 是 | — | 目标论文路径（`.pdf` 或 `.md`/`.txt`），必须位于 `--allow-root` 下 |
| `--output` | 是 | — | 本次运行的输出与检查点目录（支持同参数断点续跑） |
| `--runtime` | 是 | — | `bwrap` 模式下为 Python 环境根目录；`docker` 模式下为镜像 tag |
| `--allow-root` | 是 | — | 允许访问的根目录白名单（可重复传多个） |
| `--asset NAME=PATH` | 否 | `[]` | 显式挂载只读资产到沙箱 `/inputs/<NAME>`（可重复） |
| `--figure PATH` | 否 | `[]` | 附加论文图表文件供规划模型阅读（可重复） |
| `--backend` | 否 | `auto` | 沙箱后端：`auto`、`bwrap`、`docker` |
| `--domain` | 否 | `auto` | 提示词预设：`auto`（未传非 LAION 资产时为 `laion_fmri`）、`laion_fmri`、`generic` |
| `--execution-mode` | 否 | `staged` | `staged`（分阶段 Beads DAG + 独立审阅，推荐）或 `legacy`（旧单脚本模式） |
| `--staged-coder` | 否 | `deepseek` | 编码 Worker 模型角色：`deepseek` 或 `kimi` |
| `--staged-scheduler` | 否 | `kimi` | `kimi`（动态 DAG 协调器）或 `static`（固定 `fit → analysis`） |
| `--turns` | 否 | `24` | 全局 Worker 最大轮数预算（多阶段复杂论文建议 `120–200`） |
| `--worker-turns` | 否 | `12` | 单次派发给 Worker 的最大轮数切片（建议 `12–24`） |
| `--seconds` | 是 | — | 总墙钟超时秒数（如 `14400` 表示 4 小时） |
| `--tokens` | 是 | — | 全局总 Token 预算（所有模型角色累计） |
| `--context-bytes` | 否 | 自动 | Worker/执行对话窗口 UTF-8 字节上限 |
| `--revise-plan REASON` | 否 | `""` | 基于已有 `plan.locked.json` 本地修订并重新走独立审阅 |
| `--lock-and-check PLAN` | 否 | `None` | 仅做结构锁定与真实沙箱 `check`（**不调用规划模型**，产出的 `audit.json` 不可被正式运行复用） |
| `--gpu` | 否 | `False` | 开启 GPU 透传（用于 `predict_roi` 或 GPU 训练） |

### 3. 断点续跑与关键输出文件
只要论文、资产、代码模块和环境变量不变，用**完全相同的命令与 `--output` 目录**重新启动即可从上次检查点恢复（已冻结阶段与 `DRAFT`/`CHECKED` 草稿自动恢复，不重复消耗已完成阶段）。

输出目录（`--output`）核心文件：
- `inputs.json`：本次运行所有输入、代码模块与模型配置的 SHA-256 指纹锁。
- `plan.locked.json` & `audit.json`：通过独立审阅并锁定的实验计划与审查记录。
- `candidate/`：通过审阅并晋升冻结的正式复现代码。
- `execution/`：Beads SQLite 数据库（`.beads/beads.db`）、`host_state.json`、`freeze_manifest.json`、`leases/`、`task_memory/`、`performance_profile.json`、`evidence/`。
- `execution.done.json` & `verification.done.json`：全量执行与独立 `clean_verify` 复跑完成记录。
- `final_audit.json` & `report.md` & `completion.done.json`：独立终审结论、受控实证报告与最终完成签名。

### 4. 运行测试套件验证环境
在目标 Linux 机器上确认环境与沙箱完好：

```bash
cd laion-fmri-ai-scientist
TEST_BWRAP_RUNTIME=~/laion-runtime ~/laion-runtime/bin/python -m unittest discover -s . -p 'test_*.py' -q
# 或使用 pytest：
TEST_BWRAP_RUNTIME=~/laion-runtime ~/laion-runtime/bin/python -m pytest -q
```

---

## 四、常见错误与修复方法

### 1. `Generation and review require distinct provider hosts and model families` / `SELF_REVIEW_FORBIDDEN`
- **原因**：`KIMI_BASE_URL` 与 `DEEPSEEK_BASE_URL` 主机名相同，或模型名相同，或任一方未命中 `kimi`/`moonshot` 与 `deepseek` 家族识别规则。
- **修复**：确保两端点使用不同域名，且 `KIMI_MODEL`/`KIMI_BASE_URL` 含 `kimi` 或 `moonshot`，`DEEPSEEK_MODEL`/`DEEPSEEK_BASE_URL` 含 `deepseek`。

### 2. 沙箱内报错 `python: command not found` 或缺少 `numpy`
- **原因**：`--runtime` 传入了一个薄 `venv`（其 `bin/python` 软链接指向外部路径，进入 `bwrap` 隔离后链接目标不可见）。
- **修复**：使用 `ls -la <runtime>/bin/python` 核对真实路径，改传自包含的 Conda/Mamba 根目录（如 `~/pytorch` 或 `~/laion-runtime`）。

### 3. `bwrap or unshare is required for isolated stage execution`
- **原因**：在 macOS 或未安装 `bubblewrap` 的 Linux 容器中运行了真实沙箱执行/测试。
- **修复**：切换到支持 `bwrap` 的 Linux 机器，或安装 `bubblewrap`，或改用 `--backend docker` + 已构建的 Docker 镜像。

### 4. `Run inputs changed. Use a new output directory.`
- **原因**：续跑时修改了源码、论文、资产文件、模型名或 `BASE_URL`，导致新计算的指纹与 `--output/inputs.json` 不一致。
- **修复**：如果是刻意升级代码/更换模型，请更换新的 `--output` 目录；如果希望断点续跑，请恢复原模型配置与输入参数。

### 5. `RAW_DATA_IO_FORBIDDEN`（禁止 `np.load` / `h5py` / `pickle.load` / `torch.load`）
- **原因**：静态 AST 守卫禁止实验代码绕过受信任数据层直接读取原始二进制文件。
- **修复**：
  - 读取 LAION 数据请使用 `primitives.load_metadata()`、`load_responses()`、`load_features()`、`load_stimuli()`、`load_noise_ceiling()`、`load_nc_values()`；
  - 读取其他已授权 `/inputs/<asset>` 文件请使用 `primitives.load_input_array()` / `load_input_npz()` / `load_input_npy()` / `load_input_h5()` / `load_input_table()` / `load_input_json()`；
  - 阶段间与缓存数组读写请使用 `primitives.save_stage_artifact()` / `load_stage_artifact()` / `save_shard()` / `load_shard()`。

### 6. `Worker turn budget exhausted` / `Run budget exhausted`
- **原因**：达到 `--turns`、`--tokens` 或 `--seconds` 上限。
- **修复**：系统已把 `host_state.json`、`task_memory/` 和未提交草稿落盘。若是 `CHECKED` 草稿已就绪，宿主会自动以 0 worker 轮数收尾提交；如需继续编码，直接调大 `--turns` / `--tokens` / `--seconds` 并使用**同一个 `--output` 目录**续跑即可（不会重跑已冻结阶段）。

### 7. `Locked plan was produced by host structural --lock-and-check without independent model review`
- **原因**：同一个 `--output` 目录之前跑过 `--lock-and-check`（写了 `independent_model_review: false` 的结构锁），之后直接跑正式 CLI 被门禁拦截。
- **修复**：使用新的 `--output` 目录跑正式流程，或附加 `--revise-plan "Run independent plan review"` 触发独立模型规划审查。

### 8. `CHECK_COVERAGE_GAP` / `CHECK_EVIDENCE_STALE` / `CHECK_EVIDENCE_DUPLICATE`
- **原因**：启用 `declarative_checks` 时，任务改名/拆分后未通过 `produces` 声明产物 `artifact_id` 归属、两个任务重复认领了同一个 `artifact_id`，或产物文件在检查后被修改。
- **修复**：在 `propose_task_graph` / `split_task` 中为产出该文件的唯一任务声明 `produces: ["<artifact_id>"]`，并确保阶段输出未在检查后被改动。

### 9. `UNVERIFIED_NOT_TESTABLE`（Δ7 门禁拒绝）
- **原因**：`smoke.csv` 或 `results.csv` 中某主张写了 `metric=not_testable`，但未提供 `/out/not_testable_evidence.json`，或宿主机客观核验发现所称缺失资产其实存在。
- **修复**：仅在确实缺少必要数据/特征时报告 `not_testable`，并按规范写出 `/out/not_testable_evidence.json` 指向真实的缺失资产/路径，且经过独立审阅确认。

### 10. `Default LAION bundle ... is incomplete or misaligned` / `contains forbidden/contaminated entries`
- **原因**：宿主机 `~/projects/revision/laion_bundle` 缺文件/刺激顺序未对齐，或挂载目录中包含 `paper_source`、`nsd*`、`LAION复现参考` 等受禁条目。
- **修复**：用 `primitives.verify_alignment(root=...)` 检查数据束完整性；清理挂载目录中的受禁条目，或使用隔离后的纯净数据束目录并通过 `--asset laion=<clean_dir>` 显式挂载。
