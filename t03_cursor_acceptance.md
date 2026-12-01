# T03 Cursor 验收：环节头组装器与宿主单写者 Beads

- 裁决：**ACCEPT**
- **T03 可以通过，可以开始 T04。** 本轮只做验收：三份实现保持附件字节，没有启动 T04，没有合并 PR #4，也没有改写 PR #1、#2、#3。
- 验收时间：2026-12-02 01:35:03–01:38:40 Asia/Shanghai（UTC+8）。指定复跑在 01:35:03–01:35:04；随后的独立探针到 01:38:40 结束。
- 起点是 `cursor/t02-repo-contract-slicer-2e87` = `b8b09cbd42c2f922168ae7e0b4b3ce6747ae6cbb`（PR #4）。审阅分支是 `cursor/t03-assembler-beads-e4a5`。
- 对照的就是附件字节，三份都放在 `laion-fmri-ai-scientist/`：
  - `prompt_assembler.py`，237 行，10280 字节，SHA256 `339154eb6a036ac474a9eab6353ea4260e5ea6fff0df177707af2eb65a1fa8fd`
  - `beads_host.py`，848 行，35938 字节，SHA256 `4d39ffceb8e166c63b137dcaf6a860d0f1b02998fb6727380eea3acf806ee68f`
  - `test_t03_assembler_and_beads.py`，617 行，28594 字节，SHA256 `015579482fd65af0f95c316669434ddf059adbc684f54606b238fd430ddeeab5`
- T02 已接受文件没有改动：
  - `repo_contract.py` SHA256 `a2ada27d082fa19ae3a2ef75f76a42745c9a269c7f8e09aa7579a4c4b75dcd17`
  - `test_repo_contract.py` SHA256 `9650a2d40dc8196fe743ccc370cdad8a469ee326fb20c8eae305c4be73721e9a`
- 没有采信 Gemini 的说明文字。下面的判断来自这三份代码、它们的测试，以及验收时另写的探针。

---

## 1. 复跑

在仓库根目录执行指定命令，三次都是 `OK`。前两次带 `-W error`。

```text
PYTHONPATH=laion-fmri-ai-scientist python3 -W error -m unittest discover -s laion-fmri-ai-scientist -p "test_t03_assembler_and_beads.py" -v
# Ran 7 tests in 0.473s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -W error -m unittest discover -s laion-fmri-ai-scientist -p "test_repo_contract.py" -v
# Ran 14 tests in 0.356s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -m unittest discover -s laion-fmri-ai-scientist -p "test_llm_retry.py" -v
# Ran 6 tests in 0.007s  OK
```

7 个 T03 测试覆盖三块：组装结构与原文切片、高基数和检查点哈希、空选择子与整文件选择子；Beads 覆盖门、宿主写权限、只读连接、依赖就绪与派生 Notebook；以及一个自写的 `bd` 假二进制。T02 的 14 个与 `test_llm_retry` 的 6 个仍是原来的通过结果。

---

## 2. 组装器结构

`assemble_prompt` 的正文顺序是环节头、契约切片、尾部动态指令。

- 环节头带标签 `orientation-only, non-normative`，字段只有 `stage`、`task_id`、`objective`，并写明「本环节头仅作任务定位，无独立规范约束力」。长度上限分别是 64、80、240，且必须是单行。短目标下测得的环节头是 149 字符。
- 切片块由 `repo_contract.extract_slices` 从锁定文件取出。`paired_inference` 的切片等于 `primitives.py` 里该函数的源文行，含 `alpha=.05` 和 `if margin is not None:`，停在函数结束，没有带上 `holm_adjust`。
- 尾部是最后一条 `user` 消息，角色为 `[DYNAMIC INSTRUCTION]`。同一任务只改尾部指令时，系统消息保持不变；测试把这一点锁成字节相等。换一个 `stage` / `task_id` 后，提示里没有前一个任务的主张和 `load_metadata`。
- 跨环节固定下来的脚手架是切片块开头那一句宿主提取规则。测得这段前言是 145 字符。任务之间不共享一份大前缀；每个任务只带自己请求的切片。
- 切片记入 `prompt_manifest.json`，记录里没有 `text`。运行目录在导入 Beads 之前只有 `plan.locked.json`、`repo_contract.locked.json`、`inputs.json`、`audit.json` 和 `prompt_manifest.json`，没有静态切片文件。

硬规则放在环节头之后的切片区，符合「环节头无独立约束力，正文才是硬规则和原文切片」。

---

## 3. 选择子、高基数与检查点哈希

T02 交下来的口子是：空选择子会把 `primitives.py` 整文件（45993 字符，含 20 个检查点哈希）切进提示。T03 在写 `prompt_manifest.json` 之前拒绝这类选择子。

已挡住、且失败调用不改清单的情况：

| 选择子 | 结果 |
| --- | --- |
| 任一来源的 `""` 或 `"/"` | `ValueError`，清单不增长 |
| `primitives` 的 `lines:1-30`、`lines:412-433`、`lines:1-972`、`constant:` | `ValueError`。哈希常量那一段不能按行号切 |
| `primitives` 的 `symbol:INDIVIDUAL_SHA256` | `KeyError`，常量不在符号索引里 |
| `repo_contract` 的 `/primitives`、`/primitives/symbols`、`/primitives/constants`、`/assets` | `ValueError` |
| `laion_spec` 的 `lines:1-63`，以及一级标题 `section:LAION-fMRI 数据与复现约定` | `ValueError`，因为二者都覆盖到最后一个非空行 |
| `section:读取` | `KeyError`，子串匹配没有回来 |

导入 Beads 时，任务上的 `("primitives", "lines:412-433")` 同样被拒绝。拒绝之后没有 `initial_code_plan.json`，Beads 里也没有任务行。

允许的窄选择子没有把 20 个检查点哈希送进提示。探针把 `primitives.py` 里全部 20 个 64 位哈希，以及它们的前 16 位，对着下列提示全文和返回的切片元数据搜索，命中都是 0：

- `constant:INDIVIDUAL_SHA256`、`symbol:INDIVIDUAL_SHA256`、指针 `/primitives/constants/INDIVIDUAL_SHA256`
- `symbol:predict_roi`、`symbol:brain_bundle_digest`（源文行里引用字典，不含哈希字面量）
- `manifest:`、`table:`、`/assets/laion`、`/spec`
- `lines:2-63`、`lines:1-62`，以及 `section:1` 到 `section:4` 合在一次组装里

常量切片保留 20 个检查点文件名，值是 `<sha256>`。`ckpt_sub-01_EBA_imagenet.pt` 和 `ckpt_sub-07_V1v_imagenet.pt` 都在，原始哈希不在。

高基数值也没有进去。夹具是 120 个图像名、16×16 共 256 个清单叶子，另加一份 16×16×16 共 4096 个叶子的 `manifest.json`。这些字符串在锁定契约和组装后的提示里都是 0 次。`image_name` 列进入提示的是高基数摘要（`unique_count: 120` 和模式 `<alpha>_<alpha>_<int>.jpg`）。低基数的 `12rep`、`4rep`、`shared`、`unique` 按小表枚举保留。

提示里出现的 64 位十六进制是原文切片照抄的锁定节点字段：`laion_spec.md` 的 `source_sha256`、CSV 的文件 `sha256`、资产的 `manifest:<sha256>`。20 个检查点哈希的全文和前 16 位命中数是 0，图像名与清单叶子的命中数也是 0。

---

## 4. 两件需要当场决定的事

### 4.1 新模块没有接进 `reproduce_agent.py`

可以接受，不挡住 T04。

`reproduce_agent.py` 没有引用 `prompt_assembler`、`beads_host`、`assemble_prompt` 或 `open_host_beads`。T03 的交付物是组装器和宿主单写者这两个库。现有 `reproduce_agent.py` 仍是旧执行环。租约、Read/Write Set、暂存和写入工具在 T04-A。现在把组装器接到旧环上，会在这些工具出现之前开始调度。保持未接线，范围是对的。

### 4.2 `lines:2-63` 没有被硬性字符上限挡住

可以接受，不要求先改，T04 仍可开始。

`laion_spec.md` 是 63 行、4030 字符。实测：

| 选择子 | 切片字符 | 占全文 |
| --- | --- | --- |
| `lines:1-63` | 被拒绝 | 全文 |
| `lines:2-63` | 4008 | 0.995 |
| `lines:1-62` | 3966 | 0.984 |
| `section:1` 到 `section:4` 分四次请求、同一次组装 | 196 + 1630 + 1548 + 627 = 4001 | 各节原文 |

共同定稿没有提示字符上限。64KB 是后面对单次写入的起点，不是本环节的提示上限。能挡住 `lines:2-63` 的上限必须低于约 4000 字符，那样也会拒绝「把四个正文章节逐节请求」的合法组装，并贴着 `verify_alignment` 的 3633 字符源文切片。原文切片不能截断。因此不加字符上限是对的。

`lines:2-63` 确实绕过了「起始行必须是 1」的整文件判断。它带进提示的是规范正文本身，不含检查点哈希或高基数值；同样的正文也可以通过四个 `section:` 合法取到。守卫已经挡住空选择子、`primitives` 的任意行区间（包括哈希常量那 22 行）、精确的 `lines:1-63`，以及覆盖全文的一级标题。T04 写任务切片时用 `section:`、`symbol:`、`constant:`、`claim:`、`table:`、`column:`、`manifest:`，不要写从第 2 行覆盖到文末的 `lines:`。

---

## 5. 宿主单写者 Beads

Beads 是运行期任务状态。`initial_code_plan.json` 在导入时写一次，之后状态转移不改它的 SHA256。`render_notebook_view()` 返回的字典标成 `derived_readonly_notebook`，权威存储标成 `beads`；改这份返回值不会改库。磁盘上没有第二份 Notebook 文件。

写入 Beads 之前，`validate_plan_coverage` 检查：锁定主张和检查项都被任务覆盖，没有计划外 ID，每条主张恰好一个主责任务，依赖无环，没有先后关系的任务不共享 `owned_files`。有依赖关系的任务可以共享文件，探针里 `task-02-c1` 复用上游的 `data_loader.py` 可以通过。三环依赖会被拒绝。失败的导入不写快照，也不写任务行。

写接口只接受 `actor="host"` 加上内部签发的 `_HostWriteCapability`。`scheduler`、`reviewer`、`executor`、`planner`、`deepseek`、`kimi` 调用 `open_host_beads`、`import_initial_code_plan` 和 `transition_task` 都会得到 `BeadsPermissionError`。伪造 capability 对象也会失败。`BeadsReadOnlyView` 没有导入和转移方法；它给出的 SQLite 连接是 `mode=ro`，`UPDATE`、`INSERT`、`DELETE`、`CREATE`、`DROP` 都报只读。视图背后的后端对象在没有 capability 时也不能改状态。

默认库是 SQLite，表只有 `issues` 和 `dependencies`。主张、检查、文件和切片选择子放在 `issues.metadata_json`。重新导入一份标题不同的计划时，宿主会因为只读快照不一致而拒绝，Beads 行保持原样。

状态机里有 `frozen` 和 `stale`，未完成的前置任务会挡住 `in_progress`、`closed` 和 `frozen`。这是任务状态词汇，供以后的冻结和过期使用。它没有审查包，没有候选树、Diff、测试报告或契约切片的哈希核对，也没有目录晋升。T04-C 在调用 `frozen` 之前仍要自己完成那些核对。

模型边界到库的公开接口为止。`beads.db` 是宿主用户拥有的普通 SQLite 文件（本次探针里权限是 `0644`）。同一用户直接 `sqlite3.connect` 可以改行。`guard_model_tool_call` 和 `check_no_beads_access` 能挡住字面量形式的 `bd`、`sqlite3` 和 `.beads`；拼接出来的 `"b"+"d"` 或 `'sql'+'ite3'` 不会被抓住，语法错误的候选文件会让 `ast.parse` 抛出 `SyntaxError`。这两份函数是宿主在分发工具前调用的筛子。T04 的工具清单才是模型碰不到 `bd` 和库文件的那一层：模型只应拿到 `BeadsReadOnlyView`，不应拿到 `HostBeadsStore`，也不应得到能指向 `.beads` 的 shell。

---

## 6. 范围，以及 848 行算不算过度设计

三份新文件里没有 `stage_write_file`、`stage_edit_blocks`、`submit_stage_patch`、`difflib`、Unified Diff、git worktree、`evidence_type`，也没有第二套检查 DSL。`not_testable` 没有在这三份文件里出现。没有模型可调用的 Beads 写接口。

848 行的主体是 T03 要的那几块：覆盖门、宿主 capability、SQLite 的 `issues` / `dependencies`、只读视图、派生 Notebook、带前置条件的状态转移，以及导入前的选择子校验。`frozen` / `stale` 和无依赖任务的文件不相交，是任务状态和并行资源检查，体积不大，没有长成晋升或审查系统。

多出来的是可选的 `_BdCliBackend`，大约 120 行，默认关闭。它发明了一组 `bd create --metadata` 参数，不传 `description`，探针里读回的任务没有描述字段。库内的重复导入只比较任务 ID：把快照文件换成新标题后再导入，调用成功，库里的标题仍是旧的。测试用的假 `bd` 按这组参数现写现测。这块适配器超前于真实 CLI，默认路径是 SQLite。T04 在钉死真实 `bd` 之前应继续用 SQLite。按这个拆法，整份文件可以留下，不必因行数退回。

---

## 7. 交给 T04 时不要踩的口子

这些不推翻 ACCEPT。

- 组装器尚未接入 `reproduce_agent.py`。T04 在租约和写入工具就位时再接。
- `laion_spec` 的 `lines:2-63`（4008 字符）和 `lines:1-62`（3966 字符）可以通过。用 `section:` 取章节。不要靠字符上限来补这道缝。
- `/assets/laion` 这种单资产指针可以通过，探针里约 38385 字符，内容是已经折叠过的契约摘要，没有图像名和清单叶子。资产内容用 `manifest:`、`table:`、`column:`。
- `constant:INDIVIDUAL_SHA256` 走 `repo_contract`。不要对 `primitives.py` 使用空选择子或 `lines:`。
- `.beads/beads.db` 对宿主操作系统用户可写。模型侧只接收只读视图，工具层不要提供 `bd`、`sqlite3` 或指向 `.beads` 的 shell。
- `transition_task(..., "frozen")` 不核对审查哈希。审查 PASS 的绑定仍由 T04-C 在调用前完成。
- `backend="bd_cli"` 不是已验证的 Beads CLI。默认用 `sqlite`。

---

## 8. 结论

**ACCEPT。T03 可以进入 T04。**

组装器按「无独立约束力的环节头 + 锁定文件原文切片 + 尾部动态指令」工作，切片记在 `prompt_manifest.json`，没有静态切片文件，也没有跨环节大前缀。空选择子、`primitives` 行区间和精确的全文规范切片会在写清单之前被拒绝。20 个检查点哈希、120 个图像名、256 个和 4096 个清单叶子都没有进入已组装提示；20 个检查点文件名以 `<sha256>` 保留。

Beads 由宿主单写。覆盖门在写库前执行，Notebook 只是派生视图，`initial_code_plan.json` 不随状态变化。模型角色进不了写接口，只读连接改不了 `beads.db`。未接入 `reproduce_agent.py`、以及 `lines:2-63` 没有字符上限，这两项都可以留到 T04 的用法里，不必先改实现。`beads_host.py` 的行数来自覆盖门、SQLite 存储和宿主边界；可选的 `bd_cli` 适配器不要当作真实 `bd`。

本审阅 PR 到此为止。不要为了放行 T04 而合并它，也不要合并 PR #4。
