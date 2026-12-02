# T02 Cursor 验收：repo_contract 自动探测与按需原文切片

- 裁决：**REVISE**
- **T02 不能进入 T03。** 切片器的骨架可以留下。在下面两处改完并重新验收之前，不要用它组装执行提示。
- 本轮只做验收。两份实现文件按附件原样放入分支，没有改应用逻辑，没有启动 T03 或 T04，没有合并，没有改写已打开的 PR #1、#2、#3。
- 验收时间：2026-12-02 00:35:58 Asia/Shanghai（UTC+8）。
- 基线：`main` = `df4d06dc2d3f3072b6998678c2547c7f44931b3c`。
- 分支：`cursor/t02-repo-contract-slicer-2e87`。
- 对照文件（与附件字节相同）：
  - `laion-fmri-ai-scientist/repo_contract.py`，1220 行，SHA256 `22d2bd66c447ca2860f187c5e006c3d64c04bc53a7b577ed7d5b16790a555f13`
  - `laion-fmri-ai-scientist/test_repo_contract.py`，500 行，SHA256 `d7643e71b647fc987262dcffd099566a8e454dda20d4766105980a5e740edec5`
- 没有可采信的 Gemini 收尾报告。下面的结论只来自代码、测试和本轮复跑。

---

## 1. 复跑

在仓库根目录执行指定命令，两次都是 `OK`。

```text
PYTHONPATH=laion-fmri-ai-scientist python3 -m unittest discover -s laion-fmri-ai-scientist -p "test_repo_contract.py" -v
# Ran 11 tests in 0.410s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -m unittest discover -s laion-fmri-ai-scientist -p "test_llm_retry.py" -v
# Ran 6 tests in 0.007s  OK
```

11 个新测试覆盖了：真实 `primitives.py` / `laion_spec.md` 的确定性探测、围栏内标题不被当成 Markdown 标题、低基数列全表枚举、高基数字符串与整数列不输出 `value_counts`、锁定幂等与漂移拒绝、五个锁定来源的原文切片、`prompt_manifest.json` 保留原字段且不写入切片正文、不产生静态切片文件、篡改后的计划与规范被拒绝、歧义表名被拒绝、`data_access` 缩小扫描范围、CLI 往返。

`unittest` 收进 `test_llm_retry.py` 的是类里的 6 个测试。文件末尾还有一个模块级函数，这条命令不会运行它。这与「6 个既有测试」一致，也与 T02 无关。

测试为绿，不能证明第 3 节的两处。`test_repo_contract.py` 把 `paired_inference` 的条件守卫写成了固定列表，也没有构造「每层不超过 16 个键、叶子却很多」的清单。

---

## 2. 已经对齐 T02 的部分

这些可以保留。

- 宿主生成并锁定 `repo_contract.locked.json`。相同输入再次锁定是幂等的；内容不一致就拒绝，不会静默改写。
- 切片在调用时从锁定文件取出，不另写 `slice_*.json` 一类静态切片。`extract_slices` 只原子更新 `prompt_manifest.json`。
- 清单记录 `consumer`、`source`、`selector`、`resolved_pointer`、`source_sha256`、`slice_sha256`、`chars`、`bytes`，不记录 `text`。已有键（包括 `input_file_sha256`）保留。来源哈希一旦记下，后续不一致就拒绝。
- 规范切片是源文件的原文行。本轮对真实 `prompts/laion_spec.md` 的 `section:3` 做了逐字比较，与第 29 行起的第 3 节正文一致。空选择子返回的规范全文是 4030 字符，与文件字符数相同。
- JSON 切片是锁定节点的紧凑序列化，键序与解析结果一致，不由模型改写。这是节点原文，不是模型转述。
- 表的高基数隔离成立。探针里唯一值 32 的列进入 `value_counts`；唯一值 33 的列只有统计和模式，原始值不出现。官方测试里的 400 个 `secretimg_*` 与 `trial_uid` 也不出现在锁定文件和列切片中。低基数列保留尾部空值与 `1rep`，符合「小表全量枚举」。
- 代码里没有 Beads 写库、`stage_write_file` / `stage_edit_blocks` / `submit_stage_patch`、`difflib`、Unified Diff、git worktree、分块上传，也没有第二套 `evidence_type` 检查表。`runtime_contract` 只是一段静态说明，不会写 `guards.json`。
- 当前仓库没有名为 `prompt_manifest.json` 的文件；现有调用日志写的是每次请求的 `context_manifest.json`。T02 在运行目录建立 `prompt_manifest.json`，没有接进 `LLMClient` 或 `Reproduction.execute`。这符合「T03 才做组装器」。

无资产时的契约大约 8606 字符。这个体积不是问题。

---

## 3. 挡住 T03 的两处

### 3.1 符号记录把控制流猜测量成了接口事实

`_inspect_function_node` 扫 AST，把见到的返回字典键和 `record_guard("字面量")` 写进锁定契约。切片再把这段 JSON 原样送出。探测阶段已经把条件分支收成了无条件事实。

对照当前 `primitives.py`：

- `paired_inference` 只有在 `margin is not None` 时才 `update` 出 `p_tost`、`equivalent`、`equivalence_ci`，并记录 `paired_tost`。锁定结果却总是：

  `return_keys` = `n, positive, negative, effect, scale, p_exact_floor, ci, p_exact, p_t, p_tost, equivalent, equivalence_ci`

  `guards` = `paired_t, exact_sign_flip, paired_tost`

  测试还把这个守卫列表写成了相等断言。按这段契约去读 `result["p_tost"]`，在默认 `margin=None` 时会 `KeyError`。

- `describe(full=False)` 返回 `root, n_files, roles, groups`；`full=True` 返回 `root, n_files, files`。锁定的 `return_keys` 是这五键的并集。两种调用都对不上。

- `structured_permutation` 的返回字典在 `_perm_eval` 里，守卫名是变量 `scheme`。契约里没有 `return_keys`，也没有 `subject_permutation` / `within_subject_roi_permutation`。`holm_adjust` 实际返回数组，契约不写返回类型。

`load_metadata`、`load_responses` 这类「函数体内直接写死的字典」推断是对的。调用方无法从 JSON 看出哪些键是事实、哪些是并集。T01 要解决的正是执行代理凭错误接口记忆改代码。把错误接口锁进契约，再由 T03 送进提示，会把同一种错误变成权威输入。

改法要收在 T02 里：符号切片改为锁定文件中的原文行区间（签名可以另附，但必须来自源文本）。在能够逐分支证明之前，不要写 `return_keys`、`meta_keys`、`guards`。相应改掉 `paired_inference` 的守卫相等断言。

`ast.unparse` 还会把 `alpha=.05` 写成 `alpha=0.05`。这是小的改写，原文行切片可以一并去掉。

### 3.2 清单摘要按「每个节点最多 16 个键」放行，叶子总数可以远超高基数阈值

列路径的阈值是清楚的：非空唯一值不超过 `DEFAULT_MAX_ENUM_VALUES`（32）就全表枚举，超过就只留统计和 `pattern_counts`。这一路本轮没有发现唯一值泄漏。

`_summarize_manifest_value` 是另一套规则：字典长度不超过 16 且深度小于 3 时，整节点原样递归；字符串不超过 200 字符就原样保留。宽度和深度都没挡住的叶子会全部进入 `repo_contract.locked.json`，`manifest:` 切片再把它们送出。

本轮测量：

| 形状 | 唯一叶子 | 出现在契约或切片正文中 |
| --- | --- | --- |
| 一层 16 个文件名 → 哈希 | 16 个名字 + 16 个哈希 | 全部出现 |
| 一层 17 个同样的对 | 17 | 0；变成 `key_pattern_counts` |
| 16 个键，每个下面 16 个字符串 | 256 | 256 个全部出现在 `manifest:` 切片正文（5435 字符） |
| 16 × 16 × 16 个字符串，落在深度 2 | 4096 | 4096 个全部出现在资产契约里 |
| 40 个字典组成的列表 | 40 个图片名 | 0；模式收成 `<text>` |
| 高基数列 `id=<数字>/secretimg` | 40 | 0；模式为 `<alpha>=<int>/<alpha>` |

因此「高基数列不进切片」成立，「高基数唯一值不进切片」还没成立。把总叶子数控制在同一阈值内即可，不必再加一种摘要算法。只把深度上限再减一不够：16×16 在深度 1 已经整表泄漏。

同一函数还把扁平的 `INDIVIDUAL_SHA256`（20 项）收成三条文件名模式，20 个检查点名字和哈希都没有进入常量切片。哈希不出现是对的；20 个名字是封闭接口，却因为 20 > 16 被丢掉。和上面的嵌套泄漏放在一起，说明截断看的是节点形状，不是唯一值数量。

---

## 4. 不单独挡住 T03 的问题

- 声明了 `data_access` 子路径但磁盘上不存在时，锁定成功并给出 `entry_count: 0` 的空资产。现有 `_validate_data_access` 会拒绝这种路径。探测本身分不出「路径写错」和「目录是空的」。T03 不要把这种空契约当成「没有数据」。
- 同一切片重复调用会在 `prompt_manifest.json` 的 `slices` 里再追加一条。正文没有重复进文件，但重试多了清单会一直变长。应按 `(consumer, source, selector, slice_sha256)` 去重，或只保留最后一次。
- 选择子 `""` 会返回整份契约（本轮无资产时 8108 字符）或整份规范。按需切片的 API 本身允许窄选择子。T03 应默认使用符号、节、表或指针，不要把空选择子当作环节正文。
- 节选择子在编号和标题都不唯一匹配时，会退化为「标题里唯一的子串」。`section:读取` 碰巧只命中第 3 节。多个命中会报错。精确编号和精确标题应保留，唯一子串这一步可以删掉。
- `runtime_contract` 是手写的挂载、入口和结果表，与 `reproduce_agent.py` 里的 `/code`、`/out`、`/shards`、`/plan.json`、`/support`、`smoke.csv`、`results.csv` 一致。`claim_id_source` 写成了 `plan.locked.json#/claims/*/id`，切片器并不支持这个星号指针。它不是第二套检查 DSL，也不要在 T04 里把它做成另一套守卫。
- `initial_code_plan.json` 在本仓库还不存在。`task:` / `module:` 按 `id`、`name`、`path` 猜结构；猜错会 `KeyError`。JSON 指针仍然可用。
- 哈希、原子写和禁止目录名是从 `primitives.py`、`reproduce_agent.py` 抄来的，不是导入。以后两边改一处就会分叉。

没有发现死循环。资产遍历会拒绝符号链接，目录图有限。全表扫描是 T02 要求的小表枚举，15 毫秒一类的耗时按定稿不构成架构条件。

1220 行本身不是否决理由。表剖析、规范行切片、指针和 `prompt_manifest` 记录都在 T02 的工作里。额外的失败模式集中在大约 185 行的 AST 推断，以及清单摘要的宽度判断。

---

## 5. 结论

**REVISE。T02 不能进入 T03。**

按需原文切片、`prompt_manifest.json` 记录、不堆静态切片文件、高基数列隔离，以及没有越界实现组装器、Beads、暂存、Diff、worktree 或第二套检查 DSL，这几项已经成立，测试也复跑通过。

进入 T03 之前要先改完两件事：符号切片改为锁定源文的原文，不再把条件返回键和守卫写成确定事实；清单和常量的摘要按叶子唯一值数量适用同一高基数上限，嵌套对象不能再把成百上千个唯一值写进切片正文。改完后连同第 3 节点名的测试一起复验。通过之前，不要实现环节头组装器和宿主单写者 Beads。
