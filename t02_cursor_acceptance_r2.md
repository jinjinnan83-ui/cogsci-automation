# T02 Cursor 复验：原文符号切片与叶子上限

- 裁决：**ACCEPT**
- **T02 可以通过，可以开始 T03。** 本轮只做复验，没有改这两份实现，没有启动 T03 或 T04，没有合并，没有改写 PR #1、#2、#3。
- 复验时间：2026-12-02 01:01:41 Asia/Shanghai（UTC+8）。
- 基线仍是 `main` = `df4d06dc2d3f3072b6998678c2547c7f44931b3c`。审阅分支仍是 `cursor/t02-repo-contract-slicer-2e87`（PR #4）。
- 本轮对照的就是附件字节：
  - `laion-fmri-ai-scientist/repo_contract.py`，1346 行，57018 字节，SHA256 `a2ada27d082fa19ae3a2ef75f76a42745c9a269c7f8e09aa7579a4c4b75dcd17`
  - `laion-fmri-ai-scientist/test_repo_contract.py`，658 行，30482 字节，SHA256 `9650a2d40dc8196fe743ccc370cdad8a469ee326fb20c8eae305c4be73721e9a`
- 上一份 `t02_cursor_acceptance.md` 的 REVISE 仍然有效作为当时的记录。下面只判断修订后的代码。没有采信 Gemini 的说明文字。

---

## 1. 复跑

在仓库根目录执行指定命令，两次都是 `OK`。

```text
PYTHONPATH=laion-fmri-ai-scientist python3 -m unittest discover -s laion-fmri-ai-scientist -p "test_repo_contract.py" -v
# Ran 14 tests in 0.366s  OK

PYTHONPATH=laion-fmri-ai-scientist python3 -m unittest discover -s laion-fmri-ai-scientist -p "test_llm_retry.py" -v
# Ran 6 tests in 0.009s  OK
```

14 个测试里，上次的 11 个还在。新增的 3 个分别锁定：符号切片等于源文行、16×16 与 16×16×16 不进契约和切片、清单去重、精确标题、以及声明了却不存在的 `data_access` 子路径会报错。

`paired_inference` 的守卫相等断言已经不在测试里。`return_keys` 只出现在「符号记录不得包含该字段」的断言中。

---

## 2. 上次挡住 T03 的两处

两处都已改完，并用独立探针再测过，不依赖测试自己的样例命名。

### 2.1 符号切片是源文行，不再写条件返回键

`inspect_primitives_contract` 对公开函数和类只记录 `kind`、`start_line`、`end_line` 和从源文本切出的函数头。契约 JSON 里没有 `return_keys`、`meta_keys`、`guards`。无资产时的整份契约是 7177 字符，比上一版的摘要契约更短。

`symbol:paired_inference` 的切片正文等于 `primitives.py` 第 277–319 行，`source` 记为 `primitives.py`。正文里有 `alpha=.05` 和 `if margin is not None:`，`paired_tost` 只作为源码里的条件调用出现，不再被写成无条件守卫。切片停在函数结束，后面是空行，没有吃进 `holm_adjust`。

`symbol:describe` 同时含 `if full:` 的两个返回字典，也就是源文本身，不是两支的并集。全部公开符号的 `signature` 都能在对应行区间里找到，没有 `ast.unparse` 把 `.05` 改成 `0.05`。`TrainOnlyScaler.fit` 按方法行区间单独切片。

`constant:INDIVIDUAL_SHA256` 保留源码里的全部 20 个检查点文件名，值统一为 `<sha256>`。契约和这条切片里都没有 `6a8c781ba4620dca` 这段哈希。20 个名字是封闭接口，哈希不是。

改过的 `primitives.py` 再切片会被 SHA256 拒绝。

### 2.2 嵌套清单按同一叶子上限折叠

`summarize_structured_value` 用 `DEFAULT_MAX_ENUM_VALUES`（32）。保留下来的对象最多 32 个键、32 个非摘要标量叶子。超过就折叠子树，折叠结果只有计数和模式。

独立探针：

| 形状 | 结果 |
| --- | --- |
| 16 个外键，其下各 16 个内键和 16 个叶子（256+256） | 内键和叶子 0 次出现；16 个外键保留 |
| 16×16×16 = 4096 个叶子，另有 256 个中层键 | 中层键和叶子 0 次出现；16 个顶层键保留。摘要约 2800 字符 |
| 上述两棵树写入清单再 `manifest:` 切片 | 锁定文件和切片正文中的泄漏数都是 0。旁边的 `layout` 仍是原文 `keep-me` |
| 扁平 32 个键和 32 个值 | 全部保留 |
| 扁平 33 个键和 33 个值 | 全部消失，只剩摘要 |

这就是上次要求的上限：16×16 和 16×16×16 的唯一值不再进入契约或切片。不超过 32 的本层键可以留下，所以 16 个外键还在。小表全量枚举的边界仍然是 32，高基数列路径没有改坏。

---

## 3. 顺手改的四项

这四项都留在 T02 里，没有长成组装器或 Beads。

- 同一次 `consumer + source + selector + slice_sha256` 只在 `prompt_manifest.json` 记一条。换一个 `consumer` 会另记一条。探针里默认调用、`a` 两次、`b` 一次，结果是 3 条。
- 节选择子只接受编号或完整标题。`section:3` 和完整的 `3. 读取方式（硬性）` 可用；`section:读取` 是 `KeyError`。子串退路已删除。
- `data_access` 写了磁盘上不存在的子路径时，锁定直接 `ValueError`，不再交回 `entry_count: 0` 的空资产。
- `claim_id_source` 从带星号的假指针改成 `plan.locked.json:/claims`。切片器没有新增一套选择语法。对已锁定计划使用现有指针 `/claims`，得到的是主张数组原文。

运行目录里仍然只有 `repo_contract.locked.json` 和 `prompt_manifest.json`，没有静态切片文件。代码里没有 Beads、`difflib`、Unified Diff、worktree、`stage_write_file`、`stage_edit_blocks`、`submit_stage_patch`、`evidence_type` 或组装器。

---

## 4. 交给 T03 时不要踩的口子

这些不推翻 ACCEPT。

- `primitives` 或 `laion_spec` 的空选择子会返回整个文件。`primitives.py` 全文 45993 字符，里面包含那 20 个哈希。`lines:` 若指到常量赋值，也会把哈希原文切出来。T03 要函数时用 `symbol:`，要这 20 个名字时用 `constant:INDIVIDUAL_SHA256`。
- 折叠后的节点仍可保留最多 32 个本层键。不要把「子树已折叠」理解成「这个节点一个名字都不剩」。
- 长度 32–128 的十六进制字符串会变成 `<sha256>` 或 `<hex_digest>`，并且不占用 32 个叶子名额。这只影响值，不把原文哈希送进切片。
- 计划里完全没写到的资产名仍会被跳过；只有写了但不存在的子路径才会报错。超过 32 张表时，多出来的表仍然静默不收。
- `plan.locked.json:/claims` 是给宿主看的来源说明，不是一个新的选择子。取主张用源 `plan` 和指针 `/claims`。

---

## 5. 结论

**ACCEPT。T02 可以进入 T03。**

符号切片改为锁定源文的行区间，条件返回键和守卫不再被写成确定事实。嵌套清单和常量使用同一个 32 叶子上限，16×16 与 16×16×16 的唯一值不进入契约或切片，20 个检查点文件名保留、哈希不保留。清单去重、精确节匹配、缺失子路径报错和主张指针都已核对，范围仍停在 T02。

T03 只应组装环节头、按需切片和尾部指令，并实现宿主单写者 Beads。不要把空选择子或整文件行区间送进提示。本审阅 PR 到此为止，不要为了放行 T03 而合并它。
