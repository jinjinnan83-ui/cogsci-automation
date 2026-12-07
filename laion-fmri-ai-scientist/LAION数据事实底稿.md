# LAION-fMRI 数据事实底稿（实测校正版）

本文是 `prompts/laion_spec.md`、`primitives.py` 数据层与投放数据包的共同事实源。
所有数字均为 2026-11-29 在 `hinton:~/projects/revision` 与 `/nfs/z1/zhenlab/LAION-fMRI` 实测，未引用任何既有文档。
原始来源是一份 Gemini 生成的说明；本文逐条校正其中的错误并补全遗漏，差异列在第 1、2 节。

---

## 1. 原说明的事实错误（已修正）

| # | 原说法 | 实测 | 后果 |
|---|---|---|---|
| 1 | 原始图片「按 `image_name`（`.jpg`）存放」 | 25,052 张中 **24,921 张 `.jpg` + 131 张 `.png`** | 按 `.jpg` 拼路径或 glob 会静默丢 131 张 |
| 2 | `<root>/run_manifest.json`、`<root>/analysis_units/` | 服务器上位于 `laion_voxelz_v1/**main**/run_manifest.json`；v1 根目录下两者都不存在（根下只有 `main/`、`face/`） | 路径错一级，读不到 |
| 3 | `task-images_metadata.csv` 在数据包内 | 权威副本在 `/nfs/z1/zhenlab/LAION-fMRI/stimuli/`，**不在**项目 `data/` 下 | NFS 挂载抖动时直接失败（已实测两次） |
| 4 | 噪声天花板目录 | 服务器 `data/` 下**没有** `noise_ceiling/`，只存在于本地手工组装的投放包 | 在服务器上跑会 FileNotFound |

## 2. 原说明的重大遗漏（已补全）

| # | 遗漏 | 影响 |
|---|---|---|
| 1 | 整个 **BIDS 数据集**：`sub-XX/ses-YY/`、`derivatives/{anatomical,freesurfer,glmsingle-tedana,rois,tedana}`、`participants.tsv`、`scans.json` | 没有 `derivatives/rois` 就只能用预置的 4+3 个 ROI；任何"自定义 ROI / 换 mask"的设计会被误判为不可做 |
| 2 | **4 套嵌入空间**：`task-images_desc-{CLIP,DINOv2,PEcore,SigLIP2}_embeddings.h5`，以及 captions、segmentations | 编码模型类实验的设计空间被砍掉大半 |
| 3 | `task-images_stimuli.h5`（权威 227px 刺激，与 `stimuli_227.npy` 缓存的关系尚未核对） | 可能重复存储或版本不一致 |
| 4 | `data/laion/image_features/` 的 resnet50 六个变体（`227`、`227_avg`、`227_limit64`、`native` + 4 分片） | 特征口径选择被压缩 |
| 5 | **legacy 逐会话树** `data/laion/roi_responses/`（155 个文件 = 5 被试整体 + 150 逐会话） | 逐会话分析被误判为不可用（v1 只有跨会话平均） |

## 3. 「全部数据」的可数定义

服务器上有两层，**必须区分**：

| 层 | 位置 | 规模 | 用途 |
|---|---|---|---|
| 权威 BIDS 数据集 | `/nfs/z1/zhenlab/LAION-fMRI` | `stimuli/`（含 25,052 张原图 + 4 套嵌入 + captions + segmentations + `task-images_stimuli.h5`）、`sub-01..07/ses-01..30`、`derivatives/*` | 一切原始事实的来源；**NFS 挂载不稳定，不可作为运行时依赖** |
| 项目派生缓存 | `~/projects/revision/data` | **649 个文件**（含 NSD 侧 150 个）；**LAION 侧 499 个 / 约 4.9 GB** | 复现实际读取的对象 |

LAION 侧 499 个文件按角色分布（`primitives.describe()` 实测，`other` 桶已归零）：

| 角色 | 文件数 | 体积 | 内容 |
|---|---|---|---|
| stimuli | 2 | 3,873.9 MB | `stimuli_227.npy` + `stimuli_227_order.json` |
| features | 24 | 1,141.4 MB | resnet50 六变体 + `multimodal_features_227.h5`（含 clip/dinov2） |
| responses_legacy | 178 | 19.6 MB | `laion/roi_responses`（5 整体 + 150 逐会话）、`face_roi_responses`（6）、3 个旧树（15）——**全部 pickle 对象数组** |
| responses | 10 | 8.2 MB | v1 `main` 4 ROI / `face` 3 ROI（**唯一非 pickle**） |
| support | 150 | 0.7 MB | 支撑体素索引（`support_index_in_mask`） |
| scan | 45 | 0.7 MB | 逐体素噪声天花板 + masks |
| manifest | 19 | 0.9 MB | 划分指纹、provenance、scope |
| analysis_units | 10 | — | eligibility、n_support、n_trials |
| audit | 10 | — | 支撑链审计产物 |
| log | 51 | 0.1 MB | 运行日志，**不是数据** |

## 4. 已验证的不变量（已写成 loader 断言）

| 不变量 | 实测证据 |
|---|---|
| `image_name` 全局唯一非空，共 25,052 行 | 唯一名 = 25,052 |
| **`stimuli_227.npy` 行序 == 元数据行序** | `order.json['image_names']` 与元数据逐元素相等 |
| 刺激张量 `(25052, 3, 227, 227)` `uint8`，**CHW** | 字节数 3,872,713,652 = 128 + 25052×3×227×227 |
| 三套特征均对齐同一 25,052 顺序 | `multimodal_features_227.h5['image_ids']` 与 `resnet50_227_names.npy` 均等于元数据顺序 |
| `main` 归一化池 = `training trials` | npz 协议级标量字符串 `normalization_pool` 原文（`load_responses()["meta"]["normalization_pool"]`；不含逐试次归一化掩码或未归一化体素响应，划分以元数据 `unique_or_shared` 为准） |
| `face` 归一化池 = `non-holdout trials` | npz 协议级标量字符串 `normalization_pool` 原文（不含逐试次归一化掩码） |
| `main:FFA1` 与 `face:FFA1` 支撑体素相同 | 两者 `n_support=184`、`n_mask=222`、`support_index_sha256` 前缀均为 `d887edac59192a3b` |
| 支撑体素索引无重复、不越界 | 4 个 ROI 全部通过 |

## 5. 单位陷阱（两条，最容易搞错）

| 字段 | 单位 | 阈值/量级 | 用途 | 不能用来做什么 |
|---|---|---|---|---|
| `scan/*_inputs.npz: nc_values` | **百分比方差**（NC×100） | 阈值 `nc_threshold = 20.0`，支撑体素均值 V1v 55.02 / FFA1 42.57 / EBA 44.90 / PPA 40.38 | 支撑体素筛选 | **不能当相关系数尺度的噪声天花板**；两者实测不可换算（0.60 那套与 55% 无对应关系） |
| `noise_ceiling_summary.csv` | 相关系数（0–1） | 跨被试 / 被试内两套 | 模型比较基线 | 不能反推支撑体素 |

其余口径差异：磁盘上 `clip` / `dinov2` 是 `float16`（`resnet50` 是 `float32`），拼接前必须升精度，否则方差被压；`support_index_in_mask` 是 **mask 内索引**，回体素必须配合 `scan/*_inputs.npz: mask_flat_index`。

## 6. 投放数据包必须包含（挂载契约）

`primitives.py` 数据层同时兼容两种布局，但**投放包按下面这一套打包**：

```
<root>/                                   # 挂载为 /inputs/data
├── run_manifest.json                     # 数据与划分 SHA256 契约
├── analysis_units/sub-XX.csv             # eligibility + n_support + n_trials
├── noise_ceiling/noise_ceiling_summary.csv   # 相关系数尺度，服务器上没有，必须随包
├── stimuli/task-images_metadata.csv      # 25,052 行，必须随包（NFS 不可依赖）
├── all_nc20/{main,face}/roi_responses/sub-XX.npz
├── laion/stimuli_227.npy + stimuli_227_order.json
├── laion/image_features/{multimodal_features_227.h5, resnet50_227.npy, ...}
└── laion/roi_responses/sub-XX_ses-YY.npz     # 可选：仅逐会话分析需要
```

服务器生产布局（`laion_voxelz_v1/{main,face}/{all_nc20,support,scan,analysis_units}`）同样可挂载，
`support/` 与 `scan/` 只在服务器布局下存在——`load_nc_values` 因此只在服务器布局可用。

## 7. 由本文派生出的落地改动

| 改动 | 位置 |
|---|---|
| 数据层 10 个函数 + 全部断言 | `primitives.py` 末尾「LAION 数据层」 |
| 能力表、读取约定、禁用直接 `np.load` | `prompts/laion_spec.md` §2–3 |
| 服务器冒烟 13 项（含 3 项负向拦截） | 实测通过：`describe / load_metadata / load_responses×3 / 跨协议拦截×3 / load_stimuli / 未知图名拦截 / load_features×3 / load_nc_values / load_session_responses / verify_alignment` |

---

## 8. 预测权重束（`laion_individual_bundle`）

服务于 `predict_roi` 的 20 个 LAION Individual checkpoint，作为**默认可选能力**存在。

| 项 | 值 |
|---|---|
| 路径 | `~/projects/revision/laion_individual_bundle`（与 `laion_bundle` 同级，`Reproduction.__init__` 自动探测） |
| 权威源 | `~/projects/revision/results/laion_voxelz_v1/main_adamw_accum1_20261123/individual20k/` |
| 构建方式 | `cp -al` 同盘硬链接，0 额外磁盘占用（实测两侧 inode 同为 `119125566`） |
| 文件数 | **恰好 20**（5 被试 × 4 主 ROI），哈希与 `primitives.INDIVIDUAL_SHA256` **20/20 一致** |

**不要找错目录。** `results/individual20k/` 下也有同名 20 个文件，但哈希与 pin **0/20 一致**——那是旧版（非 v1 协议）。实测 `results/` 下同名文件共 19 份，只有 `laion_voxelz_v1/main_adamw_accum1_20261123/individual20k/` 这一套与 pin 完全吻合。

**目录约束**：`brain_bundle_digest()` 要求目录内条目集合恰好等于 20 个 checkpoint 文件名，**不能放 README / manifest / 隐藏文件**，否则直接 `ValueError`。

**挂载行为（实测）**：`response_source="measured"` 时 `/inputs/brain` 不挂载；`model` / `both` 时挂载。即权重可用不代表会被使用。

**身份记录的一个副作用**：`self.inputs` 在 `__init__` 阶段对所有已探测资产取摘要（含 brain），因此即使某次运行选择只用实测，该运行的可续跑身份仍依赖 brain bundle 的内容。更换 brain bundle 后，一个纯实测运行也会被判 "Run inputs changed"。属过严而非错误，暂不处理。
