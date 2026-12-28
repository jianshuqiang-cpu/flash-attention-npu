# 910C 前向验收数据（2026-12-29）

**Ascend910_9382 · CANN 9.3.0.beta.2 · BF16 · 6,480 个输入**

本目录归档本机测得的 FA2、FA3、FA4 结果。每版覆盖 Decode 2,360 例、Prefill 2,360 例和 Train-FWD 1,760 例。1,580 个分页输入的 block size 为 256。已排除历史超时、OOM 和反向任务。该集合曾按测得的加速比筛选，结果仅适用于这批输入。

## 文件

| 用途 | 工作簿或清单 | 报告和证据 |
|---|---|---|
| 逐例对照 | [联合逐例结果](../逐%20case%20测试结果.xlsx) · [联合输入参数](../输入%20case%20详细参数.xlsx) | [6,480 例清单](manifest.json) |
| 性能 | [910C 性能工作簿](性能/910性能结果-Roofline.xlsx) · [场景汇总](性能/场景汇总.csv) · [Bound 分类](性能/Bound分类.csv) | [性能报告](性能/910性能报告-Roofline.md) · [性能证据与脚本](性能/910性能证据-Roofline.zip) |
| 抽样精度 | [910C 精度工作簿](精度/910精度结果.xlsx) · [场景汇总](精度/场景汇总.csv) | [精度说明](精度/精度说明.md) · [精度向量与脚本](精度/910精度证据.zip) |
| 核验 | [版本和二进制摘要](核验/环境与来源.json) · [联合表检查脚本](核验/verify_910c.py) | [性能统计](核验/性能统计.json) · [精度统计](核验/精度统计.json) · [联合表校验](核验/交付校验.json) |

## 如何查看联合工作簿

两个工作簿均新增 `910C` 页。输入清单和 [950PR 原包](../950PR-20261229/README.md) 内的 `manifest.json` 逐字节一致。联合表的 B 列是从 1 开始的报告序号，原始用例编号见参数表的 `source_case_id`。结果按 B 列和 C 列区分 19,440 个版本记录。用参数表的 `uid` 和版本关联证据包中的 `performance.csv` 与 `scores.csv`。v2、v3、v4 分别对应 FA2、FA3、FA4。

- **F 至 H** 展示九项可用流水中的最高字段、占比及 Bound。并列字段均保留。参照[华为 msOpProf 指南](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/devaids/optool/docs/en/user_guide/msopprof_user_guide.md)的 Roofline 规则，用已有的有效 FLOPs、逻辑字节数和主核耗时计算 Performance Ratio。该值等于 `max(MFU, 逻辑 MBU)`。此口径不提供各硬件通路的原生 Roofline 测量。H 列沿用 950PR 页的名称，Latency Bound 的 Compute、Memory、Pipeline 分别对应性能包中的三个 latency 子类。Fixpipe 参与 F、G 列展示，H 列采用指南列出的流水。AH 至 AQ 中的 AN 列为本机未提供的 AIC MTE3，留空。
- **I 至 N** 按算术强度所在区间选择 MFU 或逻辑 MBU，基线与 FA 采用同一指标。M 列为两者利用率之比，N 列为主核加速比。910C 使用 353.8944 TFLOP/s 和 1,600 GB/s 两个峰值。逻辑 MBU 保留原始比值，可能超过 100%，不能等同于物理带宽占用率。
- **P 至 R** 为毫秒。P 是 FA，Q 和 R 是同一输入的 torch_npu 基线。Decode 对 FIA，Prefill 和 Train-FWD 对 FAS。只统计 msprof 主核 Task Duration 的中位数。独立基线按输入去重，共 6,480 条。
- **O 及 S 至 AG** 展示已有抽样位置的双标杆等级与误差。Golden 采用 CPU FP32 Attention，FA 与标杆均和同一 Golden 比较。MARE、MERE 使用常规值域，RMSE 覆盖所有抽样元素。小值域不单独考核。V、AC、AG 留空，W 为“不考核”。等级不外推到未抽样的输出。

## 910C 结果

| 版本 | 相对基线几何均值 | 平均 MFU | 平均逻辑 MBU | 最高 L2 | 最高 L1 | 仅 L0 | 需 CT |
|---|---:|---:|---:|---:|---:|---:|---:|
| FA2 | 1.0869× | 22.79% | 25.66% | 6,476 | 4 | 0 | 0 |
| FA3 | 1.0806× | 22.84% | 25.05% | 6,475 | 5 | 0 | 0 |
| FA4 | 1.0786× | 22.40% | 25.52% | 6,467 | 13 | 0 | 0 |

- 采用原采集构建 `16908efb` 和 `283efaa0`。19,440 条 FA 记录和 6,480 条基线共匹配 95,652 个主核样本。582 例采用原复测结果，5,898 例沿用原始计时。199 例额外缓存对照和 123 条 PMU 单采仅供核验。归档时没有重跑性能测试。
- 仅统计 FA 版本记录时，Memory Bound 有 1,694 条，Latency Bound 下的 Compute、Memory、Pipeline 分别为 12,575、4,478、693 条。Compute Bound 为 0。包含基线的统计见性能报告。
- 每版核验 25,885 个向量，共 3,888,224 个元素。三版共 19,418 条达到 L2，22 条最高达到 L1，涉及 17 个输入。全部满足 L0，未触发 CT。

## 离线核验

在本目录运行以下命令。两个证据包分别解压，避免同名文件混合。使用 Python 3.10 或更高版本，抽样精度复核依赖 NumPy，联合表检查依赖 openpyxl。复核不需要 NPU。

```bash
sha256sum -c SHA256SUMS
python 核验/verify_910c.py
unzip -q 性能/910性能证据-Roofline.zip -d perf_910c
unzip -q 精度/910精度证据.zip -d accuracy_910c
(cd perf_910c && sha256sum --quiet -c SHA256SUMS && python verify_performance.py)
(cd accuracy_910c && sha256sum --quiet -c SHA256SUMS && python verify_accuracy.py)
```

性能包的 `replay/` 保存原机采集脚本，`source.json` 列出提交和扩展二进制摘要。精度包的 `cases.json`、`points.csv` 和 `vectors/` 记录输入、抽样坐标及输出，支持独立复算。
