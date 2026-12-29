# 910C 原始采集证据

以下两个文件与历史提交 `e4f0ab9` 中的原包一致。查看最终结果请使用[三平台合并表](../逐%20case%20测试结果.xlsx)或[联合验收 ZIP](../910C-950PR-GPU-联合验收-20261229.zip)。GPU 页预留，原始证据保存在各自的平台目录中。

| 文件 | 内容 |
|---|---|
| [性能证据](性能/910性能证据-Roofline.zip) | 主核计时、流水、Bound 分类、对照实验、性能报告及采集和核验脚本 |
| [精度证据](精度/910精度证据.zip) | CPU FP32 Golden、抽样坐标、FA 与基线输出、精度等级和核验脚本 |
| [用例清单](manifest.json) | 6,480 个 BF16 前向输入，与 [950PR 原始验收包](../950PR-20261229/README.md)中的清单一致 |

## 校验和解压

在本目录执行以下命令。两个证据包分别解压，避免同名文件混在一起。性能核验需要 Python 3.10 或更高版本，精度核验还需要 NumPy。

```bash
sha256sum --check SHA256SUMS
unzip -q 性能/910性能证据-Roofline.zip -d perf_910c
unzip -q 精度/910精度证据.zip -d accuracy_910c
(cd perf_910c && sha256sum --quiet --check SHA256SUMS && python verify_performance.py)
(cd accuracy_910c && sha256sum --quiet --check SHA256SUMS && python verify_accuracy.py)
```

原包内保留了历史采集和诊断材料。合并表按平台、case_id 和版本仅列出最终结果。
