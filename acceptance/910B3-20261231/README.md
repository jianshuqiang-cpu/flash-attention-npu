# 910B3 性能归档 · 2026-12-31

[逐 case 测试结果](../逐%20case%20测试结果.xlsx) · [FA2、FA3、FA4 与 FIA、FAS 逐场景对比](910B3_FA2_FA3_FA4_对比_FIA_FAS_逐场景.xlsx) · [场景汇总 CSV](场景汇总.csv)

本次归档覆盖北京时间 2026 年 12 月 30 日晚至 31 日凌晨的 **6,480 个 BF16 前向用例**。设备为 Ascend 910B3，main 提交为 [f6e25b568698](https://github.com/MinghuasLab/flash-attention-npu/commit/f6e25b56869882b0f06f3e6d370a20b22275685f)，CANN 9.3.0-beta.2。未采集反向或数值精度结果。

| 场景 | 计划用例 | 每个 FA 版本与 FIA 配对 | 每个 FA 版本与 FAS 配对 |
|---|---:|---:|---:|
| Decode | 2,360 | 2,350 | 2,350 |
| Prefill | 2,360 | 2,197 | 2,360 |
| Train-FWD | 1,760 | 1,760 | 1,760 |
| 合计 | 6,480 | 6,307 | 6,470 |

**Prefill 和 Train-FWD 合并后，FA4 对 FIA 的 3,957 例算术平均为 1.0164×，几何平均为 0.9949×。** 每例以同卡同会话的基线主核耗时中位数除以 FA 主核耗时中位数。每次计时只取一个主核的 Task Duration。各用例等权，加速比大于 1× 表示 FA 更快。该输入清单经过历史筛选，结果仅适用于这批用例。

联合工作簿的 910B3 页沿用全局 case_id。BE、BF 分别为相对 FIA 和 FAS 的加速比，BG、BH 为两组基线耗时（ms），BI、BJ 标明对比口径或缺项原因。10 例 Decode 未通过显存预检。163 例 Prefill 的 HeadDim 为 72，FIA 报错 561103，其余四项实测结果均保留。空白计时不参与平均。分页输入中 FIA 使用原生页表，FAS 使用还原后的连续 KV，耗时排除 KV 转换。

## 下载与校验

完整包包含逐例 JSON、主核逐轮数据、性能 CSV、输入参数、四个工作簿和采集证据。下载当前目录全部 3 个分卷及 [SHA256SUMS](SHA256SUMS)，确认各文件在同一目录中。Windows 可用 7-Zip 打开第一个分卷。Linux 在下载目录执行以下命令。

```bash
cat 910B3-全性能-20261231.zip.0?? > 910B3-全性能-20261231.zip
sha256sum --check SHA256SUMS
unzip 910B3-全性能-20261231.zip
(cd 910B3-全性能-20261231 && sha256sum --check SHA256SUMS)
```

完整包共 98,641,616 字节。SHA-256 为 `0de0ef1c2108922a73d07d0774e36285156bbe4a65f4711a4eb44dda74ae85e4`。
