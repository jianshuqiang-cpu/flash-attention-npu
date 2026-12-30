# 950PR 性能归档 · 2026-12-30

[逐 case 测试结果](../逐%20case%20测试结果.xlsx) · [FA3、FA4 与 FIA、FAS 对比工作簿](950PR_FA3_FA4_对比_FIA_FAS_逐场景.xlsx) · [场景数据](场景汇总.csv)

950PR 页的 BE、BF 列分别为相对 FIA、FAS 的加速比，BG、BH 为耗时（ms），BI、BJ 标明同卡同会话或跨批参考。原有基线、Speedup 和抽样精度字段保持原口径。补采使用 256 MiB 扫缓存，原 FA 计时的缓存条件见 Z 列。分页输入中 FIA 使用原生页表，FAS 使用连续 KV，主核耗时不包含页表还原。

完整包内含两批性能 CSV、逐例 JSON、工作簿、输入参数及性能采集证据。下载同目录全部 3 个分卷和 SHA256SUMS。Windows 使用 7-Zip 打开第一个分卷，Linux 在下载目录执行以下命令。

```bash
cat 950PR-全性能-20261230.zip.0?? > 950PR-全性能-20261230.zip
sha256sum --check SHA256SUMS
unzip 950PR-全性能-20261230.zip
(cd 950PR-全性能-20261230 && sha256sum --check SHA256SUMS)
```

完整包共 91,447,111 字节。SHA-256 为 `223e3187116bdff4fc80476208140edc2e5e795d0b232002d7de4b495ac1342f`。
