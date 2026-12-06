# Ascend 950 FA3 的 MXFP8 前向

MXFP8 用一个字节保存每个数值，每 32 个数值再共用一个表示缩放倍数的指数。一个数的实际值等于 E4M3FN 数值乘以它所在组的 E8M0 scale。FA3 把数值和 scale 一起送进 950 的矩阵计算单元。

## arch35 中两条路径的区别

对照版本为 ops-transformer `01241e25d73b` 的 fused_infer_attention_score。下表比较其中的非量化 GQA 和 Q/K/V 全量 MXFP8 前向。[arch35 源码](https://gitcode.com/cann/ops-transformer/tree/01241e25d73b65210574c81442711b07b8bb123d/attention/fused_infer_attention_score/op_kernel/arch35)

| 计算环节 | arch35 非量化 | arch35 MXFP8 |
| --- | --- | --- |
| QKᵀ | Cube 直接读 FP16/BF16 的 Q、K，调用 `MatmulBase` 等矩阵乘 | Cube 另读 Q、K 的 E8M0 scale，沿通道 D 每 32 个数一组，通过 `MatmulFullMX` 计算分数 |
| Softmax → PV | Vector 做 mask 和 online softmax，再将 P 交给普通矩阵乘 | Vector 在维护行最大值和归一化和的同时，把 P 转为 FP8，并将 P 与它的 E8M0 scale 写入 L1，供 PV 使用。该路径还处理调用者的 `pScaleValue` |
| V 与分页 | Cube 从相应 KV 页读 V | PV 的归约方向是 KV 序列，V 的每个通道沿 32 个 token 共用一个 scale。分页时 V 和 scale 使用同一物理页号 |
| 调度 | 按非量化模板选择 Cube、Vector 和分片路径 | 独立全量化模板区分 prefill 和 decode，prefill 设置 `useDn`。向 Cube 供数时还要安排 scale 的布局和搬运 |

非量化路径的两次矩阵乘入口见 `fia_block_cube_noquant_gqa.h`。MX 的两次乘法及 scale 寻址在 `fia_block_cube_fullquant_mx.h`，P 的转换在 `fia_block_vec_fullquant_mx.h`，调度在 `fia_arch35_fullquant.h` 和 `fia_template_dispatcher.h`。

## FA3 的接口和数据布局

`flash_attn_func` 支持定长 BSND，`flash_attn_varlen_func` 支持打包 TND，`flash_attn_with_kvcache` 支持读取稠密缓存或每页 128 个 token 的分页缓存。三者均支持 Dq = Dk = Dv 为 128 或 192，以及 MHA、GQA、causal、滑窗、softcap 和 KV 分片。返回值是 BF16 输出，可选 FP32 LSE。该接口用于前向推理。

| 数据 | scale 形状 | 分组方向 |
| --- | --- | --- |
| Q/K `[..., H, D]` | `[..., H, D/64, 2]` | 每个 token、每个 head 沿 D 分组 |
| 稠密 V `[B,S,H,D]` | `[B,ceil(S/64),H,D,2]` | 每个 batch、head 和通道沿 S 分组 |
| 分页 V `[P,128,H,D]` | `[P,2,H,D,2]` | 每个物理页内沿 token 分组 |
| 打包 V `[T,H,D]` | `[sum(ceil(Sᵢ/64)),H,D,2]` | 每条序列从新的一组开始，Sᵢ 是该序列在张量中实际占用的行数 |

最后一维的两个字节分别对应前、后 32 个值。打包 V 时先对各序列单独调用 `quantize_mxfp8(..., operand="v")`，再沿第 0 维分别拼接数值和 scale。可直接传 E8M0 张量，也可传相同编码的 `uint8` 张量。

```python
import torch
from flash_attn_npu_3 import flash_attn_func, get_scheduler_metadata, quantize_mxfp8

def make(shape, operand):
    x = torch.randn(shape, device="npu", dtype=torch.bfloat16)
    return quantize_mxfp8(x, operand=operand)

q, qs = make((2, 4, 8, 128), "q")
k, ks = make((2, 96, 2, 128), "k")
v, vs = make((2, 96, 2, 128), "v")
lengths = torch.full((2,), 96, dtype=torch.int32, device="npu")
md = get_scheduler_metadata(2, 4, 96, 8, 2, 128, lengths, quant_mode="mxfp8")
out, lse = flash_attn_func(
    q, k, v, q_descale=qs, k_descale=ks, v_descale=vs, quant_mode="mxfp8",
    scheduler_metadata=md, causal=True, return_attn_probs=True,
)
```

省略 `scheduler_metadata` 时，FA3 在当前 NPU 流上用 AICPU 读取长度并生成计划。显式计划是连续的 `uint8` 张量，包含每条序列的起点、有效长度、V scale 起点、任务分配和分片合并信息，可以 `clone()` 或 `copy_()` 后复用。显式计划也记录分片容量，前向可以省略 `num_splits`。长度改变时，用相同的静态配置和新长度再次调用 `get_scheduler_metadata(..., out=md)`，即可保留图捕获时的地址。打包序列有填充时，传入 `cu_seqlens_k` 表示物理起点，`cache_seqlens` 表示有效 KV 行数，`seqused_q` 表示有效 Q 行数。建表后前向直接读取计划中的有效长度。设备侧长度检查失败时，新建计划的前向返回零输出和正无穷 LSE。原地刷新失败时会保留上次有效计划。

分页缓存的 `flash_attn_with_kvcache_lean` 也接受已准备好的 MXFP8 metadata 和三组 scale。自动分片按滑窗内实际可见的 KV 页数选择。静态窗宽已经能确定无需分片时，新计划只分配一个分片的容量，前向直接写回 O 和可选 LSE。

FA3 在原生 Cube/Vector kernel 中采用 FIA 全 MXFP8 Prefill 的 P 计算，内部 `quant_scale_p=1`。QK、归一化和、PV 累加与分片合并使用 FP32，P 以 E4M3FN 参与 PV。输出归一化直接用分子除以分母，最终 BF16 对恰在中点的值向远离零的方向舍入。[矩阵流水](kernel.cpp) · [P 量化](vector_exact.hpp) · [AICPU 调度](metadata.hpp) · [数值与图测试](../../../../tests/test_flash_attn_npu_v3_mxfp8.py)

## 512-token 外层分块

每个任务在自己的可见 KV 分片内按 512 个 token 分块，每块含至多四个 128-token Cube 子块。前后两个 256-token 半块各自更新行最大值，将本地最大值向上取到 ln(2) 的整数倍并与历史最大值合并。Vector 用该基准计算 FP32 指数，直接舍入成 E4M3FN。若后半块提高了基准，Cube 通过前半块的 E8M0 scale 补偿，归一化和使用 FP32 补偿。尾块只处理实际存在的子块。

在同一个 Cube 核上，调度沿用全 BF16 FA3 的两组前瞻。Cube 可以先给后续 Q 块或 head 发出 QK，再依次完成先前块的 PV。L1 的三个位置循环保存待用的 P 和 scale，K 在发出 QK 时搬入，V 在执行对应 PV 时搬入。Vector 为排队中的每一组保存行缩放因子，并在每个任务的末组保存归一化所需的统计量。切换 Q 块、head 或 KV 分片时可以继续发出 QK，核退出前收完剩余 PV。

三个 MXFP8 前向接口均可使用 `quant_mode="mxfp8"`，其别名为 `"mxfp8_512"`。保留的 `"mxfp8_paired_q"` 入口在 D128 Prefill 使用 FIA arch35 全 MXFP8 的 Cube 和 Vector 设备模板。每个核按 batch、Q head、128 行 Q 块的顺序处理。Q 和 scale 在两个槽间轮换，每个 Q head 各自读取 K/V。L1 中三期 P 和 scale 共用 198 KiB，两个 Q 槽共用 33 KiB，K/V 和 scale 轮流用四个槽，共 132 KiB。每个满 512-token 块分两次把 256-token 的 QK 写到 UB，PV 按 Q 行写回 UB。最终 BF16 输出在累加器上原地转换。LSE 开启时每个 Vector 核分配 230.75 KiB UB。

连续行的稠密和分页输入均可进入这条流水。D192、分片、滑窗、softcap、带填充的 Q、无效页和全掩码行等情形沿用 FA3 单 Q 的语义。公开接口的输出和 LSE 排列保持 FA3 约定。所有模式共用 metadata。新建的 D128 Prefill 计划在原有描述符之后存放按有效长度计算的每核范围，支持原地刷新和图回放。原有 v4 计划和副本也可直接使用。

构建这一入口需要 CANN ops-transformer 包内的 `fused_infer_attention_score/op_kernel/arch35` 和 `common` 设备头文件，构建脚本从 `ASCEND_OPP_PATH` 或 toolkit 的 `opp` 查找。FA3 主核直接编译这些模板，运行时由 FA3 自己发射。

```python
q, qs = make((1, 256, 8, 128), "q")
k, ks = make((1, 1024, 2, 128), "k")
v, vs = make((1, 1024, 2, 128), "v")
lengths = torch.tensor([1024], dtype=torch.int32, device="npu")
md = get_scheduler_metadata(1, 256, 1024, 8, 2, 128, lengths, causal=True, quant_mode="mxfp8")
out, lse = flash_attn_func(
    q, k, v, q_descale=qs, k_descale=ks, v_descale=vs, quant_mode="mxfp8_512",
    scheduler_metadata=md, causal=True, return_attn_probs=True,
)
```

## 950DT 上的同输入对照

在 Ascend 950DT、CANN 9.2.1 上，对 D128、B1、Q16K、KV32K、Hq/Hkv=16/1 的右对齐全因果 Prefill 使用相同的 MXFP8 Q/K/V 和 scale。连续 TND 和每页 128 token 的分页布局分别与 FIA（`quant_scale_p=1`）对照，33,554,432 个 BF16 输出元素和 262,144 个 FP32 LSE 元素均逐位相同。对应连续输入下，两者的 O 相对 FP32 标准注意力的 L2 误差均为 2.9419%。这些数值对应上述实测输入。
