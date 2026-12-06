# Copyright (c) 2026, Minghua Shen.

import torch
import torch_npu


def quantize_mxfp8(tensor, *, operand):
    """Quantize an FA3 input on Ascend 950, returning (E4M3FN data, E8M0 scale).

    Use operand="q" or "k" for channel groups and "v" for token groups.
    A rank-4 V is a BSND batch or a physical page pool. A rank-3 V is **one**
    TND sequence. For packed batches, quantize each sequence's V separately
    and concatenate both data and scales along the leading dimension.
    """
    if operand not in ("q", "k", "v") or tensor.ndim not in (3, 4):
        raise ValueError("expected a rank-3 or rank-4 FA3 tensor and operand='q', 'k' or 'v'")
    if tensor.dtype not in (torch.float16, torch.bfloat16) or tensor.device.type != "npu":
        raise ValueError("MXFP8 quantization requires FP16 or BF16 input on an NPU")
    if tensor.shape[-1] not in (128, 192):
        raise ValueError("MXFP8 attention supports head dimensions 128 and 192")
    scale_dtype = getattr(torch, "float8_e8m0fnu", torch.uint8)
    axis = tensor.ndim - 3 if operand == "v" else tensor.ndim - 1
    # Quantize the reduction axis of the corresponding matrix product.
    if tensor.numel() == 0:
        scale_shape = list(tensor.shape)
        scale_shape[axis] = (scale_shape[axis] + 63) // 64
        return (
            tensor.new_empty(tensor.shape, dtype=torch.float8_e4m3fn),
            tensor.new_empty((*scale_shape, 2), dtype=scale_dtype),
        )
    source = tensor.movedim(axis, -1).contiguous()
    data, scale = torch_npu.npu_dynamic_mx_quant(
        source,
        axis=-1,
        dst_type=torch.float8_e4m3fn,
        block_size=32,
        round_mode="rint",
        scale_alg=1,
    )
    # Move raw one-byte values to preserve their encoding on every torch_npu version.
    data = data.view(torch.uint8).movedim(-1, axis).contiguous().view(data.dtype)
    scale = scale.view(torch.uint8).movedim(-2, axis).contiguous().view(scale_dtype)
    return data, scale
