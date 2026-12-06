# Copyright (c) 2023, Tri Dao.
# Modified by Minghua Shen, 2026.

from typing import List, Optional, Tuple, Union

import torch
from torch.utils import _python_dispatch

# isort: off
import flash_attn_npu_3_950
# isort: on

if torch.__version__ >= "2.4.0":
    _torch_custom_op_wrapper = torch.library.custom_op
    _torch_register_fake_wrapper = torch.library.register_fake
else:

    def _noop_custom_op_wrapper(name, fn=None, /, *, mutates_args, device_types=None, schema=None):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    def _noop_register_fake_wrapper(op, fn=None, /, *, lib=None, _stacklevel=1):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    _torch_custom_op_wrapper = _noop_custom_op_wrapper
    _torch_register_fake_wrapper = _noop_register_fake_wrapper


_LAYOUT_TND = 0
_LAYOUT_BSND = 1
_LAYOUT_BNSD = 2
_MX_NATIVE_E8M0 = getattr(flash_attn_npu_3_950, "_mxfp8_supports_e8m0_scale", False)


def _maybe_contiguous(x):
    """Make tensors fully contiguous for kernels that use linear GM offsets."""
    return x.contiguous() if x is not None and not x.is_contiguous() else x


def _contiguous_all(tensors):
    """One-pass contiguity normalization (avoids a helper call per tensor)."""
    out = []
    for t in tensors:
        out.append(t if t is None or t.is_contiguous() else t.contiguous())
    return out


def _transposed_bnsd_view(t):
    """``t.transpose(1, 2)`` if ``t`` is a contiguous BNSD tensor seen as BSND, else ``None``."""
    if t is None or t.dim() != 4 or t.is_contiguous():
        return None
    _, n1, _, n3 = t.shape
    if t.stride(3) == 1 and t.stride(1) == n3 and t.stride(2) == n1 * n3:
        return t.transpose(1, 2)
    return None


def _detect_layout(q, k, v, page_table, cu_seqlens_k):
    """Return ``(layout, q, k, v, out_transposed)``: the layout code shared with the C++
    host, the operands to hand the kernel, and whether ``out`` must be transposed back to
    match the shape of the query the caller passed in.

    Only a stride match selects BNSD; otherwise rank-4 operands are read as BSND. Paged and
    cu-packed (TND) Q/K/V are never BNSD.
    """
    if k is not None and v is not None and v.dim() != k.dim():
        raise RuntimeError(
            "flash_attn_npu_3_950: key and value must have the same rank for layout detection"
        )

    if q.dim() != 4 or k.dim() != 4 or page_table is not None or cu_seqlens_k is not None:
        return _LAYOUT_BSND, q, k, v, False

    q_bnsd = _transposed_bnsd_view(q)
    k_bnsd = _transposed_bnsd_view(k)
    v_bnsd = _transposed_bnsd_view(v)
    # A singleton sequence/head axis has identical BSND and BNSD storage.
    # Let a non-degenerate FP8 operand anchor layout detection for MQA and Q=1.
    if q.dtype == torch.float8_e4m3fn and any(x is not None for x in (q_bnsd, k_bnsd, v_bnsd)):
        if q_bnsd is None and q.is_contiguous() and (q.shape[1] == 1 or q.shape[2] == 1):
            q_bnsd = q.transpose(1, 2)
        if k_bnsd is None and k.is_contiguous() and (k.shape[1] == 1 or k.shape[2] == 1):
            k_bnsd = k.transpose(1, 2)
        if v_bnsd is None and v.is_contiguous() and (v.shape[1] == 1 or v.shape[2] == 1):
            v_bnsd = v.transpose(1, 2)
    if q_bnsd is not None and k_bnsd is not None and v_bnsd is not None:
        return _LAYOUT_BNSD, q_bnsd, k_bnsd, v_bnsd, True

    return _LAYOUT_BSND, q, k, v, False


def _paged_kv_inner_layout(x):
    """Return the packed inner layout of a logical [page, token, head, dim] cache."""
    if x is None or x.dim() != 4:
        return None
    page_size, num_heads, head_dim = x.shape[1:]
    if x.stride(1) == num_heads * head_dim and x.stride(2) == head_dim and x.stride(3) == 1:
        return "BBND"
    if x.stride(1) == head_dim and x.stride(2) == page_size * head_dim and x.stride(3) == 1:
        return "BNBD"
    return None


def _prepare_forward_qkv(q, k, v, page_table, *, append_kv):
    """Apply the same forward stride policy as FA4 and FIA.

    Dense operands use fixed packed kernel strides and are materialized. Paged
    K/V remain zero-copy when both caches have the same packed BBND or BNBD
    inner layout; dimension 0 may still be strided. Other paged views fall
    back to packed BBND storage. The all-FP8 path uses packed BBND storage.

    Append-KV is the exception: replacing a cache with a temporary contiguous
    copy would lose the API's in-place cache update, so an unsupported cache
    view is rejected instead of copied.
    """
    # Packed contiguous paged caches are already the BBND kernel layout, so the
    # common steady-state call skips the inner-layout probing entirely.
    if page_table is not None and q.dtype != torch.float8_e4m3fn and k.is_contiguous() and v.is_contiguous():
        return (q if q.is_contiguous() else q.contiguous()), k, v
    q = q.contiguous()
    # The FP8 kernel still uses packed page addressing.
    if page_table is None or q.dtype == torch.float8_e4m3fn:
        if append_kv and (not k.is_contiguous() or not v.is_contiguous()):
            raise RuntimeError(
                "FA3 append-KV requires contiguous dense K/V caches because the caches are updated in place"
            )
        return q, k.contiguous(), v.contiguous()

    key_layout = _paged_kv_inner_layout(k)
    value_layout = _paged_kv_inner_layout(v)
    if key_layout is not None and key_layout == value_layout:
        return q, k, v
    if append_kv:
        raise RuntimeError(
            "FA3 append-KV requires paged K/V caches with the same packed BBND or BNBD inner layout"
        )
    return q, k.contiguous(), v.contiguous()


def _validate_varlen_query(q, cu_seqlens_q, *, max_seqlen_q=None):
    if q.dim() != 3:
        raise RuntimeError(f"q must be 3-dimensional; got {q.dim()} dimensions")
    if cu_seqlens_q.numel() <= 1:
        raise RuntimeError("batch size must be positive")
    # max_seqlen_q == 0 is the paged TND fast path, where every sequence has
    # qlen 0. The training varlen API omits this argument and rejects any
    # empty packed query, including one whose prefix still claims tokens.
    if q.shape[0] == 0 and max_seqlen_q != 0:
        raise RuntimeError("total_q must be positive (q must contain at least one query token)")


def _flash_attn_forward_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_new: Optional[torch.Tensor],
    v_new: Optional[torch.Tensor],
    qv: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    cu_seqlens_k_new: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    page_table: Optional[torch.Tensor],
    kv_batch_idx: Optional[torch.Tensor],
    leftpad_k: Optional[torch.Tensor],
    rotary_cos: Optional[torch.Tensor],
    rotary_sin: Optional[torch.Tensor],
    seqlens_rotary: Optional[torch.Tensor],
    q_descale: Optional[torch.Tensor],
    k_descale: Optional[torch.Tensor],
    v_descale: Optional[torch.Tensor],
    softmax_scale: Optional[float],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    attention_chunk: int,
    softcap: float,
    rotary_interleaved: bool,
    scheduler_metadata: Optional[torch.Tensor],
    num_splits: int,
    pack_gqa: Optional[bool],
    sm_margin: int,
    return_softmax_lse: bool,
    layout: int,
    mixed_launch: Optional[List[int]] = None,
    profile_kvcache: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if cu_seqlens_q is not None:
        _validate_varlen_query(q, cu_seqlens_q, max_seqlen_q=max_seqlen_q)
    q, k, v = _prepare_forward_qkv(
        q, k, v, page_table, append_kv=k_new is not None or v_new is not None
    )
    (
        k_new,
        v_new,
        q_descale,
        k_descale,
        v_descale,
        cu_seqlens_q,
        cu_seqlens_k,
        cu_seqlens_k_new,
        seqused_q,
        seqused_k,
        page_table,
        kv_batch_idx,
        leftpad_k,
        rotary_cos,
        rotary_sin,
        seqlens_rotary,
    ) = _contiguous_all(
        (
            k_new,
            v_new,
            q_descale,
            k_descale,
            v_descale,
            cu_seqlens_q,
            cu_seqlens_k,
            cu_seqlens_k_new,
            seqused_q,
            seqused_k,
            page_table,
            kv_batch_idx,
            leftpad_k,
            rotary_cos,
            rotary_sin,
            seqlens_rotary,
        )
    )

    paired_prefill = getattr(scheduler_metadata, "paired_prefill", None) if scheduler_metadata is not None else None
    fd_active_cores = getattr(scheduler_metadata, "fd_active_cores", None) if scheduler_metadata is not None else None
    fd_workspace_bytes = (
        getattr(scheduler_metadata, "fd_workspace_bytes", None) if scheduler_metadata is not None else None
    )
    out_t, softmax_lse, out_accum, softmax_lse_accum = flash_attn_npu_3_950.fwd(
        q,
        k,
        v,
        k_new,
        v_new,
        qv,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        cu_seqlens_k_new,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        page_table,
        kv_batch_idx,
        leftpad_k,
        rotary_cos,
        rotary_sin,
        seqlens_rotary,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        attention_chunk,
        softcap,
        rotary_interleaved,
        scheduler_metadata,
        num_splits,
        pack_gqa,
        sm_margin,
        return_softmax_lse,
        layout,
        paired_prefill,
        fd_active_cores,
        fd_workspace_bytes,
        mixed_launch,
        profile_kvcache,
        device_fd=getattr(scheduler_metadata, "_device_fd_key", None) is not None,
    )

    if out_accum is None:
        out_accum = torch.tensor([], device=out_t.device)
    if softmax_lse_accum is None:
        softmax_lse_accum = torch.tensor([], device=out_t.device)

    return out_t, softmax_lse, out_accum, softmax_lse_accum


_flash_attn_forward = _torch_custom_op_wrapper(
    "flash_attn_npu_3_950_C::_flash_attn_forward", mutates_args=(), device_types="npu"
)(_flash_attn_forward_impl)


def _can_use_eager_forward(tensors):
    # The inference API has no backward. Ordinary eager tensors can enter the
    # same validated implementation directly; tracing/transforms still see the
    # registered custom op and its fake implementation.
    if torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.jit.is_scripting():
        return False
    in_dispatch_mode = getattr(_python_dispatch, "is_in_torch_dispatch_mode", None)
    if (
        in_dispatch_mode is None
        or in_dispatch_mode()
        or torch.overrides._get_current_function_mode() is not None
    ):
        return False
    if (
        torch._C._are_functorch_transforms_active()
        or torch._C._dispatch_tls_is_dispatch_key_included(torch._C.DispatchKey.Functionalize)
    ):
        return False
    tensor_type = torch.Tensor
    for t in tensors:
        if t is not None:
            if t.__class__ is not tensor_type or t.requires_grad:
                return False
    return True


@_torch_register_fake_wrapper("flash_attn_npu_3_950_C::_flash_attn_forward")
def _flash_attn_forward_fake(
    q,
    k,
    v,
    k_new,
    v_new,
    qv,
    out,
    cu_seqlens_q,
    cu_seqlens_k,
    cu_seqlens_k_new,
    seqused_q,
    seqused_k,
    max_seqlen_q,
    max_seqlen_k,
    page_table,
    kv_batch_idx,
    leftpad_k,
    rotary_cos,
    rotary_sin,
    seqlens_rotary,
    q_descale,
    k_descale,
    v_descale,
    softmax_scale,
    causal,
    window_size_left,
    window_size_right,
    attention_chunk,
    softcap,
    rotary_interleaved,
    scheduler_metadata,
    num_splits,
    pack_gqa,
    sm_margin,
    return_softmax_lse,
    layout,
    mixed_launch=None,
    profile_kvcache=False,
):
    is_varlen_q = cu_seqlens_q is not None
    if is_varlen_q:
        _validate_varlen_query(q, cu_seqlens_q, max_seqlen_q=max_seqlen_q)
    out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
    head_size_v = v.size(-1)

    if is_varlen_q:
        total_q = q.size(0)
        num_heads = q.size(1)
        out = torch.empty((total_q, num_heads, head_size_v), dtype=out_dtype, device=q.device)
        softmax_lse = (
            torch.empty((num_heads, total_q), dtype=torch.float32, device=q.device)
            if return_softmax_lse
            else torch.empty((0,), dtype=torch.float32, device=q.device)
        )
    else:
        if layout == _LAYOUT_BNSD:
            batch_size, num_heads, seqlen_q, _ = q.shape
        else:
            batch_size, seqlen_q, num_heads, _ = q.shape
        out = torch.empty(
            (batch_size, seqlen_q, num_heads, head_size_v), dtype=out_dtype, device=q.device
        )
        softmax_lse = (
            torch.empty((batch_size, num_heads, seqlen_q), dtype=torch.float32, device=q.device)
            if return_softmax_lse
            else torch.empty((0,), dtype=torch.float32, device=q.device)
        )

    out_accum = torch.tensor([], device=q.device)
    softmax_lse_accum = torch.tensor([], device=q.device)
    return out, softmax_lse, out_accum, softmax_lse_accum


@_torch_custom_op_wrapper(
    "flash_attn_npu_3_950_C::_flash_attn_backward",
    mutates_args=("dq", "dk", "dv"),
    device_types="npu",
)
def _flash_attn_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    is_causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    deterministic: bool = False,
    sm_margin: int = 0,
) -> torch.Tensor:
    # Same storage detection as forward; retain logical BSND shapes for host/output.
    if cu_seqlens_q is not None:
        layout = _LAYOUT_TND
    else:
        layout = _detect_layout(q, k, v, None, cu_seqlens_k)[0]

    dout, q, k, v, out = [x.contiguous() if x.stride(-1) != 1 else x for x in (dout, q, k, v, out)]
    softmax_lse = softmax_lse.contiguous()
    _, _, _, softmax_d = flash_attn_npu_3_950.bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        sm_margin,
        layout,
    )
    return softmax_d


@_torch_register_fake_wrapper("flash_attn_npu_3_950_C::_flash_attn_backward")
def _flash_attn_backward_fake(
    dout,
    q,
    k,
    v,
    out,
    softmax_lse,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    dq=None,
    dk=None,
    dv=None,
    softmax_scale=None,
    is_causal=False,
    window_size_left=-1,
    window_size_right=-1,
    softcap=0.0,
    deterministic=False,
    sm_margin=0,
):
    del (
        dout,
        k,
        v,
        out,
        softmax_lse,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        sm_margin,
    )
    if cu_seqlens_q is None:
        batch_size, seqlen_q, num_heads = q.shape[:3]
        return torch.empty(
            (batch_size, num_heads, seqlen_q),
            dtype=torch.float32,
            device=q.device,
        )
    return torch.empty(
        (q.shape[1], q.shape[0]),
        dtype=torch.float32,
        device=q.device,
    )


def _use_mxfp8(quant_mode, q, k, v, scales):
    if quant_mode not in (None, "mxfp8", "mxfp8_512", "mxfp8_paired_q"):
        raise ValueError("quant_mode must be None, 'mxfp8', 'mxfp8_512', or 'mxfp8_paired_q'")
    e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
    grouped = [x is not None and x.dtype in (torch.uint8, e8m0) for x in scales]
    if quant_mode is None and not any(grouped):
        return False
    if not all(grouped) or any(t.dtype != torch.float8_e4m3fn for t in (q, k, v)):
        raise ValueError("MXFP8 requires E4M3FN Q/K/V and three E8M0 (or uint8) group scales")
    return True


def _mx_prepare_scale(t, raw_e8m0):
    if not raw_e8m0:
        t = t.view(torch.uint8)
    # Pair loads require aligned adjacent bytes. clone also realigns an odd offset
    # in an otherwise contiguous slice, for which contiguous() is a no-op.
    if t.ndim < 2:
        raise ValueError("MXFP8 scales must end with a pair of E8M0 values")
    if (
        t.storage_offset() % 2
        or t.stride(-1) != 1
        or t.stride(-2) != 2
        or any(stride % 2 for stride in t.stride()[:-2])
    ):
        t = t.view(torch.uint8).clone(memory_format=torch.contiguous_format)
    return t


def _mx_forward_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qs: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    cu_q: Optional[torch.Tensor],
    lengths: Optional[torch.Tensor],
    table: Optional[torch.Tensor],
    plan: Optional[torch.Tensor],
    scale: float,
    causal: bool,
    left: int,
    right: int,
    softcap: float,
    splits: int,
    return_lse: bool,
    max_q: int,
    cu_k: Optional[torch.Tensor],
    used_q: Optional[torch.Tensor],
    max_k: int,
    outer_512: bool = False,
    paired_q: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if paired_q:
        forward = flash_attn_npu_3_950.mxfp8_fwd_paired_q
    elif outer_512:
        forward = flash_attn_npu_3_950.mxfp8_fwd_512
    else:
        forward = flash_attn_npu_3_950.mxfp8_fwd
    return tuple(
        forward(
            q,
            k,
            v,
            qs,
            ks,
            vs,
            cu_q,
            lengths,
            table,
            plan,
            scale,
            causal,
            left,
            right,
            softcap,
            splits,
            return_lse,
            max_q,
            _LAYOUT_TND if cu_q is not None else _LAYOUT_BSND,
            cu_k,
            used_q,
            max_k,
        )
    )


_mx_forward_op = _torch_custom_op_wrapper(
    "flash_attn_npu_3_950::_mxfp8_forward", mutates_args=(), device_types="npu"
)(_mx_forward_impl)


@_torch_register_fake_wrapper("flash_attn_npu_3_950::_mxfp8_forward")
def _mx_forward_fake(
    q,
    k,
    v,
    qs,
    ks,
    vs,
    cu_q,
    lengths,
    table,
    plan,
    scale,
    causal,
    left,
    right,
    softcap,
    splits,
    return_lse,
    max_q,
    cu_k,
    used_q,
    max_k,
    outer_512=False,
    paired_q=False,
):
    lse_shape = (*q.shape[:-3], q.shape[-2], q.shape[-3]) if return_lse else (0,)
    return q.new_empty(q.shape, dtype=torch.bfloat16), q.new_empty(lse_shape, dtype=torch.float32)


def _mx_metadata_impl(
    batch,
    max_q,
    max_k,
    hq,
    hk,
    d,
    lengths,
    cu_q,
    page_size,
    causal,
    left,
    right,
    has_softcap,
    splits,
    out,
    cu_k,
    used_q,
):
    md = flash_attn_npu_3_950.mxfp8_get_scheduler_metadata(
        batch,
        max_q,
        max_k,
        hq,
        hk,
        d,
        lengths,
        d,
        cu_q,
        page_size,
        None,
        causal,
        left,
        right,
        has_softcap,
        splits,
        out,
        _LAYOUT_TND if cu_q is not None else _LAYOUT_BSND,
        cu_k,
        used_q,
    )
    return md if out is None else None


_mx_metadata_op = _torch_custom_op_wrapper(
    "flash_attn_npu_3_950::_mxfp8_metadata",
    mutates_args=("out",),
    device_types="npu",
    schema="(SymInt batch, SymInt max_q, SymInt max_k, SymInt hq, SymInt hk, SymInt d, "
    "Tensor? lengths, Tensor? cu_q, SymInt? page_size, bool causal, SymInt left, "
    "SymInt right, bool has_softcap, SymInt splits, Tensor(a!)? out, Tensor? cu_k, "
    "Tensor? used_q) -> Tensor?",
)(_mx_metadata_impl)


@_torch_register_fake_wrapper("flash_attn_npu_3_950::_mxfp8_metadata")
def _mx_metadata_fake(
    batch,
    max_q,
    max_k,
    hq,
    hk,
    d,
    lengths,
    cu_q,
    page_size,
    causal,
    left,
    right,
    has_softcap,
    splits,
    out,
    cu_k,
    used_q,
):
    if out is not None:
        return None
    blocks = torch.library.get_ctx().new_dynamic_size()
    anchor = lengths if lengths is not None else cu_k
    return anchor.new_empty((blocks, 32), dtype=torch.uint8)


def _mx_forward(
    q,
    k,
    v,
    scales,
    *,
    lengths,
    cu_q,
    max_q,
    max_k,
    softmax_scale,
    causal,
    window_size,
    softcap,
    num_splits,
    scheduler_metadata,
    return_lse,
    qv,
    attention_chunk,
    pack_gqa,
    sm_margin,
    page_table=None,
    cu_k=None,
    used_q=None,
    outer_512=False,
    paired_q=False,
):
    if qv is not None or attention_chunk or pack_gqa or sm_margin:
        raise ValueError("MXFP8 does not support qv, attention_chunk, pack_gqa or sm_margin")
    if q.ndim != (4 if cu_q is None else 3):
        raise ValueError("MXFP8 expects a BSND query or a TND query with cu_seqlens_q")
    if max_q is None:
        raise ValueError("MXFP8 packed queries require max_seqlen_q")
    if scheduler_metadata is not None and (
        scheduler_metadata.ndim != 2 or scheduler_metadata.size(1) != 32
    ):
        raise ValueError("use get_scheduler_metadata(..., quant_mode='mxfp8') for MXFP8")
    if scheduler_metadata is not None and isinstance(lengths, int):
        lengths = None
    if scheduler_metadata is None and lengths is None and cu_k is None:
        if cu_q is not None or page_table is not None:
            raise ValueError("packed or paged MXFP8 requires cache_seqlens or cu_seqlens_k")
        lengths = k.shape[1]
    if isinstance(lengths, int):
        batch = q.shape[0] if cu_q is None else cu_q.numel() - 1
        lengths = torch.full((batch,), lengths, dtype=torch.int32, device=q.device)
    eager = q.device.type == "npu" and _can_use_eager_forward(
        (q, k, v, *scales, cu_q, lengths, page_table, scheduler_metadata, cu_k, used_q)
    )
    forward = _mx_forward_impl if eager else _mx_forward_op
    raw_e8m0 = eager and _MX_NATIVE_E8M0
    out, lse = forward(
        q,
        k,
        v,
        *(_mx_prepare_scale(scale, raw_e8m0) for scale in scales),
        cu_q,
        lengths,
        _maybe_contiguous(page_table),
        scheduler_metadata,
        q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale,
        causal,
        *window_size,
        softcap,
        num_splits,
        return_lse,
        max_q,
        cu_k,
        used_q,
        max_k,
        outer_512,
        paired_q,
    )
    return (out, lse) if return_lse else out


@_torch_custom_op_wrapper(
    "flash_attn_npu_3_950::_get_scheduler_metadata",
    mutates_args=(),
    device_types="npu",
)
def _get_scheduler_metadata_op(
    batch_size: int,
    max_seqlen_q: int,
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: int,
    cache_seqlens: Optional[torch.Tensor],
    seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    page_size: Optional[int],
    causal: bool,
    has_softcap: bool,
    num_splits: int,
    max_seqlen_k: int,
    window_left: int,
    window_right: int,
    quant_mode: int = 0,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    qkv_dtype: Optional[torch.dtype] = None,
    profile_varlen: bool = False,
) -> torch.Tensor:
    return flash_attn_npu_3_950.get_scheduler_metadata(
        batch_size,
        max_seqlen_q,
        num_heads_q,
        num_heads_kv,
        headdim,
        headdim_v,
        cache_seqlens,
        seqlens_q,
        cu_seqlens_k,
        page_size,
        causal,
        has_softcap,
        num_splits,
        max_seqlen_k,
        window_left,
        window_right,
        quant_mode,
        cu_seqlens_q,
        qkv_dtype,
        profile_varlen,
    )


@_torch_register_fake_wrapper("flash_attn_npu_3_950::_get_scheduler_metadata")
def _get_scheduler_metadata_fake(
    batch_size: int,
    max_seqlen_q: int,
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: int,
    cache_seqlens: Optional[torch.Tensor],
    seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    page_size: Optional[int],
    causal: bool,
    has_softcap: bool,
    num_splits: int,
    max_seqlen_k: int,
    window_left: int,
    window_right: int,
    quant_mode: int = 0,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    qkv_dtype: Optional[torch.dtype] = None,
    profile_varlen: bool = False,
) -> torch.Tensor:
    ctx = torch.library.get_ctx()
    metadata_size = ctx.new_dynamic_size()
    kv_lengths = cache_seqlens if cache_seqlens is not None else cu_seqlens_k
    if kv_lengths is None:
        raise ValueError("cache_seqlens or cu_seqlens_k is required")

    return torch.empty(
        (metadata_size,),
        dtype=torch.uint8,
        device=kv_lengths.device,
    )


# A zero core count marks device-planned SWA. The last field can carry the
# validated KV capacity for a Q1 launch that bypasses the device dispatcher.
_DEVICE_SWA_LAUNCH = (0, -1, 0, 0)


def _mixed_metadata_key(batch, max_q, heads, kv_heads, packed, causal, window, softcap, splits, capacity):
    # A finite left window that spans the cache selects the full attention kernel.
    left, right = window
    if capacity > 0 and left >= capacity - 1:
        left = -1
    return (batch, max_q, heads, kv_heads, packed, causal, left, right, bool(softcap), splits)


def _copy_mixed_tiling_(dst, src, launch):
    if dst._mixed_launch != launch or dst.shape != src.shape:
        raise ValueError("launch parameters changed; prepare new metadata and capture a matching graph")
    if dst.dtype != src.dtype or not dst.is_contiguous() or not src.is_contiguous():
        raise ValueError("mixed KV metadata buffers must have matching shape, dtype and contiguous storage")
    return dst.copy_(src)


def copy_scheduler_metadata_(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Install a prepared Ascend 950 mixed-KV plan in an existing graph's buffer.

    Prepare src for the complete batch of sequence lengths that will be replayed.
    Call on the replay stream after the previous use of dst. If src was prepared
    on another stream, first wait for its preparation to complete. A change of
    kernel, core count, or workspace requires a separately captured graph.
    """
    device_key = getattr(src, "_device_fd_key", None)
    dst_device_key = getattr(dst, "_device_fd_key", None)
    if device_key is not None or dst_device_key is not None:
        if device_key != dst_device_key or src.device != dst.device or src.shape != dst.shape:
            raise ValueError("source and destination must have the same device FlashDecode configuration")
        if src._device_fd_used_q is not None:
            dst._device_fd_used_q.copy_(src._device_fd_used_q)
        return dst.copy_(src)
    key = getattr(src, "_mixed_key", None)
    if key is None or key != getattr(dst, "_mixed_key", None) or src.device != dst.device:
        raise ValueError("source and destination must be mixed KV metadata for the same device and configuration")
    return _copy_mixed_tiling_(dst, src, src._mixed_launch)


def get_scheduler_metadata(
    batch_size,
    max_seqlen_q,
    max_seqlen_k,
    num_heads_q,
    num_heads_kv,
    headdim,
    cache_seqlens: Optional[torch.Tensor] = None,
    qkv_dtype=None,
    headdim_v=None,
    kv_dtype=None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_size: Optional[int] = None,
    max_seqlen_k_new=0,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    attention_chunk=0,
    has_softcap=False,
    num_splits=0,  # Can be tuned for speed
    pack_gqa=None,  # Can be tuned for speed
    sm_margin=0,  # Can be tuned if some SMs are used for communication
    *,
    out=None,
    plan_on_device=False,
    quant_mode=None,
    cu_seqlens_k=None,
    seqused_q=None,
):
    """Precompute scheduler metadata (tiling + kvCum) on Ascend 950.

    All MXFP8 modes, including "mxfp8_paired_q", share the same scheduler metadata.
    The returned uint8 tensor can be cloned, copied, or refreshed on the
    current stream with out=metadata. MXFP8 always plans on the NPU.
    Packed KV with physical padding uses cu_seqlens_k for offsets and
    cache_seqlens for live lengths. seqused_q optionally shortens packed Q.
    A prepared MX plan owns its lengths and split count. Each forward call
    supplies the softmax scale, mask and softcap.

    The base signature matches the upstream flash-attention FA3
    ``get_scheduler_metadata`` and the 910 V3 implementation. The returned NPU
    byte tensor can be passed to ``flash_attn_with_kvcache`` through its
    ``scheduler_metadata`` argument to avoid per-call host tiling and H2D/D2H
    copies.

    For BF16 Q and FP8 KV, pass kv_dtype=torch.float8_e4m3fn. Prepare on
    the capture thread, outside the graph. The mixed plan uses the eager host
    tiler, including automatic FlashDecode and paired prefill. Scale values
    are launch inputs; the presence of softcap affects the plan.

    Set plan_on_device=True for mixed paged FP8 SWA with packed Q, no
    softcap, and num_splits in (0, 1). The AICPU reads both length tensors
    on NPU and the main kernel selects its pipeline from the resulting plan.
    A fixed B1/Q1, 16:1 single-query window can launch the original
    one-core kernel directly. Refresh it with the same planned page capacity.
    Plan and forward must use the same length values. Refresh with out=md
    on the replay stream when lengths change. Prepare outside graph capture.

    For FlashDecode, prepare for the new lengths before replay. Pass out=md
    to update a plan in place on the replay stream. If its kernel, core count
    or workspace requirement changes, this raises before overwriting md:
    prepare a new plan without out and use a matching graph. If you already
    have a plan for the new lengths, copy_scheduler_metadata_(md, plan)
    updates the captured buffer directly on device. A SWA plan may
    reuse live KV lengths while its query task schedule remains valid.
    """
    if getattr(out, "_device_fd_key", None) is not None:
        raise ValueError("refresh device FlashDecode metadata with prepare_fd_metadata")
    if quant_mode not in (None, "mxfp8", "mxfp8_512", "mxfp8_paired_q"):
        raise ValueError("quant_mode must be None, 'mxfp8', 'mxfp8_512', or 'mxfp8_paired_q'")
    if quant_mode is not None:
        if (
            qkv_dtype not in (None, torch.float8_e4m3fn)
            or kv_dtype not in (None, torch.float8_e4m3fn)
            or headdim_v not in (None, headdim)
        ):
            raise ValueError("MXFP8 requires E4M3FN and equal Q/K/V head dimensions")
        if (
            cu_seqlens_k_new is not None
            or max_seqlen_k_new
            or cache_leftpad is not None
            or attention_chunk
            or pack_gqa
            or sm_margin
        ):
            raise ValueError("unsupported MXFP8 scheduler option")
        if cache_seqlens is None and cu_seqlens_k is None:
            raise ValueError("MXFP8 requires cache_seqlens or cu_seqlens_k")
        anchor = cache_seqlens if cache_seqlens is not None else cu_seqlens_k
        prepare = _mx_metadata_op
        if (
            _can_use_eager_forward((cache_seqlens, cu_seqlens_q, out, cu_seqlens_k, seqused_q))
            and anchor.device.type == "npu"
        ):
            prepare = _mx_metadata_impl
        md = prepare(
            batch_size,
            max_seqlen_q,
            max_seqlen_k,
            num_heads_q,
            num_heads_kv,
            headdim,
            cache_seqlens,
            cu_seqlens_q,
            page_size,
            causal,
            *window_size,
            has_softcap,
            num_splits,
            out,
            cu_seqlens_k,
            seqused_q,
        )
        return md if out is None else out
    if cu_seqlens_k is not None or seqused_q is not None:
        raise ValueError("cu_seqlens_k and seqused_q require an MXFP8 quant_mode")
    if qkv_dtype is None:
        qkv_dtype = torch.bfloat16
    cache_seqlens = _maybe_contiguous(cache_seqlens)
    cu_seqlens_q = _maybe_contiguous(cu_seqlens_q)
    if headdim_v is None:
        headdim_v = headdim
    if qkv_dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError("qkv_dtype must be FP16, BF16 or FP8_E4M3FN")
    kv_dtype = qkv_dtype if kv_dtype is None else kv_dtype
    if kv_dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError("kv_dtype must be FP16, BF16 or FP8_E4M3FN")
    if qkv_dtype == torch.float8_e4m3fn:
        quant_mode = 1                     # full FP8 (Q/K/V all fp8)
    elif kv_dtype == torch.float8_e4m3fn:
        if qkv_dtype != torch.bfloat16:
            raise ValueError("mixed BF16/FP8 KV requires a bfloat16 query")
        quant_mode = 2                     # mixed: bf16 Q + fp8 KV
    else:
        quant_mode = 0
    if cu_seqlens_k_new is not None or max_seqlen_k_new:
        raise ValueError("Ascend 950 does not support append-KV (cu_seqlens_k_new)")
    if cache_leftpad is not None:
        raise ValueError("Ascend 950 does not support leftpad_k")
    if attention_chunk != 0:
        raise ValueError("Ascend 950 does not support attention_chunk")
    if pack_gqa is not None and pack_gqa:
        raise ValueError("Ascend 950 does not support pack_gqa")
    if kv_dtype is not None and kv_dtype != qkv_dtype:
        if (qkv_dtype, kv_dtype) != (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError("mixed KV requires BF16 Q and FP8 E4M3 KV")
        if headdim != 192 or headdim_v != 192 or page_size != 128:
            raise ValueError("mixed KV requires Dqk=Dv=192 and page_size=128")
        capacity = (max_seqlen_k + page_size - 1) // page_size * page_size
        key = _mixed_metadata_key(batch_size, max_seqlen_q, num_heads_q, num_heads_kv, cu_seqlens_q is not None,
                                  causal, window_size, has_softcap, num_splits, capacity)
        if out is not None and (out.device != cache_seqlens.device or
                                getattr(out, "_mixed_key", None) != key):
            raise ValueError("out must be mixed KV metadata for the same configuration")
        if plan_on_device:
            plan = flash_attn_npu_3_950.get_scheduler_metadata(
                batch_size, max_seqlen_q, num_heads_q, num_heads_kv, headdim, headdim_v,
                cache_seqlens, None, None, page_size, causal, has_softcap, num_splits, capacity,
                *window_size, quant_mode, cu_seqlens_q, qkv_dtype, device_mixed_swa=True,
            )
            if batch_size == 1 and max_seqlen_q == 1 and num_heads_q == 16 and num_heads_kv == 1:
                launch = (*_DEVICE_SWA_LAUNCH[:3], capacity)
            else:
                launch = _DEVICE_SWA_LAUNCH
        else:
            plan, launch = flash_attn_npu_3_950.prepare_mixed_tiling(
                cache_seqlens, cu_seqlens_q, batch_size, max_seqlen_q, capacity,
                num_heads_q, num_heads_kv, causal, *window_size, has_softcap, num_splits,
            )
        if out is None:
            md = plan if plan_on_device else plan.to(cache_seqlens.device)
            md._mixed_key = key
            md._mixed_launch = tuple(launch)
            md.paired_prefill = None if plan_on_device else bool(launch[2])
            md.flash_decode = launch[1] >= 0
            md.fd_active_cores = launch[0] if md.flash_decode else 0
            md.fd_workspace_bytes = max(launch[1], 0)
            return md
        return _copy_mixed_tiling_(out, plan, tuple(launch))
    if plan_on_device:
        raise ValueError("plan_on_device requires mixed BF16 Q and FP8 KV")
    if out is not None:
        raise ValueError("out is supported for mixed KV metadata only")
    scheduler_metadata = _get_scheduler_metadata_op(
        batch_size,
        max_seqlen_q,
        num_heads_q,
        num_heads_kv,
        headdim,
        headdim_v,
        cache_seqlens,
        None,  # q lengths come from cu_seqlens_q
        None,  # kv lengths come from cache_seqlens
        page_size,
        causal,
        has_softcap,
        num_splits,
        max_seqlen_k,
        window_size[0],
        window_size[1],
        quant_mode,
        cu_seqlens_q,
        qkv_dtype,
    )
    return scheduler_metadata


def flash_attn_with_kvcache_lean(
    q,
    k_cache,
    v_cache,
    cache_seqlens,
    page_table,
    cu_seqlens_q=None,
    max_seqlen_q=None,
    scheduler_metadata=None,
    k_descale=None,
    v_descale=None,
    softmax_scale=None,
    causal=True,
    window_size=(-1, -1),
    softcap=0.0,
    return_softmax_lse=False,
    *,
    q_descale=None,
    quant_mode=None,
):
    """Minimal-overhead inference entry for steady-state paged decoding.

    Same math as :func:`flash_attn_with_kvcache`, but it skips the general
    wrapper's layout probing, argument normalization and eager-dispatch checks,
    and it calls the kernel binding directly. Use it in a hot decode loop where
    the shapes are fixed and the tensors are already contiguous.

    Contract (caller must guarantee):
      * paged KV cache (`page_table` given), all tensors contiguous;
      * ``scheduler_metadata`` produced by :func:`get_scheduler_metadata`
        (and by :func:`prepare_fd_metadata` when FlashDecode should be used);
      * no append-KV, no rotary, no explicit ``num_splits``.

    For MXFP8, pass all three grouped scales and prepared MXFP8 metadata.
    """
    if scheduler_metadata is None:
        raise ValueError("flash_attn_with_kvcache_lean requires scheduler_metadata")
    if page_table is None:
        raise ValueError("flash_attn_with_kvcache_lean requires a paged cache (page_table)")
    scales = (q_descale, k_descale, v_descale)
    if _use_mxfp8(quant_mode, q, k_cache, v_cache, scales):
        return _mx_forward(
            q,
            k_cache,
            v_cache,
            scales,
            lengths=cache_seqlens,
            cu_q=cu_seqlens_q,
            max_q=q.shape[1] if cu_seqlens_q is None else max_seqlen_q,
            max_k=page_table.size(1) * k_cache.size(1),
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            num_splits=0,
            scheduler_metadata=scheduler_metadata,
            return_lse=return_softmax_lse,
            qv=None,
            attention_chunk=0,
            pack_gqa=None,
            sm_margin=0,
            page_table=page_table,
            outer_512=quant_mode == "mxfp8_512",
            paired_q=quant_mode == "mxfp8_paired_q",
        )
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    layout = _LAYOUT_TND if cu_seqlens_q is not None else _LAYOUT_BSND
    device_fd = getattr(scheduler_metadata, "_device_fd_key", None) is not None
    used_q = _device_fd_used_q(
        scheduler_metadata, q, k_cache, v_cache, page_table, layout, max_seqlen_q, causal, window_size, softcap, 0
    ) if device_fd else None
    out, lse, *_ = flash_attn_npu_3_950.fwd(
        q,
        k_cache,
        v_cache,
        None,
        None,
        None,
        None,
        cu_seqlens_q,
        None,
        None,
        used_q,
        cache_seqlens,
        max_seqlen_q,
        None,
        page_table,
        None,
        None,
        None,
        None,
        None,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        causal,
        window_size[0],
        window_size[1],
        0,
        softcap,
        True,
        scheduler_metadata,
        0,
        None,
        0,
        return_softmax_lse,
        layout,
        getattr(scheduler_metadata, "paired_prefill", None),
        getattr(scheduler_metadata, "fd_active_cores", None),
        getattr(scheduler_metadata, "fd_workspace_bytes", None),
        getattr(scheduler_metadata, "_mixed_launch", None),
        profile_kvcache=True,
        device_fd=device_fd,
    )
    if return_softmax_lse:
        return out, lse
    return out


def _fd_device_key(q, k, v, page_table, layout, max_q, causal, window, softcap, splits, used_q):
    return (tuple(q.shape), tuple(k.shape), tuple(v.shape), tuple(page_table.shape),
            q.dtype, k.dtype, v.dtype, layout, max_q, causal, tuple(window), softcap > 0, splits,
            used_q is not None)


def _device_fd_used_q(md, q, k, v, page_table, layout, max_q, causal, window, softcap, splits):
    used_q = md._device_fd_used_q
    if page_table is None or md._device_fd_key != _fd_device_key(
        q, k, v, page_table, layout, max_q if layout == _LAYOUT_TND else q.shape[1],
        causal, window, softcap, splits, used_q,
    ):
        raise ValueError("provide device FlashDecode metadata prepared for this configuration")
    return used_q


def prepare_fd_metadata(
    scheduler_metadata: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache_seqlens: torch.Tensor,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = True,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap: float = 0.0,
    return_softmax_lse: bool = True,
    layout: Optional[int] = None,
    num_splits: int = 0,
    *,
    plan_on_device: bool = False,
):
    """Make a scheduler_metadata usable for FlashDecode shapes inside NPUGraph.

    FlashDecode's launch core count and workspace size follow the per-batch
    sequence lengths, so they cannot be derived by the per-call host launch.
    This runs the regular host tiling **once** (it reads the sequence lengths
    back to the host, hence must stay outside graph capture), uploads that
    tiling into ``scheduler_metadata`` and caches the launch shape on it.

    Call it right after :func:`get_scheduler_metadata`; afterwards
    ``flash_attn_with_kvcache(..., scheduler_metadata=md)`` keeps the
    FlashDecode pipeline inside eager execution and NPUGraph replay. The
    metadata snapshot stays tied to the ``cache_seqlens`` values used here:
    regenerate both when the KV lengths change.

    Set plan_on_device=True for paged full/causal short Q with a declared
    max_seqlen_q in [1, 16]. The AICPU overwrites the supplied NPU byte buffer.
    Use this mode to refresh the same buffer on the replay stream when device
    lengths change. If supplied, seqused_q is copied into a device buffer owned
    by the plan, and forward uses those used lengths.
    """
    if scheduler_metadata is None:
        raise ValueError("prepare_fd_metadata requires scheduler_metadata")
    if layout is None:
        layout = _LAYOUT_TND if cu_seqlens_q is not None else _LAYOUT_BSND
    page_table = _maybe_contiguous(page_table)
    cu_seqlens_q = _maybe_contiguous(cu_seqlens_q)
    seqused_q = _maybe_contiguous(seqused_q)
    cache_seqlens = _maybe_contiguous(cache_seqlens)
    mixed_plan = getattr(scheduler_metadata, "_mixed_key", None)
    launch = getattr(scheduler_metadata, "_mixed_launch", None)
    if launch and launch[0] == 0:
        raise ValueError("prepare_fd_metadata requires a host-planned metadata buffer")
    if max_seqlen_q is None:
        if mixed_plan is not None and layout == _LAYOUT_TND:
            max_seqlen_q = mixed_plan[1]
        else:
            max_seqlen_q = q.shape[2] if layout == _LAYOUT_BNSD else q.shape[1]
    device_key = getattr(scheduler_metadata, "_device_fd_key", None)
    if plan_on_device or device_key is not None:
        if page_table is None or layout != (_LAYOUT_TND if cu_seqlens_q is not None else _LAYOUT_BSND):
            raise ValueError("device FlashDecode requires paged TND or BSND")
        key = _fd_device_key(q, k, v, page_table, layout, max_seqlen_q, causal, window_size,
                             softcap, num_splits, seqused_q)
        if device_key is not None and key != device_key:
            raise ValueError("device FlashDecode refresh requires the same configuration")
        used_q_out = getattr(scheduler_metadata, "_device_fd_used_q", None)
        if seqused_q is not None and used_q_out is None:
            used_q_out = torch.empty_like(seqused_q)
        cores, workspace = flash_attn_npu_3_950.prepare_fd_metadata_on_device(
            scheduler_metadata, q, k, v, page_table, cu_seqlens_q, seqused_q, used_q_out,
            cache_seqlens, max_seqlen_q, causal, *window_size, softcap, num_splits,
        )
        scheduler_metadata._device_fd_key = key
        scheduler_metadata._device_fd_used_q = used_q_out
        scheduler_metadata.fd_active_cores = cores
        scheduler_metadata.fd_workspace_bytes = workspace
        scheduler_metadata.flash_decode = None
        if k.dtype == torch.float8_e4m3fn:
            capacity = page_table.shape[1] * k.shape[1]
            scheduler_metadata._mixed_key = _mixed_metadata_key(
                cache_seqlens.numel(), max_seqlen_q, q.shape[-2], k.shape[2], cu_seqlens_q is not None,
                causal, window_size, softcap > 0, num_splits, capacity,
            )
            scheduler_metadata._mixed_launch = (cores, workspace, 0, 0)
            scheduler_metadata.paired_prefill = False
        return scheduler_metadata
    if mixed_plan is not None:
        if page_table is None or q.dtype != torch.bfloat16 or k.dtype != torch.float8_e4m3fn or v.dtype != k.dtype:
            raise ValueError("mixed KV metadata requires a BF16 query and paged FP8 KV")
        capacity = page_table.shape[1] * k.shape[1]
        key = _mixed_metadata_key(cache_seqlens.numel(), max_seqlen_q, q.shape[-2], k.shape[2],
                                  cu_seqlens_q is not None, causal, window_size, softcap > 0, num_splits, capacity)
        if key != mixed_plan or scheduler_metadata.device != cache_seqlens.device:
            raise ValueError("provide mixed KV scheduler_metadata prepared for this configuration")
        host_plan, launch = flash_attn_npu_3_950.prepare_mixed_tiling(
            cache_seqlens, cu_seqlens_q, cache_seqlens.numel(), max_seqlen_q, capacity, q.shape[-2],
            k.shape[2], causal, *window_size, softcap > 0, num_splits, seqused_q,
        )
        return _copy_mixed_tiling_(scheduler_metadata, host_plan, tuple(launch))
    hints = flash_attn_npu_3_950.flash_attn_prepare_fd_metadata(
        scheduler_metadata,
        q,
        k,
        v,
        page_table,
        cu_seqlens_q,
        seqused_q,
        cache_seqlens,
        int(max_seqlen_q),
        softmax_scale,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        return_softmax_lse,
        layout,
        num_splits,
    )
    scheduler_metadata.fd_active_cores = int(hints[0].item())
    scheduler_metadata.fd_workspace_bytes = int(hints[1].item())
    scheduler_metadata.flash_decode = bool(hints[2].item())
    return scheduler_metadata


def _training_forward(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale,
    softcap,
    causal,
    window_size,
    scheduler_metadata,
    seqused_q=None,
    seqused_k=None,
    layout=_LAYOUT_BSND,
    q_descale=None,
    k_descale=None,
    v_descale=None,
):
    if seqused_k is None and cu_seqlens_q is None:
        kv_seqlen = k.shape[2] if layout == _LAYOUT_BNSD else k.shape[1]
        seqused_k = torch.full(
            (q.shape[0],),
            kv_seqlen,
            dtype=torch.int32,
            device=k.device,
        )

    return _flash_attn_forward(
        q,
        k,
        v,
        None,
        None,
        None,
        None,  # k_new, v_new, qv, out
        cu_seqlens_q,
        cu_seqlens_k,
        None,  # cu_seqlens_k_new
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        None,
        None,
        None,  # page_table, kv_batch_idx, leftpad_k
        None,
        None,
        None,  # rotary
        q_descale,
        k_descale,
        v_descale,  # descales
        softmax_scale,
        causal,
        window_size[0],
        window_size[1],
        0,
        softcap,
        True,
        scheduler_metadata,
        1,
        None,
        0,
        True,  # return_softmax_lse (needed by the backward)
        layout,
    )


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        softmax_scale,
        causal,
        qv,
        q_descale,
        k_descale,
        v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
        return_softmax,
        scheduler_metadata,
    ):
        if qv is not None:
            raise NotImplementedError("Ascend950 v3 training scaffold only supports q/k/v inputs")
        if attention_chunk != 0:
            raise NotImplementedError(
                "Ascend950 v3 training scaffold does not support attention_chunk"
            )
        if num_splits not in (0, 1) or pack_gqa not in (None, False) or sm_margin != 0:
            raise NotImplementedError(
                "Ascend950 v3 training scaffold does not support split/pack/sm tuning"
            )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        quant_mode = 1 if q.dtype == torch.float8_e4m3fn else 0

        # get_scheduler_metadata only takes numbers and reads them as BSND, so the sizes
        # below come from the pre-detection shapes; BNSD only re-views the same storage.
        batch_size, seqlen_q, num_heads_q, headdim = q.shape
        seqlen_k, num_heads_kv = k.shape[1], k.shape[2]
        headdim_v = v.shape[3]

        layout, q, k, v, out_transposed = _detect_layout(q, k, v, None, None)
        if scheduler_metadata is None:
            meta_cache_seqlens = torch.full(
                (batch_size,), seqlen_k, dtype=torch.int32, device=q.device
            )
            scheduler_metadata = get_scheduler_metadata(
                batch_size=batch_size,
                max_seqlen_q=seqlen_q,
                max_seqlen_k=seqlen_k,
                num_heads_q=num_heads_q,
                num_heads_kv=num_heads_kv,
                headdim=headdim,
                headdim_v=headdim_v,
                cache_seqlens=meta_cache_seqlens,
                qkv_dtype=q.dtype,
                causal=causal,
                window_size=window_size,
                has_softcap=softcap > 0.0,
                num_splits=num_splits,
            )

        out, softmax_lse, _, _ = _training_forward(
            q,
            k,
            v,
            None,
            None,
            None,
            None,
            softmax_scale,
            softcap,
            causal,
            window_size,
            scheduler_metadata,
            layout=layout,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        ctx.quant_mode = quant_mode
        ctx.save_for_backward(q, k, v, out, softmax_lse)
        ctx.softmax_scale = softmax_scale
        ctx.softcap = softcap
        ctx.causal = causal
        ctx.window_size = tuple(window_size)
        ctx.deterministic = deterministic
        ctx.sm_margin = sm_margin
        return (out, softmax_lse) if return_softmax else out

    @staticmethod
    def backward(ctx, dout, *unused_grads):
        if ctx.quant_mode == 1:
            raise NotImplementedError("Ascend950 V3 FP8 supports forward only")
        q, k, v, out, softmax_lse = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            None,
            None,
            None,
            None,
            None,
            None,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        return dq, dk, dv, *((None,) * 15)


class FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        qv,
        q_descale,
        k_descale,
        v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
        return_softmax,
        scheduler_metadata,
    ):
        if qv is not None:
            raise NotImplementedError("Ascend950 v3 does not support qv")
        if attention_chunk != 0:
            raise NotImplementedError(
                "Ascend950 v3 training scaffold does not support attention_chunk"
            )
        if num_splits not in (0, 1) or pack_gqa not in (None, False) or sm_margin != 0:
            raise NotImplementedError(
                "Ascend950 v3 training scaffold does not support split/pack/sm tuning"
            )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        quant_mode = 1 if q.dtype == torch.float8_e4m3fn else 0

        seqused_q = _maybe_contiguous(seqused_q)
        seqused_k = _maybe_contiguous(seqused_k)
        cu_seqlens_q = _maybe_contiguous(cu_seqlens_q)
        cu_seqlens_k = _maybe_contiguous(cu_seqlens_k)
        _validate_varlen_query(q, cu_seqlens_q)
        # The packed varlen query (cu_seqlens_q present) is always TND, never BNSD.
        layout = _LAYOUT_TND
        if scheduler_metadata is None:
            scheduler_metadata = _get_scheduler_metadata_op(
                cu_seqlens_q.numel() - 1,
                max_seqlen_q,
                q.shape[1],
                k.shape[1],
                q.shape[2],
                v.shape[2],
                seqused_k,
                seqused_q,
                cu_seqlens_k if seqused_k is None else None,
                None,  # page_size
                causal,
                softcap > 0.0,
                num_splits,
                max_seqlen_k,
                window_size[0],
                window_size[1],
                quant_mode,
                cu_seqlens_q if seqused_q is None else None,
                q.dtype,
                profile_varlen=True,
            )

        out, softmax_lse, _, _ = _training_forward(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            softcap,
            causal,
            window_size,
            scheduler_metadata,
            seqused_q,
            seqused_k,
            layout=layout,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        ctx.quant_mode = quant_mode
        ctx.save_for_backward(
            q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k
        )
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.softcap = softcap
        ctx.causal = causal
        ctx.window_size = tuple(window_size)
        ctx.deterministic = deterministic
        ctx.sm_margin = sm_margin
        return (out, softmax_lse) if return_softmax else out

    @staticmethod
    def backward(ctx, dout, *unused_grads):
        if ctx.quant_mode == 1:
            raise NotImplementedError("Ascend950 V3 FP8 supports forward only")
        q, k, v, out, softmax_lse, cu_q, cu_k, seqused_q, seqused_k = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_q,
            cu_k,
            seqused_q,
            seqused_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        return dq, dk, dv, *((None,) * 21)


def flash_attn_func(
    q,
    k,
    v,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=None,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
    *,
    quant_mode=None,
    scheduler_metadata=None,
):
    scales = (q_descale, k_descale, v_descale)
    if _use_mxfp8(quant_mode, q, k, v, scales):
        return _mx_forward(
            q,
            k,
            v,
            scales,
            lengths=None,
            cu_q=None,
            max_q=q.size(1),
            max_k=k.size(1),
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            num_splits=0 if num_splits is None else num_splits,
            scheduler_metadata=scheduler_metadata,
            return_lse=return_attn_probs,
            qv=qv,
            attention_chunk=attention_chunk,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
            outer_512=quant_mode == "mxfp8_512",
            paired_q=quant_mode == "mxfp8_paired_q",
        )
    if scheduler_metadata is not None:
        raise ValueError("explicit metadata on this entry requires MXFP8")
    if num_splits is None:
        num_splits = 1
    return FlashAttnFunc.apply(
        q,
        k,
        v,
        softmax_scale,
        causal,
        qv,
        q_descale,
        k_descale,
        v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
        return_attn_probs,
        None,
    )


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    seqused_q=None,
    seqused_k=None,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=None,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
    *,
    quant_mode=None,
    scheduler_metadata=None,
):
    scales = (q_descale, k_descale, v_descale)
    if _use_mxfp8(quant_mode, q, k, v, scales):
        return _mx_forward(
            q,
            k,
            v,
            scales,
            lengths=seqused_k,
            cu_q=cu_seqlens_q,
            cu_k=cu_seqlens_k,
            used_q=seqused_q,
            max_q=max_seqlen_q,
            max_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            num_splits=0 if num_splits is None else num_splits,
            scheduler_metadata=scheduler_metadata,
            return_lse=return_attn_probs,
            qv=qv,
            attention_chunk=attention_chunk,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
            outer_512=quant_mode == "mxfp8_512",
            paired_q=quant_mode == "mxfp8_paired_q",
        )
    if scheduler_metadata is not None:
        raise ValueError("explicit metadata on this entry requires MXFP8")
    if num_splits is None:
        num_splits = 1
    return FlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        qv,
        q_descale,
        k_descale,
        v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
        return_attn_probs,
        None,
    )


def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,
    pack_gqa=None,
    sm_margin=0,
    return_softmax_lse=False,
    *,
    quant_mode=None,
):
    """
    On Ascend 950, BF16 Q can attend to a paged E4M3FN cache with Dqk=Dv=192
    and page size 128. Supply separate contiguous FP32 k_descale and v_descale
    tensors on the query device with shape (num_blocks, 128, num_kv_heads).
    Each scale multiplies one physical token and KV head. The kernel rounds
    K and V to BF16 on chip before matrix multiplication. Leave q_descale and
    scheduler_metadata unset so the host can select the tiling.

    If k and v are not None, k_cache and v_cache will be updated *inplace* with the new values from
    k and v. This is useful for incremental decoding: you can pass in the cached keys/values from
    the previous step, and update them with the new keys/values from the current step, and do
    attention with the updated cache, all in 1 kernel.

    If you pass in k / v, you must make sure that the cache is large enough to hold the new values.
    For example, the KV cache could be pre-allocated with the max sequence length, and you can use
    cache_seqlens to keep track of the current sequence lengths of each sequence in the batch.

    Also apply rotary embedding if rotary_cos and rotary_sin are passed in. The key @k will be
    rotated by rotary_cos and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If causal or local (i.e., window_size != (-1, -1)), the query @q will be rotated by rotary_cos
    and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If not causal and not local, the query @q will be rotated by rotary_cos and rotary_sin at
    indices cache_seqlens only (i.e. we consider all tokens in @q to be at position cache_seqlens).

    See tests/test_flash_attn.py::test_flash_attn_kvcache for examples of how to use this function.

    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Note: Does not support backward pass.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no page_table,
            or (num_blocks, page_block_size, nheads_k, headdim) if there's a page_table (i.e. paged KV cache)
            When cu_seqlens_q is provided (TND), non-paged cache must be 3D:
            (total_tokens, nheads_k, headdim).
            page_block_size can be arbitrary (e.g, 1, 2, 3, 64, etc.).
        v_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim_v) if there's no page_table,
            or (num_blocks, page_block_size, nheads_k, headdim_v) if there's a page_table (i.e. paged KV cache)
            When cu_seqlens_q is provided (TND), non-paged cache must be 3D:
            (total_tokens, nheads_k, headdim_v).
        Paged K/V may have different non-overlapping page strides. Physical BNBD
        storage (pages, heads, page_size, dim) is accepted through transpose(1, 2).
        Other read-only views are materialized as contiguous BBND caches.
        k [optional]: (batch_size, seqlen_new, nheads_k, headdim). If not None, we concatenate
            k with k_cache, starting at the indices specified by cache_seqlens.
        v [optional]: (batch_size, seqlen_new, nheads_k, headdim_v). Similar to k.
        qv [optional]: (batch_size, seqlen, nheads, headdim_v)
        rotary_cos [optional]: (seqlen_ro, rotary_dim / 2). If not None, we apply rotary embedding
            to k and q. Only applicable if k and v are passed in. rotary_dim must be divisible by 16.
        rotary_sin [optional]: (seqlen_ro, rotary_dim / 2). Similar to rotary_cos.
        cache_seqlens: int, or (batch_size,), dtype torch.int32. The sequence lengths of the
            KV cache.
        cache_batch_idx: (batch_size,), dtype torch.int32. The indices used to index into the KV cache.
            If None, we assume that the batch indices are [0, 1, 2, ..., batch_size - 1].
            If the indices are not distinct, and k and v are provided, the values updated in the cache
                 might come from any of the duplicate indices.
        cache_leftpad: (batch_size,), dtype torch.int32. The index that the KV cache starts. If None, assume 0.
        page_table [optional]: (batch_size, max_num_blocks_per_seq), dtype torch.int32.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Anything > 0 activates softcapping attention.
        rotary_interleaved: bool. Only applicable if rotary_cos and rotary_sin are passed in.
            If True, rotary embedding will combine dimensions 0 & 1, 2 & 3, etc. If False,
            rotary embedding will combine dimensions 0 & rotary_dim / 2, 1 & rotary_dim / 2 + 1
            (i.e. GPT-NeoX style).
        num_splits: int. If > 1, split the key/value into this many chunks along the sequence.
           If num_splits == 1, we don't split the key/value. If num_splits == 0, we use a heuristic
           to automatically determine the number of splits.
           Don't change this unless you know what you are doing.
        return_softmax_lse: bool. Whether to return the logsumexp of the attention scores.

    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_softmax_lse=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
    """
    scales = (q_descale, k_descale, v_descale)
    if _use_mxfp8(quant_mode, q, k_cache, v_cache, scales):
        if any(
            x is not None
            for x in (
                k,
                v,
                rotary_cos,
                rotary_sin,
                rotary_seqlens,
                cache_batch_idx,
                cache_leftpad,
                cu_seqlens_k_new,
            )
        ):
            raise ValueError(
                "MXFP8 cache attention supports read-only KV without rotary or remapping"
            )
        max_k = (
            page_table.size(1) * k_cache.size(1)
            if page_table is not None
            else k_cache.size(0)
            if cu_seqlens_q is not None
            else k_cache.size(1)
        )
        return _mx_forward(
            q,
            k_cache,
            v_cache,
            scales,
            lengths=cache_seqlens,
            cu_q=cu_seqlens_q,
            max_q=max_seqlen_q if cu_seqlens_q is not None else q.size(1),
            max_k=max_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            num_splits=num_splits,
            scheduler_metadata=scheduler_metadata,
            return_lse=return_softmax_lse,
            qv=qv,
            attention_chunk=attention_chunk,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
            page_table=page_table,
            outer_512=quant_mode == "mxfp8_512",
            paired_q=quant_mode == "mxfp8_paired_q",
        )
    if (
        scheduler_metadata is not None
        and scheduler_metadata.ndim == 2
        and scheduler_metadata.size(1) == 32
    ):
        raise ValueError("MXFP8 metadata requires MXFP8 Q/K/V and group scales")
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"

    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)

    if cache_seqlens is not None and isinstance(cache_seqlens, int):
        num_batch = cu_seqlens_q.numel() - 1 if cu_seqlens_q is not None else q.shape[0]
        cache_seqlens = torch.full(
            (num_batch,), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
        cache_seqlens = _maybe_contiguous(cache_seqlens)

    # cu_seqlens_q pins the layout to TND; otherwise _detect_layout picks BSND or BNSD.
    if cu_seqlens_q is not None:
        layout, out_transposed = _LAYOUT_TND, False
    else:
        # get_scheduler_metadata only takes numbers and reads them as BSND, so the sizes
        # below come from the pre-detection shapes; BNSD only re-views the same storage.
        bsnd_batch, bsnd_seqlen_q, bsnd_heads_q, bsnd_headdim = q.shape
        bsnd_seqlen_k, bsnd_heads_kv = k_cache.shape[1], k_cache.shape[2]
        bsnd_headdim_v = v_cache.shape[-1]
        layout, q, k_cache, v_cache, out_transposed = _detect_layout(
            q, k_cache, v_cache, page_table, None
        )

    # FlashDecode schedules depend on the runtime KV lengths and are produced
    # by the host tiler.  Keep the upstream metadata path for normal FA, but
    # do not pre-build metadata for explicit FD or for the narrow auto-FD
    # candidate shape.
    auto_fd_candidate = (
        num_splits == 0
        and page_table is not None
        and cu_seqlens_q is not None
        and max_seqlen_q is not None
        and max_seqlen_q <= 16
    )
    empty_query = cu_seqlens_q is not None and q.shape[0] == 0 and max_seqlen_q == 0
    mixed_kv = q.dtype == torch.bfloat16 and k_cache.dtype == torch.float8_e4m3fn
    use_host_tiling = num_splits > 1 or auto_fd_candidate or empty_query or (
        mixed_kv and scheduler_metadata is None)
    if scheduler_metadata is None and not use_host_tiling:
        if cu_seqlens_q is not None:
            if max_seqlen_q is None:
                raise ValueError("max_seqlen_q must be provided when cu_seqlens_q is provided")
            batch_size = cu_seqlens_q.numel() - 1
            num_heads_q = q.shape[1]
            headdim = q.shape[2]
            headdim_v = v_cache.shape[-1]
            kv_heads = k_cache.shape[1] if k_cache.dim() == 3 else k_cache.shape[2]
            max_q = max_seqlen_q
        else:
            batch_size = bsnd_batch
            num_heads_q = bsnd_heads_q
            headdim = bsnd_headdim
            headdim_v = bsnd_headdim_v
            kv_heads = bsnd_heads_kv
            max_q = bsnd_seqlen_q
        if page_table is not None:
            page_size = k_cache.shape[1]
            max_blocks = page_table.shape[1]
        else:
            page_size = None
            max_blocks = None
        if (
            cu_seqlens_q is not None and page_table is None and k_cache.dim() == 3
            and q.dtype == torch.bfloat16 and k_cache.dtype == torch.bfloat16
            and window_size[0] == 511 and window_size[1] == 0
        ):
            # TND forward normalizes this window with the packed K extent.
            # The AICPU still reads each sequence's actual KV length.
            max_seqlen_k_bound = k_cache.shape[0]
        elif cache_seqlens is not None:
            max_seqlen_k_bound = int(cache_seqlens.max().item())
            # BNSD gives every head a max_q_seqlen-wide KV plane, so the per-batch KV
            # lengths must fit the allocated sequence dim. The host tiler enforces the
            # same invariant on the non-metadata path.
            if out_transposed and max_seqlen_k_bound > bsnd_seqlen_k:
                raise ValueError(
                    "flash_attn_npu_3_950: BNSD KV sequence dimension "
                    f"({bsnd_seqlen_k}) is too small to cover the actual KV length "
                    f"({max_seqlen_k_bound})"
                )
        elif page_table is not None:
            max_seqlen_k_bound = max_blocks * page_size
        elif cu_seqlens_q is not None:
            max_seqlen_k_bound = k_cache.shape[0]  # TND 3D non-paged fallback
        else:
            max_seqlen_k_bound = bsnd_seqlen_k
        scheduler_metadata = get_scheduler_metadata(
            batch_size=batch_size,
            max_seqlen_q=max_q,
            max_seqlen_k=max_seqlen_k_bound,
            num_heads_q=num_heads_q,
            num_heads_kv=kv_heads,
            headdim=headdim,
            headdim_v=headdim_v,
            cache_seqlens=cache_seqlens,
            qkv_dtype=q.dtype,
            cu_seqlens_q=cu_seqlens_q,
            page_size=page_size,
            causal=causal,
            window_size=window_size,
            has_softcap=softcap > 0.0,
            num_splits=num_splits,
        )
    used_q = None
    if getattr(scheduler_metadata, "_device_fd_key", None) is not None:
        used_q = _device_fd_used_q(scheduler_metadata, q, k_cache, v_cache, page_table, layout, max_seqlen_q,
                                   causal, window_size, softcap, num_splits)
    mixed_launch = None
    if scheduler_metadata is not None and (mixed_kv or hasattr(scheduler_metadata, "_mixed_key")):
        if not mixed_kv or page_table is None:
            raise ValueError("mixed KV metadata requires a BF16 query and paged FP8 KV")
        packed = cu_seqlens_q is not None
        batch_size = cu_seqlens_q.numel() - 1 if packed else q.shape[0]
        key = _mixed_metadata_key(batch_size, max_seqlen_q if packed else q.shape[1], q.shape[-2],
                                  k_cache.shape[2], packed, causal, window_size, softcap > 0, num_splits,
                                  page_table.shape[1] * k_cache.shape[1])
        if getattr(scheduler_metadata, "_mixed_key", None) != key:
            raise ValueError("provide mixed KV scheduler_metadata prepared for this configuration")
        mixed_launch = list(scheduler_metadata._mixed_launch)
    forward = _flash_attn_forward
    if (
        (scheduler_metadata is not None or mixed_kv)
        and q.dtype in (torch.float16, torch.bfloat16)
        and _can_use_eager_forward(
            (
                q,
                k_cache,
                v_cache,
                k,
                v,
                qv,
                cu_seqlens_q,
                cu_seqlens_k_new,
                cache_seqlens,
                page_table,
                cache_batch_idx,
                cache_leftpad,
                rotary_cos,
                rotary_sin,
                rotary_seqlens,
                q_descale,
                k_descale,
                v_descale,
                scheduler_metadata,
            )
        )
    ):
        forward = _flash_attn_forward_impl
    out, softmax_lse, *rest = forward(
        q,
        k_cache,
        v_cache,
        k,
        v,
        qv,
        None,  # out (let the kernel allocate)
        cu_seqlens_q,
        None,  # cu_seqlens_k
        cu_seqlens_k_new,
        used_q,
        cache_seqlens,  # seqused_k — required by the 950 wrapper
        max_seqlen_q,
        None,  # max_seqlen_k
        page_table,
        cache_batch_idx,
        cache_leftpad,
        rotary_cos,
        rotary_sin,
        rotary_seqlens,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        causal=causal,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        attention_chunk=attention_chunk,
        softcap=softcap,
        rotary_interleaved=rotary_interleaved,
        scheduler_metadata=scheduler_metadata,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=sm_margin,
        return_softmax_lse=return_softmax_lse,
        layout=layout,
        mixed_launch=mixed_launch,
        profile_kvcache=True,
    )
    return (out, softmax_lse, *rest) if return_softmax_lse else out


@_torch_custom_op_wrapper(
    "flash_attn_npu_3_950_C::_flash_attn_combine",
    mutates_args=("out",),
    device_types="npu",
)
def _flash_attn_combine_op(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: torch.Tensor,
    out_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    return flash_attn_npu_3_950.fwd_combine(out_partial, lse_partial, out, out_dtype)[1]


@_torch_register_fake_wrapper("flash_attn_npu_3_950_C::_flash_attn_combine")
def _flash_attn_combine_fake(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: torch.Tensor,
    out_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    is_dense = out_partial.dim() == 5
    lse_shape = (
        (out_partial.shape[1], out_partial.shape[2], out_partial.shape[3])
        if is_dense
        else (out_partial.shape[1], out_partial.shape[2])
    )
    return torch.empty(lse_shape, dtype=torch.float32, device=out.device)


def flash_attn_combine(out_partial, lse_partial, out=None, out_dtype=None):
    """Merge split-KV partial attention outputs (Ascend 950 backend).

    See ``flash_attn_npu_3.flash_attn_combine`` for the full contract; this
    backend shares the same NV-aligned signature.
    """
    if out is None:
        output_dtype = out_dtype or out_partial.dtype
        out_shape = (
            out_partial.shape[1:4] + (out_partial.shape[4],)
            if out_partial.dim() == 5
            else out_partial.shape[1:2] + out_partial.shape[2:4]
        )
        out = torch.empty(out_shape, dtype=output_dtype, device=out_partial.device)
    lse = _flash_attn_combine_op(out_partial, lse_partial, out, out_dtype)
    return out, lse
