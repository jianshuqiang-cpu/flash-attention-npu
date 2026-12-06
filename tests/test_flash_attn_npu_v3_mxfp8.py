# Copyright (c) 2026, Minghua Shen.
"""Native FA3 MXFP8 numerical, layout and scheduler regressions on Ascend 950."""

import math

import torch
import pytest
import torch_npu
from torch.utils._python_dispatch import TorchDispatchMode

if not torch_npu.npu.is_available() or "Ascend950" not in torch_npu.npu.get_device_name():
    pytest.skip("MXFP8 attention requires Ascend 950", allow_module_level=True)

from flash_attn_npu_3 import (
    flash_attn_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    flash_attn_with_kvcache_lean,
    get_scheduler_metadata,
    quantize_mxfp8,
)


def quant(shape, operand, seed):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).bfloat16()
    # Give different 32-element groups observably different exponents.
    x *= torch.linspace(0.125, 2.5, shape[-1])
    return quantize_mxfp8(x.npu(), operand=operand)


def decode(data, scales, operand):
    x = data.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float()
    exponent = scales.view(torch.uint8).cpu().int() - 127
    factor = torch.ldexp(torch.ones_like(exponent, dtype=torch.float), exponent)
    if operand == "v":  # one logical sequence: [S/64, Hkv, D, 2]
        factor = factor.movedim(-1, 1).flatten(0, 1).repeat_interleave(32, 0)[: x.size(0)]
    else:
        factor = factor.flatten(-2).repeat_interleave(32, -1)
    return x * factor


def probability_output(scores, v, lse, causal, left, splits):
    """CPU oracle for FIA P with quant_scale_p=1 on each independently scheduled KV split."""
    nh, nq, nk = scores.shape
    out = torch.zeros(nh, nq, v.size(-1))
    tiles = (nk + 127) // 128
    for qlo in range(0, nq, 128):
        qhi = min(qlo + 128, nq)
        lo = max(0, qlo + nk - nq - left) if left >= 0 else 0
        hi = min(nk, qhi + nk - nq) if causal else nk
        if hi <= lo:
            continue
        row_lse = lse[:, qlo:qhi]
        for split in range(splits):
            first_tile = max(lo // 128, split * tiles // splits)
            end_tile = min((hi + 127) // 128, (split + 1) * tiles // splits)
            basis = torch.full_like(row_lse, -torch.inf)
            for tile in range(first_tile, end_tile, 4):
                halves = []
                for begin in range(tile, min(tile + 4, end_tile), 2):
                    start = begin * 128
                    end = min(nk, min(begin + 2, end_tile) * 128)
                    logits = scores[:, qlo:qhi, start:end]
                    local_basis = torch.ceil(logits.amax(-1) * math.log2(math.e)) * math.log(2)
                    basis = torch.maximum(basis, local_basis)
                    p = torch.exp(logits - basis.unsqueeze(-1)).nan_to_num(0)
                    pq = p.to(torch.float8_e4m3fn).float()
                    halves.append((basis, torch.einsum("hqk,khd->hqd", pq, v[start:end])))
                numerator = halves[-1][1]
                if len(halves) == 2:
                    adjust = torch.exp(halves[0][0] - basis).nan_to_num(0).bfloat16().float()
                    numerator = halves[0][1] * adjust.unsqueeze(-1) + numerator
                # The unquantized denominator includes all keys, across blocks and splits.
                out[:, qlo:qhi] += numerator * torch.exp(basis - row_lse).nan_to_num(0).unsqueeze(-1)
    return out.transpose(0, 1)


def reference(q, k, v, *, causal=True, left=-1, softcap=0.0, splits=1):
    """Independent CPU attention over decoded operands. Only P used by PV is rounded."""
    nq, nh, d = q.shape
    nk = len(k)
    k = k.repeat_interleave(nh // k.size(1), dim=1)
    v = v.repeat_interleave(nh // v.size(1), dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * d**-0.5
    if softcap:
        scores = softcap * torch.tanh(scores / softcap)
    offset = torch.arange(nk) - (torch.arange(nq)[:, None] + nk - nq)
    visible = ((offset <= 0) | (not causal)) & ((offset >= -left) | (left < 0))
    scores = scores.masked_fill(~visible, -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    output_lse = torch.where(lse.isneginf(), torch.inf, lse)
    return probability_output(scores, v, lse, causal, left, splits), output_lse


def check(got, lse, expected):
    assert got.dtype == torch.bfloat16 and lse.dtype == torch.float32
    torch.testing.assert_close(got.cpu().float(), expected[0], atol=0.008, rtol=0.009)
    torch.testing.assert_close(lse.cpu(), expected[1], atol=0.001, rtol=0.0001)


def lengths(x):
    return torch.tensor(x, dtype=torch.int32, device="npu")


@pytest.mark.parametrize("dim", [128, 192])
def test_dense(dim):
    q, qs = quant((2, 5, 4, dim), "q", 9)
    k, ks = quant((2, 71, 2, dim), "k", 41)
    v, vs = quant(k.shape, "v", 11)
    lens = lengths([71, 71])
    md = get_scheduler_metadata(2, 5, 71, 4, 2, dim, lens, quant_mode="mxfp8")
    options = dict(
        q_descale=qs,
        k_descale=ks,
        v_descale=vs,
        causal=True,
        window_size=(45, 0),
        softcap=2.0,
        return_attn_probs=True,
    )
    out, lse = flash_attn_func(q, k, v, scheduler_metadata=md.clone(), **options)
    auto, auto_lse = flash_attn_func(q, k, v, quant_mode="mxfp8", **options)
    assert torch.equal(out, auto) and torch.equal(lse, auto_lse)
    for b in range(2):
        check(
            out[b],
            lse[b],
            reference(
                decode(q[b], qs[b], "q"),
                decode(k[b], ks[b], "k"),
                decode(v[b], vs[b], "v"),
                left=45,
                softcap=2.0,
            ),
        )


@pytest.mark.parametrize("use_padding", [False, True])
def test_packed_physical_offsets(use_padding):
    d = 192
    q, qs = quant((7, 4, d), "q", 8)
    k, ks = quant((132, 2, d), "k", 9)
    v0, vs0 = quant((67, 2, d), "v", 5)
    v1, vs1 = quant((65, 2, d), "v", 6)
    v = torch.cat([x.view(torch.uint8) for x in (v0, v1)]).view(v0.dtype)
    vs = torch.cat([x.view(torch.uint8) for x in (vs0, vs1)])
    cuq, cuk = lengths([0, 4, 7]), lengths([0, 67, 132])
    usedq, usedk = (lengths([2, 3]), lengths([3, 61])) if use_padding else (None, None)
    opts = dict(
        seqused_q=usedq,
        seqused_k=usedk,
        q_descale=qs,
        k_descale=ks,
        v_descale=vs,
        num_splits=3,
        causal=True,
        return_attn_probs=True,
    )
    md = get_scheduler_metadata(
        2,
        4,
        67,
        4,
        2,
        d,
        usedk,
        cu_seqlens_q=cuq,
        cu_seqlens_k=cuk,
        seqused_q=usedq,
        num_splits=3,
        quant_mode="mxfp8",
    )
    out, lse = flash_attn_varlen_func(q, k, v, cuq, cuk, 4, 67, scheduler_metadata=md, **opts)
    copied, copied_lse = flash_attn_varlen_func(
        q,
        k,
        v,
        cuq,
        cuk,
        4,
        67,
        scheduler_metadata=md.clone(),
        **{**opts, "seqused_q": None, "seqused_k": None},
    )
    assert torch.equal(copied, out) and torch.equal(copied_lse, lse)
    auto, auto_lse = flash_attn_varlen_func(q, k, v, cuq, cuk, 4, 67, **opts)
    assert torch.equal(out, auto) and torch.equal(lse, auto_lse)
    dq, dk = decode(q, qs, "q"), decode(k, ks, "k")
    for a, b, numq, numk, vd in (
        (0, 0, 2 if use_padding else 4, 3 if use_padding else 67, decode(v0, vs0, "v")),
        (4, 67, 3, 61 if use_padding else 65, decode(v1, vs1, "v")),
    ):
        check(
            out[a : a + numq],
            lse[:, a : a + numq],
            reference(dq[a : a + numq], dk[b : b + numk], vd[:numk], splits=3),
        )
    if use_padding:
        assert not out[2:4].count_nonzero().item()
        assert lse[:, 2:4].isposinf().all().item()


@pytest.mark.parametrize("capture", [False, True])
def test_paged_metadata_refresh(capture):
    d = 128
    q, qs = quant((1, 4, 4, d), "q", 11)
    k, ks = quant((3, 128, 2, d), "k", 12)
    v, vs = quant(k.shape, "v", 13)
    table = lengths([[2, 0]])
    lens = lengths([161])
    plan_kwargs = dict(page_size=128, num_splits=3, causal=True, quant_mode="mxfp8")
    md = get_scheduler_metadata(1, 4, 256, 4, 2, d, lens, **plan_kwargs)
    dst = torch.empty_like(md).copy_(md)
    kwargs = dict(
        page_table=table,
        cache_seqlens=lens,
        num_splits=3,
        causal=True,
        q_descale=qs,
        k_descale=ks,
        v_descale=vs,
        return_softmax_lse=True,
    )

    def run():
        # All live lengths come from the explicit plan.
        return flash_attn_with_kvcache(
            q, k, v, scheduler_metadata=dst, **{**kwargs, "cache_seqlens": None}
        )

    out, lse = run()
    if capture:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out, lse = run()
        graph.replay()
    dq = decode(q[0], qs[0], "q")
    dk = torch.cat([decode(k[i], ks[i], "k") for i in (2, 0)])
    dv = torch.cat([decode(v[i], vs[i], "v") for i in (2, 0)])
    check(out[0], lse[0], reference(dq, dk[:161], dv[:161], splits=3))
    lens.fill_(33)
    # The prepared schedule owns the snapshotted lengths until explicitly refreshed.
    stale, _ = run()
    assert torch.equal(stale, out)
    ptr = dst.data_ptr()
    assert (
        get_scheduler_metadata(1, 4, 256, 4, 2, d, lens, out=dst, **plan_kwargs).data_ptr() == ptr
    )
    if capture:
        graph.replay()
    else:
        out, lse = run()
    check(out[0], lse[0], reference(dq, dk[:33], dv[:33], splits=3))
    auto, auto_lse = flash_attn_with_kvcache(q, k, v, **kwargs)
    assert torch.equal(out, auto) and torch.equal(lse, auto_lse)


@pytest.mark.parametrize("dim,batch,heads,kv_heads", [(128, 3, 6, 2), (192, 2, 10, 2)])
def test_short_window_auto_plan_and_lean(dim, batch, heads, kv_heads):
    nq, nk, page = 3, 2051, 128
    pages = (nk + page - 1) // page
    q, qs = quant((batch, nq, heads, dim), "q", 91)
    k, ks = quant((pages, page, kv_heads, dim), "k", 92)
    v, vs = quant(k.shape, "v", 93)
    table = lengths([list(range(pages)) for _ in range(batch)])
    lens = lengths([nk - i * 31 for i in range(batch)])
    flags = dict(causal=True, quant_mode="mxfp8")
    window = (191, 0)
    shape = (batch, nq, pages * page, heads, kv_heads, dim, lens)
    fresh = get_scheduler_metadata(*shape, page_size=page, window_size=window, **flags)
    forced = get_scheduler_metadata(*shape, page_size=page, window_size=window, num_splits=1, **flags)
    legacy = get_scheduler_metadata(*shape, page_size=page, **flags)
    assert fresh.shape == forced.shape and fresh.numel() < legacy.numel()
    ptr = legacy.data_ptr()
    updated = get_scheduler_metadata(*shape, page_size=page, window_size=window, out=legacy, **flags)
    assert updated.data_ptr() == ptr
    options = dict(**flags, window_size=window, page_table=table, cache_seqlens=lens,
                   q_descale=qs, k_descale=ks, v_descale=vs, return_softmax_lse=True)
    expected = flash_attn_with_kvcache(q, k, v, scheduler_metadata=forced, num_splits=1, **options)
    for md in (fresh, legacy):
        actual = flash_attn_with_kvcache_lean(q, k, v, scheduler_metadata=md, **options)
        assert all(torch.equal(x, y) for x, y in zip(actual, expected, strict=True))
    direct = flash_attn_with_kvcache(q, k, v, **options)
    assert all(torch.equal(x, y) for x, y in zip(direct, expected, strict=True))


@pytest.mark.parametrize(
    "q_lens, kv_lens, heads, kv_heads, splits",
    [
        ((1, 1), (515, 900), 16, 1, 1),
        ((3, 2), (515, 900), 32, 2, 1),
        ((0, 1, 3, 6, 9, 16), (98, 0, 257, 3, 1107, 913), 38, 2, 3),
    ],
)
def test_d192_grouped_decode_matches_per_head(q_lens, kv_lens, heads, kv_heads, splits):
    dim, page = 192, 128
    pages = 9
    batch = len(q_lens)
    q, qs = quant((sum(q_lens), heads, dim), "q", 94)
    k, ks = quant((pages, page, kv_heads, dim), "k", 95)
    v, vs = quant(k.shape, "v", 96)
    cu_q = lengths([0, *torch.tensor(q_lens).cumsum(0).tolist()])
    kv_lengths = lengths(kv_lens)
    table = lengths([[(seq + i) % pages for i in range(pages)] for seq in range(batch)])
    flags = dict(quant_mode="mxfp8", causal=True, window_size=(511, 0), num_splits=splits)

    def call(q_capacity):
        metadata = get_scheduler_metadata(
            batch, q_capacity, pages * page, heads, kv_heads, dim, kv_lengths,
            cu_seqlens_q=cu_q, page_size=page, **flags,
        )
        return flash_attn_with_kvcache(
            q, k, v, cu_seqlens_q=cu_q, max_seqlen_q=q_capacity, page_table=table,
            scheduler_metadata=metadata.clone(), q_descale=qs, k_descale=ks, v_descale=vs,
            softcap=2.0, return_softmax_lse=True, **flags,
        )

    out, lse = call(max(q_lens))
    # A larger capacity selects the per-head kernel with the same live input.
    per_head, per_head_lse = call(17)
    assert torch.equal(out, per_head)
    assert torch.equal(lse, per_head_lse)


def test_eager_and_dispatched_mxfp8_metadata_forward(monkeypatch):
    from flash_attn_npu_3 import flash_attn_npu_interface_950 as interface

    q, qs = quant((1, 1, 4, 192), "q", 97)
    k, ks = quant((2, 128, 2, 192), "k", 98)
    v, vs = quant(k.shape, "v", 99)
    table = lengths([[1, 0]])
    lens = lengths([133])
    plan_args = (1, 1, 256, 4, 2, 192, lens)
    options = dict(quant_mode="mxfp8", causal=True, window_size=(511, 0))

    def forward(md, q_scale):
        return flash_attn_with_kvcache(
            q, k, v, cache_seqlens=lens, page_table=table, scheduler_metadata=md,
            q_descale=q_scale, k_descale=ks, v_descale=vs, return_softmax_lse=True, **options,
        )

    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("ordinary eager tensors should call the MXFP8 implementation directly")

    with monkeypatch.context() as patch:
        patch.setattr(interface, "_mx_metadata_op", unexpected_dispatch)
        patch.setattr(interface, "_mx_forward_op", unexpected_dispatch)
        md = get_scheduler_metadata(*plan_args, page_size=128, **options)
        eager = forward(md, qs)

    byte_scale = qs.view(torch.uint8)
    padded = byte_scale.new_empty(byte_scale.numel() + 1)
    odd_scale = padded[1:].view(byte_scale.shape)
    odd_scale.copy_(byte_scale)
    assert odd_scale.storage_offset() == 1
    for q_scale in (byte_scale, odd_scale.view(qs.dtype)):
        assert all(torch.equal(a, b) for a, b in zip(forward(md, q_scale), eager, strict=True))

    class RecordDispatch(TorchDispatchMode):
        def __init__(self):
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(func)
            return func(*args, **(kwargs or {}))

    lens.fill_(190)
    refreshed = forward(get_scheduler_metadata(*plan_args, page_size=128, **options), qs)
    with RecordDispatch() as dispatch:
        assert get_scheduler_metadata(*plan_args, page_size=128, out=md, **options) is md
        dispatched = forward(md, qs)

    assert torch.ops.flash_attn_npu_3_950._mxfp8_metadata.default in dispatch.ops
    assert torch.ops.flash_attn_npu_3_950._mxfp8_forward.default in dispatch.ops
    assert all(torch.equal(a, b) for a, b in zip(dispatched, refreshed, strict=True))


def test_mode_checks_and_empty_rows():
    q, qs = quant((1, 9, 2, 128), "q", 1)
    k, ks = quant((1, 33, 1, 128), "k", 2)
    v, vs = quant(k.shape, "v", 3)
    kwargs = dict(q_descale=qs, k_descale=ks, v_descale=vs)
    with pytest.raises(ValueError, match="three E8M0"):
        flash_attn_func(q, k, v, q_descale=qs, k_descale=ks, quant_mode="mxfp8")
    with pytest.raises(ValueError, match="metadata"):
        flash_attn_func(q, k, v, scheduler_metadata=lengths([0]), **kwargs)
    with pytest.raises(RuntimeError, match="v_descale"):
        flash_attn_func(q, k, v, q_descale=qs, k_descale=ks, v_descale=ks)
    for length in (0, 34):  # empty cache, or a rejected freshly created plan
        out, lse = flash_attn_with_kvcache(
            q, k, v, cache_seqlens=length, return_softmax_lse=True, **kwargs
        )
        assert not out.cpu().count_nonzero().item()
        assert lse.cpu().isposinf().all().item()


@pytest.mark.parametrize("outer_512", [False, True])
@pytest.mark.parametrize("nq,nk,heads,split_count", [(131, 385, 2, 1), (4, 2049, 4, 8)])
def test_prefill_and_auto_decode(nq, nk, heads, split_count, outer_512):
    q, qs = quant((1, nq, heads, 128), "q", 51)
    k, ks = quant((1, nk, 2, 128), "k", 53)
    v, vs = quant(k.shape, "v", 55)
    md = get_scheduler_metadata(1, nq, nk, heads, 2, 128, lengths([nk]), quant_mode="mxfp8")
    opts = dict(
        q_descale=qs,
        k_descale=ks,
        v_descale=vs,
        quant_mode="mxfp8_512" if outer_512 else "mxfp8",
    )
    out, lse = flash_attn_func(q, k, v, return_attn_probs=True, scheduler_metadata=md, **opts)
    forced = flash_attn_func(q, k, v, num_splits=split_count, **opts)
    assert torch.equal(out, forced)
    if outer_512:
        default = flash_attn_func(q, k, v, scheduler_metadata=md, **{**opts, "quant_mode": "mxfp8"})
        assert torch.equal(out, default)
    check(
        out[0],
        lse[0],
        reference(
            decode(q[0], qs[0], "q"),
            decode(k[0], ks[0], "k"),
            decode(v[0], vs[0], "v"),
            causal=False,
            splits=split_count,
        ),
    )


def test_empty_query_and_empty_kv():
    q, qs = quant((2, 5, 2, 128), "q", 7)
    k, ks = quant((2, 0, 1, 128), "k", 8)
    v, vs = quant(k.shape, "v", 9)
    opts = dict(q_descale=qs, k_descale=ks, v_descale=vs, return_attn_probs=True)
    out, lse = flash_attn_func(q, k, v, **opts)
    assert not out.cpu().count_nonzero().item() and lse.cpu().isposinf().all().item()
    q, qs = quant((2, 0, 2, 128), "q", 10)
    md = get_scheduler_metadata(2, 0, 0, 2, 1, 128, lengths([0, 0]), quant_mode="mxfp8")
    out, lse = flash_attn_func(q, k, v, **{**opts, "q_descale": qs}, scheduler_metadata=md)
    assert out.shape == (2, 0, 2, 128) and lse.shape == (2, 2, 0)


def test_quantizer_group_axes():
    s = torch.arange(67)[:, None, None]
    d = torch.arange(192)[None, None, :]
    # Powers of two on both sides of a scale boundary are exactly representable.
    original = torch.ldexp(torch.ones((67, 1, 192)), (s // 32) * 5 + d // 32 - 5).bfloat16()
    for operand in ("q", "k", "v"):
        data, scales = quantize_mxfp8(original.npu(), operand=operand)
        assert scales.dtype == getattr(torch, "float8_e8m0fnu", torch.uint8)
        torch.testing.assert_close(decode(data, scales, operand), original.float(), atol=0, rtol=0)


def test_prepared_prefill_owns_forced_splits():
    q, qs = quant((1, 129, 2, 192), "q", 71)
    k, ks = quant((1, 387, 1, 192), "k", 72)
    v, vs = quant(k.shape, "v", 73)
    lens = lengths([387])
    opts = dict(q_descale=qs, k_descale=ks, v_descale=vs, return_attn_probs=True)
    md = get_scheduler_metadata(1, 129, 387, 2, 1, 192, lens, num_splits=3, quant_mode="mxfp8")
    saved = md.clone()
    out, lse = flash_attn_func(q, k, v, scheduler_metadata=saved, **opts)
    direct, direct_lse = flash_attn_func(q, k, v, num_splits=3, **opts)
    assert torch.equal(out, direct) and torch.equal(lse, direct_lse)
    check(
        out[0],
        lse[0],
        reference(
            decode(q[0], qs[0], "q"),
            decode(k[0], ks[0], "k"),
            decode(v[0], vs[0], "v"),
            causal=False,
            splits=3,
        ),
    )
    lens.fill_(388)
    get_scheduler_metadata(1, 129, 387, 2, 1, 192, lens, num_splits=3, quant_mode="mxfp8", out=md)
    assert torch.equal(saved, md)


def test_planner_and_forward_inside_capture():
    q, qs = quant((1, 3, 2, 128), "q", 60)
    k, ks = quant((1, 93, 1, 128), "k", 61)
    v, vs = quant(k.shape, "v", 62)
    lens = lengths([91])
    keys = dict(q_descale=qs, k_descale=ks, v_descale=vs, return_softmax_lse=True)
    config = (1, 3, 93, 2, 1, 128, lens)
    md = get_scheduler_metadata(*config, quant_mode="mxfp8")
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        get_scheduler_metadata(*config, out=md, quant_mode="mxfp8")
        out, lse = flash_attn_with_kvcache(q, k, v, scheduler_metadata=md, **keys)
    for n in (23, 80):
        lens.fill_(n)
        graph.replay()
        eager, eager_lse = flash_attn_with_kvcache(q, k, v, cache_seqlens=lens, **keys)
        assert torch.equal(out, eager) and torch.equal(lse, eager_lse)
    cuq, cuk = lengths([0, 3]), lengths([0, 80])
    packed = get_scheduler_metadata(
        1, 3, 93, 2, 1, 128, cu_seqlens_q=cuq, cu_seqlens_k=cuk, quant_mode="mxfp8"
    )
    assert packed.device == q.device and packed.dtype == torch.uint8


@pytest.mark.parametrize("outer_512", [False, True])
@pytest.mark.parametrize(("d", "left"), [(128, -1), (192, 512)])
def test_paged_prefill_pipeline_metadata_replay(d, left, outer_512):
    q_rows, page_size = 145, 128
    page_ids = (5, 0, 4, 2, 1, 3)
    capacity = len(page_ids) * page_size
    q, qs = quant((1, q_rows, 2, d), "q", 80)
    k, ks = quant((len(page_ids), page_size, 1, d), "k", 81)
    v, vs = quant(k.shape, "v", 82)
    page_table = lengths([page_ids])
    lens = lengths([642])
    plan_args = (1, q_rows, capacity, 2, 1, d, lens)
    opts = dict(causal=True, window_size=(left, 0), num_splits=1)
    plan_opts = dict(page_size=page_size, quant_mode="mxfp8", **opts)
    plan = get_scheduler_metadata(*plan_args, **plan_opts).clone()
    if outer_512:
        plan_opts["quant_mode"] = "mxfp8_512"
    call_opts = dict(
        page_table=page_table,
        q_descale=qs,
        k_descale=ks,
        v_descale=vs,
        quant_mode=plan_opts["quant_mode"],
        return_softmax_lse=True,
        **opts,
    )
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        out, lse = flash_attn_with_kvcache(q, k, v, scheduler_metadata=plan, **call_opts)

    dq = decode(q[0], qs[0], "q")
    dk = torch.cat([decode(k[i], ks[i], "k") for i in page_ids])
    dv = torch.cat([decode(v[i], vs[i], "v") for i in page_ids])
    for length in (642, 389, 33, 642):
        lens.fill_(length)
        assert (
            get_scheduler_metadata(*plan_args, out=plan, **plan_opts).data_ptr() == plan.data_ptr()
        )
        graph.replay()
        eager, eager_lse = flash_attn_with_kvcache(q, k, v, cache_seqlens=lens, **call_opts)
        assert torch.equal(out, eager) and torch.equal(lse, eager_lse)
        check(
            out[0], lse[0], reference(dq, dk[:length], dv[:length], left=left)
        )


def test_outer_512_packed_prefill_with_splits():
    d = 128
    q, qs = quant((218, 2, d), "q", 119)
    k, ks = quant((1230, 1, d), "k", 120)
    v0, vs0 = quant((1033, 1, d), "v", 121)
    v1, vs1 = quant((197, 1, d), "v", 122)
    v = torch.cat([x.view(torch.uint8) for x in (v0, v1)]).view(v0.dtype)
    vs = torch.cat([vs0.view(torch.uint8), vs1.view(torch.uint8)])
    cuq, cuk = lengths([0, 149, 218]), lengths([0, 1033, 1230])
    usedq, usedk = lengths([145, 65]), lengths([1027, 193])
    plan = get_scheduler_metadata(
        2,
        149,
        1033,
        2,
        1,
        d,
        usedk,
        cu_seqlens_q=cuq,
        cu_seqlens_k=cuk,
        seqused_q=usedq,
        causal=True,
        num_splits=2,
        quant_mode="mxfp8_512",
    )
    opts = dict(q_descale=qs, k_descale=ks, v_descale=vs, causal=True, return_attn_probs=True)
    inputs = (q, k, v, cuq, cuk, 149, 1033)
    out, lse = flash_attn_varlen_func(
        *inputs, scheduler_metadata=plan, quant_mode="mxfp8_512", **opts
    )
    eager, eager_lse = flash_attn_varlen_func(
        *inputs, seqused_q=usedq, seqused_k=usedk, num_splits=2, quant_mode="mxfp8_512", **opts
    )
    assert torch.equal(out, eager) and torch.equal(lse, eager_lse)
    dq, dk = decode(q, qs, "q"), decode(k, ks, "k")
    for qlo, qhi, qend, klo, khi, dv in (
        (0, 145, 149, 0, 1027, decode(v0, vs0, "v")[:1027]),
        (149, 214, 218, 1033, 1226, decode(v1, vs1, "v")[:193]),
    ):
        check(
            out[qlo:qhi],
            lse[:, qlo:qhi],
            reference(dq[qlo:qhi], dk[klo:khi], dv, splits=2),
        )
        assert not out[qhi:qend].count_nonzero().item()
        assert lse[:, qhi:qend].isposinf().all().item()


def test_probability_rescale_across_halves():
    # The second 128-key tile raises the first half's basis, and the next
    # half raises it again. V selects only the first half's contribution.
    dim, keys = 128, 513
    q = torch.zeros((1, 2, 1, dim), dtype=torch.bfloat16)
    k = torch.zeros((1, keys, 1, dim), dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    q[..., 0] = 1
    k[:, :128, :, 0] = -3
    k[:, 128:256, :, 0] = 1.25
    k[:, 256:512, :, 0] = 3
    v[:, :256, :, 0] = 1
    q, qs = quantize_mxfp8(q.npu(), operand="q")
    k, ks = quantize_mxfp8(k.npu(), operand="k")
    v, vs = quantize_mxfp8(v.npu(), operand="v")
    o, lse = flash_attn_func(q, k, v, q_descale=qs, k_descale=ks, v_descale=vs,
                             quant_mode="mxfp8", softmax_scale=1.0, return_attn_probs=True)
    den = 128 * math.exp(-3) + 128 * math.exp(1.25) + 256 * math.exp(3) + 1
    raw = torch.tensor([math.exp(-3) / 4, math.exp(1.25) / 4])
    numerator = 128 * raw.to(torch.float8_e4m3fn).float().sum() * 4
    expected = torch.zeros_like(o.cpu())
    expected[..., 0] = numerator / den
    assert torch.equal(o.cpu(), expected)
    torch.testing.assert_close(lse.cpu(), torch.full_like(lse.cpu(), math.log(den)), atol=2e-6, rtol=0)


@pytest.mark.parametrize("splits", [1, 2])
def test_fia_bf16_midpoint_rounding(splits):
    # (511 * 1 + 3) / 512 is halfway between BF16 1 and its next neighbor.
    dim, keys = 128, 512
    q = torch.zeros((1, 2, 1, dim), dtype=torch.bfloat16, device="npu")
    k = torch.zeros((1, keys, 1, dim), dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    v[..., 0], v[..., 1] = 1, -1
    v[0, -1, 0, 0], v[0, -1, 0, 1] = 3, -3
    q, qs = quantize_mxfp8(q, operand="q")
    k, ks = quantize_mxfp8(k.npu(), operand="k")
    v, vs = quantize_mxfp8(v.npu(), operand="v")
    o = flash_attn_func(
        q, k, v, q_descale=qs, k_descale=ks, v_descale=vs, quant_mode="mxfp8", num_splits=splits
    )
    expected = torch.zeros_like(o.cpu())
    expected[..., 0], expected[..., 1] = 1.0078125, -1.0078125
    assert torch.equal(o.cpu(), expected)


@pytest.mark.parametrize("dim,splits", [(128, 1), (192, 3)])
def test_delayed_pv_uses_original_task(dim, splits):
    # More query-block/head tasks than AICs. Consecutive tasks on a core have
    # different destinations and softmax state, including a partial query block.
    batch, nq, nk, hq, hkv = 2, 149, 1539, 12, 3
    q, qs = quant((batch, nq, hq, dim), "q", 97)
    k, ks = quant((batch, nk, hkv, dim), "k", 98)
    v, vs = quant(k.shape, "v", 99)
    lens = lengths([nk] * batch)
    plan = get_scheduler_metadata(
        batch, nq, nk, hq, hkv, dim, lens, causal=True, num_splits=splits, quant_mode="mxfp8"
    )
    options = dict(causal=True, num_splits=splits, quant_mode="mxfp8", return_attn_probs=True)
    out, lse = flash_attn_func(
        q, k, v, q_descale=qs, k_descale=ks, v_descale=vs, scheduler_metadata=plan, **options
    )
    for b in range(batch):
        for head in (0, 5, 11):
            kv_head = head // (hq // hkv)
            qi = (slice(b, b + 1), slice(None), slice(head, head + 1))
            ki = (slice(b, b + 1), slice(None), slice(kv_head, kv_head + 1))
            # Each isolated call gives the same query rows their own head and KV data.
            single, single_lse = flash_attn_func(
                q[qi].contiguous(), k[ki].contiguous(), v[ki].contiguous(),
                q_descale=qs[qi].contiguous(), k_descale=ks[ki].contiguous(),
                v_descale=vs[ki].contiguous(), **options
            )
            assert torch.equal(out[b, :, head], single[0, :, 0])
            assert torch.equal(lse[b, head], single_lse[0, 0])


def test_fusion_layout_keeps_heads_independent():
    # Delayed PV must use the original Q tile and KV head after Q rotates.
    # The final Q and KV tiles are partial and the second sequence is shorter.
    batch, nq, nk, hq, hkv, dim = 2, 385, 1051, 16, 4, 128
    q, qs = quant((batch, nq, hq, dim), "q", 133)
    k, ks = quant((batch, nk, hkv, dim), "k", 134)
    v, vs = quant(k.shape, "v", 135)
    plan = get_scheduler_metadata(
        batch, nq, nk, hq, hkv, dim, lengths([nk, nk - 19]),
        causal=True, num_splits=1, quant_mode="mxfp8_paired_q",
    )
    options = dict(
        q_descale=qs, k_descale=ks, v_descale=vs,
        causal=True, num_splits=1, return_attn_probs=True,
    )
    expected_o, expected_lse = flash_attn_func(q, k, v, scheduler_metadata=plan, **options)
    for _ in range(2):
        out, lse = flash_attn_func(
            q, k, v, quant_mode="mxfp8_paired_q", scheduler_metadata=plan.clone(), **options
        )
        assert torch.equal(out.view(torch.int16), expected_o.view(torch.int16))
        assert torch.equal(lse.view(torch.int32), expected_lse.view(torch.int32))


@pytest.mark.parametrize("head_major,strided_table", [(False, False), (True, False), (False, True)])
def test_fusion_layout_paged_lse_and_legacy_plan(head_major, strided_table):
    q, qs = quant((1, 193, 6, 128), "q", 171)
    k, ks = quant((5, 128, 2, 128), "k", 172)
    v, vs = quant(k.shape, "v", 173)
    if head_major:
        k, ks, v, vs = [
            x.view(torch.uint8).transpose(1, 2).contiguous().transpose(1, 2).view(x.dtype)
            for x in (k, ks, v, vs)
        ]
    table = lengths([[3, 99, 1, 99, 4, 99]])[:, ::2]
    if not strided_table:
        table = table.contiguous()
    args = (1, 193, 384, 6, 2, 128, lengths([342]))
    opts = dict(causal=True, page_size=128, num_splits=1, quant_mode="mxfp8")
    plan = get_scheduler_metadata(*args, **opts)
    cores = int(plan.cpu().view(torch.int32).flatten()[27])
    # The legacy v4 prefix can be refreshed in its original allocation.
    legacy = torch.empty_like(plan[:-cores])
    get_scheduler_metadata(*args, out=legacy, **opts)
    call = dict(page_table=table, q_descale=qs, k_descale=ks, v_descale=vs, causal=True, num_splits=1)
    expected_o, expected_lse = flash_attn_with_kvcache(
        q, k, v, scheduler_metadata=plan, return_softmax_lse=True, **call
    )
    for md in (plan, legacy.clone()):
        result = flash_attn_with_kvcache(
            q, k, v, scheduler_metadata=md, quant_mode="mxfp8_paired_q", **call
        )
        assert torch.equal(result, expected_o)
        out, lse = flash_attn_with_kvcache(
            q, k, v, scheduler_metadata=md, quant_mode="mxfp8_paired_q", return_softmax_lse=True, **call
        )
        assert torch.equal(out, expected_o)
        assert torch.equal(lse, expected_lse)


def test_fusion_layout_crosses_packed_sequence_boundaries():
    q, qs = quant((285, 3, 128), "q", 174)
    k, ks = quant((782, 1, 128), "k", 175)
    v0, vs0 = quant((267, 1, 128), "v", 176)
    v2, vs2 = quant((515, 1, 128), "v", 177)
    v = torch.cat([x.view(torch.uint8) for x in (v0, v2)]).view(v0.dtype)
    vs = torch.cat([x.view(torch.uint8) for x in (vs0, vs2)]).view(vs0.dtype)
    cuq, cuk = lengths([0, 151, 151, 285]), lengths([0, 267, 267, 782])
    call = dict(q_descale=qs, k_descale=ks, v_descale=vs, causal=True, return_attn_probs=True)
    expected = flash_attn_varlen_func(q, k, v, cuq, cuk, 151, 515, quant_mode="mxfp8", **call)
    actual = flash_attn_varlen_func(q, k, v, cuq, cuk, 151, 515, quant_mode="mxfp8_paired_q", **call)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
