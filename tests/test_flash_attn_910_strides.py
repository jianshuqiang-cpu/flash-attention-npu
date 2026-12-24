# Copyright (c) 2026, Minghua Shen.

"""Logical tensor strides, legacy BNSD ABI, and zero-D2H NPUGraph replay for Ascend 910 FA2/FA3/FA4."""

import importlib

import pytest
import torch
import torch_npu

pytestmark = pytest.mark.skipif(
    not torch_npu.npu.is_available() or "Ascend910" not in torch_npu.npu.get_device_name(),
    reason="Ascend910 native kernels",
)


def _fa_module(version):
    return importlib.import_module("flash_attn_npu" if version == 2 else f"flash_attn_npu_{version}")


def _fwd_return_kwargs(version):
    if version == 2:
        return {"return_attn_probs": True}
    if version == 3:
        return {"return_attn_probs": True}
    return {"return_lse": True}


@pytest.mark.parametrize("version", [2, 3, 4], ids=["fa2", "fa3", "fa4"])
@pytest.mark.parametrize("causal,fallback", [(False, False), (True, False), (False, True)])
def test_dense_strided_autograd(version, causal, fallback):
    fa = _fa_module(version)
    torch.manual_seed(731)
    q = torch.randn(2, 6, 37, 64, device="npu", dtype=torch.float16).transpose(1, 2)
    k = torch.randn(2, 73, 2, 64, device="npu", dtype=q.dtype)
    v = torch.randn(4, 2, 73, 64, device="npu", dtype=q.dtype)[1::2].transpose(1, 2)
    if fallback:
        q = torch.randn(2, 37, 6, 128, device="npu", dtype=q.dtype)[..., ::2]
        k = k[:, :1].expand_as(k)
    dout = torch.randn_like(q.contiguous())
    kwargs = _fwd_return_kwargs(version)

    def run(inputs):
        inputs = tuple(x.detach().requires_grad_() for x in inputs)
        res = fa.flash_attn_func(*inputs, causal=causal, **kwargs)
        out, lse = res[0], res[1]
        assert out.shape == q.shape and out.is_contiguous()
        assert lse.shape == (2, 6, 37)
        return out, lse, *torch.autograd.grad(out, inputs, dout)

    actual = run((q, k, v))
    packed = run(tuple(x.contiguous() for x in (q, k, v)))
    for a, b in zip(actual, packed):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("version", [2, 3, 4], ids=["fa2", "fa3", "fa4"])
@torch.no_grad()
def test_large_q_head_stride_over_65535(version):
    """BNSD view where qHeadStride = S * D = 1024 * 128 = 131072 > Nd2Nz uint16 limit (65535)."""
    fa = _fa_module(version)
    torch.manual_seed(739)
    q = torch.randn(1, 4, 1024, 128, device="npu", dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(1, 2, 1024, 128, device="npu", dtype=torch.bfloat16).transpose(1, 2)
    v = torch.randn(1, 2, 1024, 128, device="npu", dtype=torch.bfloat16).transpose(1, 2)
    assert q.stride(2) == 1024 * 128 > 65535
    kwargs = _fwd_return_kwargs(version)
    actual = fa.flash_attn_func(q, k, v, causal=True, **kwargs)[:2]
    expected = fa.flash_attn_func(q.contiguous(), k.contiguous(), v.contiguous(), causal=True, **kwargs)[:2]
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("version", [2, 3, 4], ids=["fa2", "fa3", "fa4"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_mixed_paged_strides(version, dtype):
    """K is physical BNBD with page gaps; V is physical BBND with different page pitch."""
    fa = _fa_module(version)
    torch.manual_seed(818)

    pages_per_batch = 3
    pages = 2 * pages_per_batch
    k = torch.randn((pages * 2, 2, 128, 128), device="npu", dtype=dtype)[1::2].transpose(1, 2)
    v = torch.randn((pages * 3, 128, 2, 128), device="npu", dtype=dtype)[2::3]
    capacity = 128 * pages_per_batch
    used = torch.tensor([capacity - 7, capacity - 21], device="npu", dtype=torch.int32)
    table = torch.randperm(pages, dtype=torch.int32).reshape(2, pages_per_batch).npu()

    if version == 2:
        q = torch.randn((4, 4, 3, 128), device="npu", dtype=dtype)[1::2].transpose(1, 2)
        actual = fa.flash_attn_with_kvcache(
            q, k, v, cache_seqlens=used, block_table=table, return_softmax_lse=True
        )
        expected = fa.flash_attn_with_kvcache(
            q.contiguous(), k.contiguous(), v.contiguous(), cache_seqlens=used, block_table=table, return_softmax_lse=True
        )
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
        return

    q = torch.randn((11, 4, 128), device="npu", dtype=dtype)[::2]  # tail tokens outside cu_seqlens_q
    cu = torch.tensor([0, 1, 4], device="npu", dtype=torch.int32)
    kwargs = dict(cu_seqlens_q=cu, max_seqlen_q=3, page_table=table, num_splits=1)
    if version == 3:
        forward = fa.flash_attn_with_kvcache
        kwargs.update(cache_seqlens=used, return_softmax_lse=True)
    else:
        forward = fa.flash_attn_varlen_func
        kwargs.update(seqused_k=used, max_seqlen_k=capacity, return_lse=True)

    actual = forward(q, k, v, **kwargs)
    expected = forward(q[:4].contiguous(), k.contiguous(), v.contiguous(), **kwargs)
    assert actual[1].shape == (4, 6)
    torch.testing.assert_close(actual[0][:4], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1][:, :4], expected[1], rtol=0, atol=0)


@pytest.mark.parametrize("version", [2, 3, 4], ids=["fa2", "fa3", "fa4"])
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "varlen"])
@torch.no_grad()
def test_forward_with_gaps_on_every_outer_axis(version, packed):
    fa = _fa_module(version)
    torch.manual_seed(615)

    def strided(shape):
        steps = (2, 3) if packed else (2, 3, 2)
        backing_shape = [length * step for length, step in zip(shape[:-1], steps)] + [shape[-1] + 3]
        backing = torch.randn(backing_shape, device="npu", dtype=torch.float16)
        slices = tuple(slice(1, None, step) for step in steps) + (slice(1, shape[-1] + 1),)
        result = backing[slices]
        assert result.shape == shape and result.stride(-1) == 1 and result.storage_offset() > 0
        return result

    q_shape = (17, 4, 64) if packed else (2, 17, 4, 64)
    kv_shape = (41, 2, 64) if packed else (2, 41, 2, 64)
    q, k, v = (strided(shape) for shape in (q_shape, kv_shape, kv_shape))
    opts = _fwd_return_kwargs(version)
    func = fa.flash_attn_varlen_func if packed else fa.flash_attn_func
    if packed:
        opts.update(
            cu_seqlens_q=torch.tensor([0, 6, 17], dtype=torch.int32, device="npu"),
            cu_seqlens_k=torch.tensor([0, 16, 41], dtype=torch.int32, device="npu"),
            max_seqlen_q=11,
            max_seqlen_k=25,
        )

    actual = func(q, k, v, **opts)[:2]
    expected = func(q.contiguous(), k.contiguous(), v.contiguous(), **opts)[:2]
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("version", [2, 3, 4], ids=["fa2", "fa3", "fa4"])
@pytest.mark.parametrize("paged", [False, True], ids=["dense-bnsd", "paged-bnbd"])
@torch.no_grad()
def test_npugraph_strides_no_d2h(version, paged):
    """Capture and replay strided Q/K/V under NPUGraph (which forbids D2H sync) with reusable metadata."""
    fa = _fa_module(version)
    torch.manual_seed(829)
    dtype = torch.bfloat16

    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    used = i32([193, 145])
    if paged:
        table = i32([[3, 1], [0, 2]])
        k = torch.randn((8, 2, 128, 128), dtype=dtype, device="npu")[1::2].transpose(1, 2)
        v = torch.randn((12, 128, 2, 128), dtype=dtype, device="npu")[2::3]
        if version == 2:
            cu_q = None
            q = torch.randn((4, 4, 3, 128), dtype=dtype, device="npu")[1::2].transpose(1, 2)
        else:
            cu_q = i32([0, 2, 5])
            q = torch.randn((10, 4, 128), dtype=dtype, device="npu")[1::2]
    else:
        cu_q = table = None
        q = torch.randn((2, 4, 3, 128), dtype=dtype, device="npu").transpose(1, 2)
        k = torch.randn((4, 2, 256, 128), dtype=dtype, device="npu")[1::2].transpose(1, 2)
        v = torch.randn((6, 256, 2, 128), dtype=dtype, device="npu")[2::3]

    def plan():
        if version == 2:
            return fa.get_scheduler_metadata(
                2, 3, 256, 4, 2, 128, used, page_size=128 if paged else None, causal=True, num_splits=1
            )
        if version == 3:
            return fa.get_scheduler_metadata(
                2, 3, 256, 4, 2, 128, used, cu_seqlens_q=cu_q, page_size=128 if paged else None,
                qkv_dtype=dtype, causal=True, num_splits=1
            )
        return fa.get_scheduler_metadata(
            3, 256, 4, 2, 128, seqused_k=used, cu_seqlens_q=cu_q, causal=True, num_splits=1
        )

    def forward(q_in, k_in, v_in, metadata):
        if version == 2:
            return fa.flash_attn_with_kvcache(
                q_in, k_in, v_in, cache_seqlens=used, block_table=table,
                causal=True, num_splits=1, return_softmax_lse=True, scheduler_metadata=metadata
            )
        if version == 3:
            return fa.flash_attn_with_kvcache(
                q_in, k_in, v_in, cache_seqlens=used, cu_seqlens_q=cu_q, max_seqlen_q=3 if paged else None,
                page_table=table, causal=True, num_splits=1, return_softmax_lse=True, scheduler_metadata=metadata
            )
        if paged:
            return fa.flash_attn_varlen_func(
                q_in, k_in, v_in, cu_seqlens_q=cu_q, max_seqlen_q=3, max_seqlen_k=256,
                seqused_k=used, page_table=table, causal=True, num_splits=1, return_lse=True,
                scheduler_metadata=metadata
            )
        return fa.flash_attn_varlen_func(
            q_in, k_in, v_in, max_seqlen_q=3, max_seqlen_k=256,
            seqused_k=used, causal=True, num_splits=1, return_lse=True, scheduler_metadata=metadata
        )

    metadata = plan()
    forward(q, k, v, metadata)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = forward(q, k, v, metadata)

    for step in range(2):
        if step == 1:
            used.copy_(i32([97, 121]))
            metadata.copy_(plan())
        before = metadata.clone()
        packed = tuple(x.contiguous() for x in (q, k, v))
        expected = forward(*packed, plan())
        packed_out = forward(*packed, metadata)
        graph.replay()
        for res in (packed_out, captured):
            torch.testing.assert_close(res[0], expected[0], rtol=0, atol=0)
            torch.testing.assert_close(res[1], expected[1], rtol=0, atol=0)
        assert torch.equal(metadata, before)


@pytest.mark.parametrize("version", [2, 3, 4], ids=["fa2", "fa3", "fa4"])
@pytest.mark.parametrize("layout", ("bnsd", "strided_gap"))
def test_non_metadata_dense_strided_no_d2h(version, layout, monkeypatch):
    """Non-metadata dense strided forward must not trigger any Python or extra C++ D2H."""
    import glob
    import json
    import os
    import shutil
    import tempfile

    fa = _fa_module(version)
    torch.manual_seed(401)
    q = torch.randn(2, 64, 8, 128, device="npu", dtype=torch.bfloat16)
    k = torch.randn(2, 64, 4, 128, device="npu", dtype=torch.bfloat16)
    v = torch.randn(2, 64, 4, 128, device="npu", dtype=torch.bfloat16)
    if layout == "bnsd":
        q_in = q.transpose(1, 2).contiguous().transpose(1, 2)
        k_in = k.transpose(1, 2).contiguous().transpose(1, 2)
        v_in = v.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        q_base = torch.randn(5, 130, 17, 128, device="npu", dtype=torch.bfloat16)
        k_base = torch.randn(5, 130, 9, 128, device="npu", dtype=torch.bfloat16)
        v_base = torch.randn(5, 130, 9, 128, device="npu", dtype=torch.bfloat16)
        q_in = q_base[1::2, 1:129:2, 1:17:2, :]
        k_in = k_base[1::2, 1:129:2, 1:9:2, :]
        v_in = v_base[1::2, 1:129:2, 1:9:2, :]

    q_c, k_c, v_c = q_in.contiguous(), k_in.contiguous(), v_in.contiguous()

    # Warmup outside profiler and guard.
    ref_out = fa.flash_attn_func(q_c, k_c, v_c, causal=True)
    fa.flash_attn_func(q_in, k_in, v_in, causal=True)
    torch.npu.synchronize()

    # 1. Guard Python-level D2H triggers (.item() / .cpu() / .tolist()).
    def _forbid(*args, **kwargs):
        raise AssertionError("Unexpected Python D2H call during non-metadata forward")

    monkeypatch.setattr(torch.Tensor, "item", _forbid)
    monkeypatch.setattr(torch.Tensor, "cpu", _forbid)
    monkeypatch.setattr(torch.Tensor, "tolist", _forbid)

    def _count_syncs(fn):
        tmpdir = tempfile.mkdtemp(prefix="fa910_nonmeta_d2h_")
        try:
            cfg = torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            )
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(tmpdir),
                experimental_config=cfg,
            ):
                res = fn()
            torch.npu.synchronize()
            traces = glob.glob(os.path.join(tmpdir, "**", "trace_view.json"), recursive=True)
            assert traces, "Expected profiler trace_view.json"
            events = json.loads(open(traces[0]).read())
            syncs = sum(1 for e in events if "aclrtSynchronizeStream" in str(e.get("name", "")))
            return res, syncs
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    # 2. Strided/BNSD non-metadata forward must add zero stream syncs vs contiguous BSND.
    _, base_syncs = _count_syncs(lambda: fa.flash_attn_func(q_c, k_c, v_c, causal=True))
    out, strided_syncs = _count_syncs(lambda: fa.flash_attn_func(q_in, k_in, v_in, causal=True))
    assert strided_syncs <= base_syncs, (
        f"Strided fa{version}/{layout} triggered extra stream syncs (D2H): {strided_syncs} > {base_syncs}"
    )

    monkeypatch.undo()
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)


@pytest.mark.parametrize("version", [2, 3, 4], ids=["fa2", "fa3", "fa4"])
@pytest.mark.parametrize("causal", [False, True])
def test_varlen_strided_autograd(version, causal):
    """Varlen TND forward+backward with non-contiguous outer strides & storage_offset."""
    fa = _fa_module(version)
    torch.manual_seed(913)
    cu_q = torch.tensor([0, 19, 43], dtype=torch.int32, device="npu")
    cu_k = torch.tensor([0, 27, 64], dtype=torch.int32, device="npu")
    q_base = torch.randn(90, 9, 64, device="npu", dtype=torch.bfloat16)
    k_base = torch.randn(132, 5, 64, device="npu", dtype=torch.bfloat16)
    v_base = torch.randn(132, 5, 64, device="npu", dtype=torch.bfloat16)
    q = q_base[2:88:2, 1:9:2, :].detach().requires_grad_(True)
    k = k_base[2:130:2, 1:5:2, :].detach().requires_grad_(True)
    v = v_base[2:130:2, 1:5:2, :].detach().requires_grad_(True)
    dout = torch.randn(43, 4, 64, device="npu", dtype=torch.bfloat16)

    q_c = q.detach().contiguous().requires_grad_(True)
    k_c = k.detach().contiguous().requires_grad_(True)
    v_c = v.detach().contiguous().requires_grad_(True)

    kw = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=24, max_seqlen_k=37, causal=causal)
    out = fa.flash_attn_varlen_func(q, k, v, **kw)
    out_c = fa.flash_attn_varlen_func(q_c, k_c, v_c, **kw)
    out.backward(dout)
    out_c.backward(dout)

    torch.testing.assert_close(out, out_c, rtol=0, atol=0)
    torch.testing.assert_close(q.grad, q_c.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k.grad, k_c.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v.grad, v_c.grad, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("version", [2, 3], ids=["fa2", "fa3"])
@pytest.mark.parametrize("page_size", [1, 16], ids=["page1", "page16"])
def test_append_kv_noncontiguous_new_and_page_size_1(version, page_size):
    """Append-KV with non-contiguous k_new/v_new (stride(-1)==1) and page_size==1."""
    fa = _fa_module(version)
    torch.manual_seed(1021)
    B, H, Hk, D, s_old, s_new = 2, 8, 4, 64, 2, 3
    max_pages = (s_old + s_new + page_size - 1) // page_size
    num_pages = B * max_pages
    q = torch.randn(B, s_new, H, D, device="npu", dtype=torch.bfloat16)
    k_cache_ref = torch.randn(num_pages, page_size, Hk, D, device="npu", dtype=torch.bfloat16)
    v_cache_ref = torch.randn(num_pages, page_size, Hk, D, device="npu", dtype=torch.bfloat16)
    k_cache = k_cache_ref.clone()
    v_cache = v_cache_ref.clone()
    k_new_c = torch.randn(B, s_new, Hk, D, device="npu", dtype=torch.bfloat16)
    v_new_c = torch.randn(B, s_new, Hk, D, device="npu", dtype=torch.bfloat16)
    # Non-contiguous BNSD-transposed k_new/v_new with stride(-1) == 1.
    k_new_nc = k_new_c.transpose(1, 2).contiguous().transpose(1, 2)
    v_new_nc = v_new_c.transpose(1, 2).contiguous().transpose(1, 2)
    assert not k_new_nc.is_contiguous() and k_new_nc.stride(-1) == 1
    table = torch.arange(num_pages, dtype=torch.int32, device="npu").view(B, max_pages)
    used = torch.full((B,), s_old, dtype=torch.int32, device="npu")

    kw_table = {"block_table": table} if version == 2 else {"page_table": table}
    out_ref = fa.flash_attn_with_kvcache(q, k_cache_ref, v_cache_ref, k=k_new_c, v=v_new_c, cache_seqlens=used, **kw_table)
    out = fa.flash_attn_with_kvcache(q, k_cache, v_cache, k=k_new_nc, v=v_new_nc, cache_seqlens=used, **kw_table)

    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(k_cache, k_cache_ref, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_cache_ref, rtol=0, atol=0)


@pytest.mark.parametrize("version", [2, 3, 4], ids=["fa2", "fa3", "fa4"])
def test_bwd_seqlen_1_zero_stride_and_large_d128_stride(version):
    """Backward handles size-1 zero-stride dims and D==128 token stride >= 65536."""
    fa = _fa_module(version)
    torch.manual_seed(1103)

    # 1. Size-1 sequence axis with stride == 0 (broadcast/expand).
    base_q = torch.randn(1, 1, 4, 64, device="npu", dtype=torch.bfloat16)
    base_k = torch.randn(1, 1, 4, 64, device="npu", dtype=torch.bfloat16)
    base_v = torch.randn(1, 1, 4, 64, device="npu", dtype=torch.bfloat16)
    q = base_q.expand(2, 1, 4, 64).detach().requires_grad_(True)
    k = base_k.expand(2, 1, 4, 64).detach().requires_grad_(True)
    v = base_v.expand(2, 1, 4, 64).detach().requires_grad_(True)
    q_c = q.detach().contiguous().requires_grad_(True)
    k_c = k.detach().contiguous().requires_grad_(True)
    v_c = v.detach().contiguous().requires_grad_(True)
    dout = torch.randn(2, 1, 4, 64, device="npu", dtype=torch.bfloat16)
    out = fa.flash_attn_func(q, k, v, causal=False)
    out_c = fa.flash_attn_func(q_c, k_c, v_c, causal=False)
    out.backward(dout)
    out_c.backward(dout)
    torch.testing.assert_close(out, out_c, rtol=0, atol=0)
    torch.testing.assert_close(q.grad, q_c.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k.grad, k_c.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v.grad, v_c.grad, rtol=1e-2, atol=1e-2)

    # 2. D == 128 with token stride >= 65536 (would truncate uint16_t in Cube1CopyGmToL1).
    big_q = torch.randn(1, 32, 260, 128, device="npu", dtype=torch.bfloat16)
    big_k = torch.randn(1, 32, 260, 128, device="npu", dtype=torch.bfloat16)
    big_v = torch.randn(1, 32, 260, 128, device="npu", dtype=torch.bfloat16)
    # Stride along seq dim = 2 * 260 * 128 = 66560 > 65535.
    q2 = big_q[:, ::2, :4, :].detach().requires_grad_(True)
    k2 = big_k[:, ::2, :4, :].detach().requires_grad_(True)
    v2 = big_v[:, ::2, :4, :].detach().requires_grad_(True)
    assert q2.stride(1) == 66560
    q2_c = q2.detach().contiguous().requires_grad_(True)
    k2_c = k2.detach().contiguous().requires_grad_(True)
    v2_c = v2.detach().contiguous().requires_grad_(True)
    dout2 = torch.randn(1, 16, 4, 128, device="npu", dtype=torch.bfloat16)
    out2 = fa.flash_attn_func(q2, k2, v2, causal=True)
    out2_c = fa.flash_attn_func(q2_c, k2_c, v2_c, causal=True)
    out2.backward(dout2)
    out2_c.backward(dout2)
    torch.testing.assert_close(out2, out2_c, rtol=0, atol=0)
    torch.testing.assert_close(q2.grad, q2_c.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k2.grad, k2_c.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v2.grad, v2_c.grad, rtol=1e-2, atol=1e-2)


def test_fa4_direct_varlen_default_layout():
    """FA4 _flash_attn_forward with cu_seqlens_q and default layout=1 dispatches TND."""
    import flash_attn_npu_4.flash_attn_npu_interface as fa4_iface

    torch.manual_seed(1207)
    q = torch.randn(17, 4, 64, device="npu", dtype=torch.bfloat16)
    k = torch.randn(17, 2, 64, device="npu", dtype=torch.bfloat16)
    v = torch.randn(17, 2, 64, device="npu", dtype=torch.bfloat16)
    cu = torch.tensor([0, 6, 17], dtype=torch.int32, device="npu")
    out_default, lse_default = fa4_iface._flash_attn_forward(
        q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=11, max_seqlen_k=11, causal=True
    )
    out_tnd, lse_tnd = fa4_iface._flash_attn_forward(
        q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=11, max_seqlen_k=11, causal=True, layout=0
    )
    torch.testing.assert_close(out_default, out_tnd, rtol=0, atol=0)
    torch.testing.assert_close(lse_default, lse_tnd, rtol=0, atol=0)
