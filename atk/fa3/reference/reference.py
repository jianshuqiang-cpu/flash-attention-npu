# Copyright (c) 2026, Minghua Shen.

"""Contract-based CPU golden; analytic backward with FP32 low-model matmuls.

The manual backward follows the structure of the supplied fa_small_op_golden:
dP=dO@V.T, softmax Jacobian, dQ/dK, and grouped dK/dV reduction. The ideal
reference stays FP64; the low model rounds P/dS to input dtype but accumulates
matrix products and GQA reductions in FP32. No operator code is imported.
"""

from __future__ import annotations

import math

import torch


def effective_k_lengths(s):
    if s["api"] == "kvcache" and not s["append"] and s["cache_kind"] == "none":
        # fwd_kvcache's documented-by-code default fills the physical S axis.
        # Paged S is page_size; it is not the page-table row's total capacity.
        return [s["page_size"] if s["paged"] else s["capacity"]] * s["batch"]
    return list(s["k_lengths"])


def _masked_scores(q, k, s, slopes, dtype):
    nq, h, d = q.shape
    nk, hk, _ = k.shape
    q, k = (x.to(dtype).transpose(0, 1) for x in (q, k))
    scale = torch.tensor(d**-0.5 if s["softmax_scale"] is None else s["softmax_scale"], dtype=dtype)
    group = h // hk
    qr = q.reshape(hk, group, nq, d)
    kr = k.unsqueeze(1).transpose(-2, -1)
    if dtype == torch.float32:
        # Both FA3 kernels use 128-wide QK reduction tiles and scale the
        # accumulated scores before softmax. Keep the tail in FP32 as well.
        raw = sum(a @ b for a, b in zip(qr.split(128, -1), kr.split(128, -2))) * scale
    elif dtype == torch.float64:
        raw = (qr * scale) @ kr
    else:
        raw = qr @ (kr * scale)
    raw = raw.reshape(h, nq, nk)
    score = torch.tanh(raw / s["softcap"]) * s["softcap"] if s["softcap"] else raw
    row = torch.arange(nq)[:, None]
    col = torch.arange(nk)[None, :]
    if slopes is not None:
        distance = (row + nk - nq - col).abs().to(dtype)
        score = score - slopes.to(dtype)[:, None, None] * distance[None]
    # Apply the bottom-right window directly. Negative sides are unlimited,
    # and a finite right window can still mask rows when Q is longer than KV.
    left, right = s["window"]
    if s["causal"]:
        right = 0
    center = row + nk - nq
    valid = torch.ones((nq, nk), dtype=torch.bool)
    if left >= 0:
        valid &= col >= center - left
    if right >= 0:
        valid &= col <= center + right
    empty = ~valid.any(-1)
    masked = score.masked_fill(~valid[None], float("-inf"))
    safe = masked.masked_fill(empty[None, :, None], 0)
    return safe, empty, raw


def _attention_parts(q, k, v, s, slopes, drop_mask, low, *, kv_tile=None, append_start=0, cuts=()):
    nq, h, d = q.shape
    nk, hk, _ = k.shape
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[s["dtype"]] if low else torch.float64
    if nq == 0 or nk == 0:
        z = (q.sum() + k.sum() + v.sum()) * 0
        out = torch.zeros((nq, h, d), dtype=dtype) + z
        p = torch.zeros((h, nq, nk), dtype=dtype)
        return (
            out,
            torch.full((h, nq), float("inf"), dtype=torch.float32 if low else torch.float64),
            p,
            p,
        )
    if kv_tile is not None:
        safe, empty, raw = _masked_scores(q, k, s, slopes, torch.float32)
        out = _online_output(safe, v, dtype, kv_tile, append_start, cuts)
        out.masked_fill_(empty[:, None, None], 0)
        # Keep the existing low LSE benchmark and analytic backward
        # probabilities independent of the forward weight rounding.
        if s["return_aux"]:
            safe, empty, _ = _masked_scores(q, k, s, slopes, dtype)
        lse = torch.logsumexp(safe.float(), -1).masked_fill(empty[None], float("inf"))
        if not s["backward"]:
            return out, lse, None, None
        safe, empty, raw = _masked_scores(q, k, s, slopes, torch.float64)
        p = safe.softmax(-1).masked_fill(empty[None, :, None], 0)
        return out, lse, p, raw
    safe, empty, raw = _masked_scores(q, k, s, slopes, dtype)
    p = safe.softmax(-1).masked_fill(empty[None, :, None], 0)
    pd = p if drop_mask is None else p * drop_mask.to(dtype) / (1 - s["dropout_p"])
    values = v.to(dtype).transpose(0, 1).unsqueeze(1)
    out = (pd.reshape(hk, h // hk, nq, nk) @ values).reshape(h, nq, d).transpose(0, 1)
    lse = torch.logsumexp(safe if not low else safe.float(), -1).masked_fill(
        empty[None], float("inf")
    )
    return out, lse, p, raw


def attention(q, k, v, spec, slopes=None, drop_mask=None, low_precision=False):
    return _attention_parts(q, k, v, spec, slopes, drop_mask, low_precision)[:2]


def _explicit_kv_cuts(s, lengths, tile_size, cores, is_950):
    """Model explicit splits when one partition per core fits the FA3 schedule.

    Auto scheduling and oversubscribed launches can assign different boundaries
    per head. Use the device's ordinary serial tile order for those references.
    """
    count = s["num_splits"]
    if count <= 1 or not cores or s["append"] or max(lengths, default=0) < 1024:
        return None
    # ATK requests explicit splits only for paged TND decode without a local window.
    q = s["sq"]
    group = s["heads"] // s["kv_heads"]
    if not 0 < q <= 16 or q * group > 128:
        return None
    tiles = [math.ceil(n / tile_size) for n in lengths]
    heads = min(group, 128 // q // 2 * 2)
    if is_950:
        # fa950_fd::Build / Schedule partitions a nonempty tile grid proportionally.
        if not all(tiles):
            return None
        if q > 1 and heads > 2:
            heads = heads // 2 * 2
        cuts = [
            [t * i // min(t, count) * tile_size for i in range(1, min(t, count))] for t in tiles
        ]
        capacity = min(cores, 32)
    else:
        # 910 fa_split::splitBN2S1GS2 uses fixed-width groups of KV stacks.
        tasks = s["batch"] * s["kv_heads"]
        if tasks > (0.8 if max(lengths) >= cores * 512 else 0.4) * cores:
            return None
        cuts = [
            list(range(step * tile_size, n, step * tile_size)) if step else []
            for n, step in zip(lengths, (math.ceil(t / count) for t in tiles))
        ]
        capacity = min(cores, 25)
    tasks_per_batch = s["kv_heads"] * math.ceil(group / heads)
    segments = sum(len(c) + 1 for n, c in zip(lengths, cuts) if n)
    return cuts if tasks_per_batch * segments <= capacity else None


def _online_output(scores, v, dtype, tile_size, append_start, cuts):
    """Model the online PV accumulation without using measured NPU outputs."""
    heads, nq, nk = scores.shape
    _, hk, dim = v.shape
    scores = scores.unflatten(0, (hk, heads // hk))
    values = v.float().transpose(0, 1).unsqueeze(1)
    if not cuts:
        return (
            _online_pv(scores, values, dtype, tile_size, append_start)
            .reshape(heads, nq, dim)
            .transpose(0, 1)
            .to(dtype)
        )

    # A split starts a fresh running maximum. Combine partial outputs using
    # their FP32 softmax masses before the single final cast.
    peak = scores.amax(-1, keepdim=True)
    numerator = scores.new_zeros((*scores.shape[:-1], dim))
    total = torch.zeros_like(peak)
    for start, end in zip([0, *cuts], [*cuts, nk]):
        part = scores[..., start:end]
        weight = (part - peak).exp().sum(-1, keepdim=True)
        partial = _online_pv(part, values[..., start:end, :], dtype, tile_size, 0)
        numerator += weight * partial
        total += weight
    out = numerator / total.masked_fill(total == 0, 1)
    return out.reshape(heads, nq, dim).transpose(0, 1).to(dtype)


def _online_pv(scores, values, dtype, tile_size, append_start):
    nk = scores.size(-1)
    total = scores.new_zeros((*scores.shape[:-1], 1))
    peak = torch.full_like(total, float("-inf"))
    acc = scores.new_zeros((*scores.shape[:-1], values.size(-1)))
    # 910 issues old and appended KV as separate sequences of tiles.
    # Keep the running softmax state across their boundary.
    starts = [*range(0, append_start, tile_size), *range(append_start, nk, tile_size)]
    for start, end in zip(starts, starts[1:] + [nk]):
        block = scores[..., start:end]
        new_peak = torch.maximum(peak, block.amax(-1, keepdim=True))
        # A window may mask all leading tiles. Avoid -inf - (-inf).
        shift = new_peak.masked_fill(new_peak == -torch.inf, 0)
        rescale = (peak - shift).exp()
        weights = (block - shift).exp()
        # Only PV rounds the weights. The denominator stays in FP32.
        acc = acc * rescale + weights.to(dtype).float() @ values[..., start:end, :]
        total = total * rescale + weights.sum(-1, keepdim=True)
        peak = new_peak
    return acc / total.masked_fill(total == 0, 1)


def _backward(q, k, v, dout, p, raw, s, drop_mask, low, out=None, *, post_scale=False):
    nq, h, d = q.shape
    nk, hk, _ = k.shape
    g = h // hk
    if not nq or not nk:
        return tuple(torch.zeros_like(x) for x in (q, k, v))
    accum = torch.float32 if low else torch.float64
    input_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[s["dtype"]]
    qh, kh, vh, dh = [x.to(accum).transpose(0, 1) for x in (q, k, v, dout)]
    prob = p.to(input_dtype).to(accum) if low else p.to(accum)
    dp = (dh.reshape(hk, g, nq, d) @ vh.unsqueeze(1).transpose(-2, -1)).reshape(h, nq, nk)
    if drop_mask is None:
        pd = prob
        dp_drop = dp
    else:
        mask = drop_mask.to(accum)
        pd = prob * mask / (1 - s["dropout_p"])
        if low:
            pd = pd.to(input_dtype).to(accum)
        dp_drop = dp * mask / (1 - s["dropout_p"])
    dv = (pd.reshape(hk, g, nq, nk).transpose(-2, -1) @ dh.reshape(hk, g, nq, d)).sum(1)
    # The kernel rescale term reads the quantized saved output, not exact P·dP.
    if low and out is not None:
        delta = (dh * out.to(input_dtype).to(accum).transpose(0, 1)).sum(-1, keepdim=True)
    else:
        delta = (dp_drop * prob).sum(-1, keepdim=True)
    ds = prob * (dp_drop - delta)
    if s["softcap"]:
        ds = ds * (1 - torch.tanh(raw.to(accum) / s["softcap"]).square())
    scale = d**-0.5 if s["softmax_scale"] is None else s["softmax_scale"]
    # On 950, round dS before the FP32 matmuls and scale after GQA reduction.
    if not post_scale:
        ds = ds * scale
    if low:
        ds = ds.to(input_dtype).to(accum)
    ds = ds.reshape(hk, g, nq, nk)
    dq = (ds @ kh.unsqueeze(1)).reshape(h, nq, d)
    dk = (ds.transpose(-2, -1) @ qh.reshape(hk, g, nq, d)).sum(1)
    if post_scale:
        dq = dq * scale
        dk = dk * scale
    return tuple(x.transpose(0, 1) for x in (dq, dk, dv))


def gather(cache, table, batch, length, page_size):
    if length == 0:
        return cache.new_empty((0, cache.shape[-2], cache.shape[-1]))
    blocks = (length + page_size - 1) // page_size
    return cache[table[batch, :blocks].long()].reshape(-1, *cache.shape[-2:])[:length]


def expected_cache(context):
    s = context["spec"]
    k, v = (context[name].clone() for name in ("k", "v"))
    if s["append"]:
        for b, old in enumerate(s["old_lengths"]):
            for cache, new in ((k, context["k_new"]), (v, context["v_new"])):
                if s["paged"]:
                    for t in range(s["new_length"]):
                        page, offset = divmod(old + t, s["page_size"])
                        cache[context["block_table"][b, page], offset] = new[b, t]
                else:
                    cache[b, old : old + s["new_length"]] = new[b]
    return k, v


def _combine_reference(context, low_precision):
    spec = context["spec"]
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[spec["dtype"]]
    work = torch.float32 if low_precision else torch.float64
    partial = context["out_partial"].to(work)
    lse = context["lse_partial"].to(work)
    merged = torch.logsumexp(lse, dim=0)
    weight = torch.exp(lse - merged.unsqueeze(0))
    while weight.ndim < partial.ndim:
        weight = weight.unsqueeze(-1)
    out = (weight * partial).sum(dim=0)
    return {"out": out.to(dtype) if low_precision else out, "lse": merged}


def compute_reference(context, low_precision=False):
    s = context["spec"]
    if s["api"] == "combine":
        return _combine_reference(context, low_precision)
    out_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[s["dtype"]]
    if s["dropout_p"] and "drop_mask" not in context:
        raise ValueError("Dropout golden requires the mask returned by the target call")
    k, v = expected_cache(context) if s["api"] == "kvcache" else (context["k"], context["v"])
    leaves = [context["q"].double(), k.double(), v.double()]
    gradients = [torch.zeros_like(x) for x in leaves] if s["backward"] else None
    outputs = []
    lses = []
    # The NPU runner records both architectures explicitly. Older input
    # archives without a device tag retain their original CPU reference.
    is_950 = context.get("fa3_950")
    # FA3 uses 128-key tiles on 950 and 512-key stacks on 910.
    online = low_precision and is_950 is not None and context.get("drop_mask") is None
    kv_tile = (128 if is_950 else 512) if online else None
    lengths = effective_k_lengths(s)
    cuts = (
        _explicit_kv_cuts(s, lengths, kv_tile, context.get("cube_cores"), is_950)
        if online
        else None
    )
    qi = ki = 0
    for b, (allocated_q, allocated_k) in enumerate(zip(s["q_lengths"], lengths)):
        nq = allocated_q if s.get("seqused_q") is None else s["seqused_q"][b]
        nk = allocated_k if s.get("seqused_k") is None else s["seqused_k"][b]
        if s["api"] == "varlen":
            qb = leaves[0][qi : qi + nq]
            if s["paged"]:
                kb, vb = [
                    gather(x, context["block_table"], b, nk, s["page_size"]) for x in leaves[1:]
                ]
            else:
                kb, vb = [x[ki : ki + nk] for x in leaves[1:]]
        else:
            qb = leaves[0][b]
            if s["paged"]:
                kb, vb = [
                    gather(x, context["block_table"], b, nk, s["page_size"]) for x in leaves[1:]
                ]
            else:
                kb, vb = [x[b, :nk] for x in leaves[1:]]
        slopes = context["alibi"]
        if slopes is not None and slopes.ndim == 2:
            slopes = slopes[b]
        mask = context.get("drop_mask")
        if mask is not None:
            mask = mask[b, :, :nq, :nk]
        out, lse, p, raw = _attention_parts(
            qb,
            kb,
            vb,
            s,
            slopes,
            mask,
            low_precision,
            kv_tile=kv_tile,
            append_start=s["old_lengths"][b] if s["append"] else 0,
            cuts=cuts[b] if cuts else (),
        )
        if s["api"] == "varlen" and nq < allocated_q:
            out = torch.cat((out, out.new_zeros((allocated_q - nq, *out.shape[1:]))))
            lse = torch.cat(
                (lse, lse.new_full((lse.shape[0], allocated_q - nq), float("inf"))), dim=1
            )
        outputs.append(out)
        lses.append(lse)
        if s["backward"]:
            # Use the same rounded forward output for the backward delta.
            out_delta = out
            if low_precision and not online:
                out_delta, _, p, raw = _attention_parts(qb, kb, vb, s, slopes, mask, False)
            do = context["dout"][qi : qi + nq] if s["api"] == "varlen" else context["dout"][b]
            dq, dk, dv = _backward(
                qb,
                kb,
                vb,
                do,
                p,
                raw,
                s,
                mask,
                low_precision,
                out_delta[:nq],
                post_scale=online and is_950,
            )
            if s["api"] == "varlen":
                gradients[0][qi : qi + nq] = dq
                gradients[1][ki : ki + nk] = dk
                gradients[2][ki : ki + nk] = dv
            else:
                gradients[0][b] = dq
                gradients[1][b, :nk] = dk
                gradients[2][b, :nk] = dv
        qi += allocated_q
        ki += allocated_k
    out = torch.cat(outputs) if s["api"] == "varlen" else torch.stack(outputs)
    result = {"out": out.to(out_dtype) if low_precision else out}
    if s["return_aux"]:
        result["lse"] = torch.cat(lses, dim=1) if s["api"] == "varlen" else torch.stack(lses)
    if gradients is not None:
        result.update(
            {
                n: x.to(out_dtype) if low_precision else x
                for n, x in zip(("dq", "dk", "dv"), gradients)
            }
        )
    if s["api"] == "kvcache":
        result.update(k_cache=k, v_cache=v)
    return result
