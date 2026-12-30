"""Attention on Ampere (A100, sm_80): FlashAttention-2 for the calls with equal query / key / value widths, and a Triton kernel for the
calls FA2 cannot take, where the value is wider than the query and key: LoFaR's far pass (64-dim compact keys, values of the full head).
Same contract as kernels.attn (q (B, Sq, H, d), k (B, Sk, Hk, d), v (B, Sk, Hk, dv) bf16 -> o (B, Sq, H, dv) bf16, lse (B, H, Sq) float32,
causal bottom-right aligned, seqused_k: keys used per batch element, window (left, right), softcap).  Not here: split control and the
unmerged splits (FA3 only)."""
import os

import torch
import triton
import triton.language as tl

_FA2 = {}
# Prefill calls FA2 cannot take as they are: the far pass with key counts runs as FA2 on zero-padded q, k, at both value widths
# (LOFAR_FA2_PAD_MAX=128: width 256 in the Triton kernel, LOFAR_FA2_PAD_FAR=0: the kernel for every far prefill).  DPE's per-head pass
# runs as FA2 with the values repeated per query head.  Decode calls of these kinds always take the kernel (they read the narrow keys).
PAD_FAR = os.environ.get("LOFAR_FA2_PAD_FAR", "auto") != "0"
PAD_MAX = int(os.environ.get("LOFAR_FA2_PAD_MAX", "256"))          # widest values whose far prefill is padded
FAR_KERNEL = os.environ.get("LOFAR_FA2_FAR_KERNEL", "1") != "0"     # the far prefill without key counts in far_prefill; 0: padded FA2


def _fa2():
    if not _FA2:
        import flash_attn
        from flash_attn import flash_attn_func, flash_attn_with_kvcache
        _FA2.update(func=flash_attn_func, kvcache=flash_attn_with_kvcache, version=flash_attn.__version__)
    return _FA2


@triton.jit
def _tri_kernel(Q, K, V, O, LSE, N, SB, SD, scale, cap, tau_inv,
                sq_b, sq_m, sq_h, sk_b, sk_n, sk_h, sv_b, sv_n, sv_h, so_b, so_m, so_h, sl_b, sl_h, ss_b, ss_h,
                Sq, G, VG, CHUNK, NSPLIT, so_s, sl_s, WIN,
                CAUSAL: tl.constexpr, HAS_CAP: tl.constexpr, HAS_SINK: tl.constexpr, HAS_WIN: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr):
    """One program: BM packed rows of one (batch, key head) over the keys of one split [s CHUNK, (s + 1) CHUNK).  A packed row r is query
    row r // G of query head hk G + r % G; its value head is (hk G) // VG (G = VG: GQA; G = 1: per-query-head keys, v_head_div = VG).
    Raw scores q . k, then the sink-scale ramp (s -> s - d g(s) with b, d per (head, row), on the raw scores as FA3's SinkScale), then the
    softmax scale and the soft cap.  NSPLIT > 1: float32 partials at O + s so_s, LSE + s sl_s."""
    pid_m, hk, bs = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, sp = bs // NSPLIT, bs % NSPLIT
    n = tl.load(N + b)
    O += sp * so_s
    LSE += sp * sl_s
    r = pid_m * BM + tl.arange(0, BM)
    row, hq = r // G, hk * G + r % G
    hv = (hk * G) // VG
    live = row < Sq
    dk, dv = tl.arange(0, DK), tl.arange(0, DV)
    q = tl.load(Q + b * sq_b + row[:, None] * sq_m + hq[:, None] * sq_h + dk[None, :], mask=live[:, None], other=0.0)
    if HAS_SINK:
        sb = tl.load(SB + b * ss_b + hq * ss_h + row, mask=live, other=0.0)
        sd = tl.load(SD + b * ss_b + hq * ss_h + row, mask=live, other=0.0)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DV), tl.float32)
    top = row + n - Sq                                   # the last key a row sees (bottom-right causal)
    lo = sp * CHUNK
    hi = tl.minimum(n, lo + CHUNK)
    if CAUSAL:
        hi = tl.minimum(hi, tl.max(tl.where(live, top, 0)) + 1)
    if HAS_WIN:
        lo = tl.maximum(lo, (tl.min(tl.where(live, top, n)) - WIN) // BN * BN)
    for j0 in range(lo, hi, BN):
        j = j0 + tl.arange(0, BN)
        kj = tl.load(K + b * sk_b + j[:, None] * sk_n + hk * sk_h + dk[None, :], mask=(j < n)[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kj))
        if HAS_SINK:
            g = tl.where(tau_inv > 0, tl.minimum(tl.maximum((sb[:, None] - s) * tau_inv + 0.5, 0.0), 1.0), tl.where(s < sb[:, None], 1.0, 0.0))
            s = s - sd[:, None] * g
        s = s * scale
        if HAS_CAP:
            s = cap * (2.0 / (1.0 + tl.exp(-2.0 * s / cap)) - 1.0)          # cap tanh(s / cap)
        ok = (j < n)[None, :] & live[:, None]
        if CAUSAL:
            ok = ok & (j[None, :] <= top[:, None])
        if HAS_WIN:
            ok = ok & (j[None, :] >= top[:, None] - WIN)
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        vj = tl.load(V + b * sv_b + j[:, None] * sv_n + hv * sv_h + dv[None, :], mask=(j < n)[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vj.dtype), vj)
        m_i = m_new
    has = l_i > 0
    o = tl.where(has[:, None], acc / tl.where(has, l_i, 1.0)[:, None], 0.0)
    tl.store(O + b * so_b + row[:, None] * so_m + hq[:, None] * so_h + dv[None, :], o.to(O.dtype.element_ty), mask=live[:, None])
    lse = tl.where(has, m_i + tl.log(tl.where(has, l_i, 1.0)), float("-inf"))
    tl.store(LSE + b * sl_b + hq * sl_h + row, lse, mask=live)


@triton.jit
def _merge_kernel(OP, LP, O, LSE, S, Sq, H, so_s, so_b, so_m, so_h, sl_s, sl_b, sl_h, sO_b, sO_m, sO_h, sL_b, sL_h, DV: tl.constexpr):
    """Merge the split partials of one (batch, row, head): o = sum_s w_s o_s / sum_s w_s, w_s = exp(lse_s - max), lse = max + log sum w."""
    pid = tl.program_id(0)
    h, r, b = pid % H, (pid // H) % Sq, pid // (H * Sq)
    dv = tl.arange(0, DV)
    m = float("-inf")
    for s_ in range(0, S):
        m = tl.maximum(m, tl.load(LP + s_ * sl_s + b * sl_b + h * sl_h + r))
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    tot = 0.0
    acc = tl.zeros((DV,), tl.float32)
    for s_ in range(0, S):
        w = tl.exp(tl.load(LP + s_ * sl_s + b * sl_b + h * sl_h + r) - m_safe)
        tot += w
        acc += w * tl.load(OP + s_ * so_s + b * so_b + r * so_m + h * so_h + dv)
    o = tl.where(tot > 0, acc / tl.where(tot > 0, tot, 1.0), 0.0)
    tl.store(O + b * sO_b + r * sO_m + h * sO_h + dv, o.to(O.dtype.element_ty))
    tl.store(LSE + b * sL_b + h * sL_h + r, tl.where(tot > 0, m_safe + tl.log(tl.where(tot > 0, tot, 1.0)), float("-inf")))


@triton.jit
def _far_prefill_kernel(Q, K, V, O, LSE, qk_scale, cap, sq_b, sq_m, sq_h, sk_b, sk_n, sk_h, sv_b, sv_n, sv_h, so_b, so_m, so_h, sl_b, sl_h,
                        Sq, Sk, G, CAUSAL: tl.constexpr, HAS_CAP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr):
    """Prefill with narrow keys and wide values (LoFaR's far pass): one program per (BM query rows, query head); full key blocks without
    a mask, then the diagonal blocks with it; exp2 with the scale (times log2 e) folded into the scores (a soft cap: cap tanh(s / cap) on
    the natural-unit score, then times log2 e)."""
    pid_m, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    hk = h // G
    m0 = pid_m * BM
    rows = m0 + tl.arange(0, BM)
    dk, dv = tl.arange(0, DK), tl.arange(0, DV)
    q = tl.load(Q + b * sq_b + rows[:, None] * sq_m + h * sq_h + dk[None, :], mask=(rows < Sq)[:, None], other=0.0)
    off = Sk - Sq                                        # bottom-right causal: row i sees keys j <= i + off
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DV), tl.float32)
    Kb = K + b * sk_b + hk * sk_h
    Vb = V + b * sv_b + hk * sv_h
    if CAUSAL:
        full = tl.maximum(0, (m0 + off + 1) // BN * BN)     # keys every row of the block sees
        end = tl.minimum(Sk, m0 + BM + off)
    else:
        full = Sk // BN * BN
        end = Sk
    for j0 in range(0, full, BN):                        # no mask
        j = j0 + tl.arange(0, BN)
        kj = tl.load(Kb + j[:, None] * sk_n + dk[None, :])
        s = tl.dot(q, tl.trans(kj)) * qk_scale
        if HAS_CAP:
            s = cap * 1.4426950408889634 * (2.0 / (1.0 + tl.exp(-2.0 * s * 0.6931471805599453 / cap)) - 1.0)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        vj = tl.load(Vb + j[:, None] * sv_n + dv[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(vj.dtype), vj)
        m_i = m_new
    for j0 in range(full, end, BN):                      # the diagonal (and the ragged end)
        j = j0 + tl.arange(0, BN)
        kj = tl.load(Kb + j[:, None] * sk_n + dk[None, :], mask=(j < Sk)[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kj)) * qk_scale
        if HAS_CAP:
            s = cap * 1.4426950408889634 * (2.0 / (1.0 + tl.exp(-2.0 * s * 0.6931471805599453 / cap)) - 1.0)
        ok = (j < Sk)[None, :]
        if CAUSAL:
            ok = ok & (j[None, :] <= rows[:, None] + off)
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        vj = tl.load(Vb + j[:, None] * sv_n + dv[None, :], mask=(j < Sk)[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vj.dtype), vj)
        m_i = m_new
    has = l_i > 0
    o = tl.where(has[:, None], acc / tl.where(has, l_i, 1.0)[:, None], 0.0)
    tl.store(O + b * so_b + rows[:, None] * so_m + h * so_h + dv[None, :], o.to(O.dtype.element_ty), mask=(rows < Sq)[:, None])
    lse = tl.where(has, (m_i + tl.math.log2(tl.where(has, l_i, 1.0))) * 0.6931471805599453, float("-inf"))
    tl.store(LSE + b * sl_b + h * sl_h + rows, lse, mask=rows < Sq)


def far_prefill(q, k, v, scale, causal, out=None, tune=None, softcap=0.0):
    """Narrow-key, wide-value prefill without key counts, window or sink (the far pass of a LoFaR prefill chunk).  Tile sizes tuned on
    A100."""
    B, Sq, H, DK = q.shape
    Sk, Hk, DV = k.shape[1], k.shape[2], v.shape[-1]
    t = tune or {}
    BM, BN = t.get("bm", 128 if DV <= 128 else 64), t.get("bn", 128 if DV <= 128 else 64)
    o = out if out is not None else torch.empty(B, Sq, H, DV, device=q.device, dtype=q.dtype)
    lse = torch.empty(B, H, Sq, device=q.device, dtype=torch.float32)
    _far_prefill_kernel[(triton.cdiv(Sq, BM), H, B)](q, k, v, o, lse, float(scale) * 1.4426950408889634, float(softcap or 1.0),
                                                     q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                                                     v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
                                                     lse.stride(0), lse.stride(1), Sq, Sk, H // Hk, CAUSAL=bool(causal), HAS_CAP=bool(softcap), BM=BM, BN=BN,
                                                     DK=DK, DV=DV, num_warps=t.get("warps", 8 if DV <= 128 else 4),
                                                     num_stages=t.get("stages", 4 if DV <= 128 else 2))
    return o, lse


def tri(q, k, v, scale, causal, seqused_k=None, out=None, softcap=0.0, window=None, sink=None, splits=None, tune=None):
    """The attention calls FA2 cannot take: value width != key width (LoFaR's far pass), keys per query head with values per key head
    (k.shape[2] == q.shape[2] > v.shape[2]: DPE's per-head pass), the sink-scale ramp (sink = (b, d, tau) as kernels.attn takes it).  GQA
    packed; float32 online softmax.  Few rows (decode): the keys split over enough programs to fill the GPU, the partials merged (the
    split count depends on the shapes only, so a captured graph stays valid)."""
    B, Sq, H, DK = q.shape
    Sk, Hk, Hv, DV = k.shape[1], k.shape[2], v.shape[2], v.shape[-1]
    G, VG = H // Hk, H // Hv
    assert G == VG or G == 1, (H, Hk, Hv)
    n = seqused_k if seqused_k is not None else torch.full((B,), Sk, device=q.device, dtype=torch.int32)
    t = tune or {}
    rows = Sq * G
    if rows >= 64:                                      # prefill: compute-bound tiles (tuned on A100)
        BM = t.get("bm", 128 if DV <= 128 else 64)
        BN, warps, stages = t.get("bn", 128 if DV <= 128 else 64), t.get("warps", 8 if DV <= 128 else 4), t.get("stages", 2)
    else:                                               # decode: bandwidth-bound, split keys (tuned on A100 at 128k)
        BM = 16
        BN = t.get("bn", 128 if DV <= 128 and Hk < 32 else 64)
        warps, stages = t.get("warps", 4), t.get("stages", 3)
    mblocks = triton.cdiv(rows, BM)
    if splits is None:
        if rows >= 64:
            splits = 1
        else:
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            splits = max(1, min(triton.cdiv(t.get("fill", 2 if Hk < 32 else 8) * sms, mblocks * Hk * B), triton.cdiv(Sk, 4 * BN)))
    chunk = triton.cdiv(triton.cdiv(Sk, splits), BN) * BN
    splits = triton.cdiv(Sk, chunk)
    if sink is not None:
        sb, sd, tau = sink
        sb, sd = sb.float().contiguous(), sd.float().contiguous()               # (B, H, Sq)
        tau_inv = 1.0 / float(tau) if tau and float(tau) > 0 else 0.0
    else:
        sb = sd = torch.empty(1, 1, 1, device=q.device, dtype=torch.float32)
        tau_inv = 0.0
    win = window[0] if window is not None and window[0] >= 0 else -1
    kw = dict(CAUSAL=bool(causal) or win >= 0, HAS_CAP=bool(softcap), HAS_SINK=sink is not None, HAS_WIN=win >= 0, BM=BM, BN=BN, DK=DK, DV=DV,
              num_warps=warps, num_stages=stages)
    args = (q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2))
    sargs = (sb.stride(0), sb.stride(1))
    if splits == 1:
        o = out if out is not None else torch.empty(B, Sq, H, DV, device=q.device, dtype=q.dtype)
        lse = torch.empty(B, H, Sq, device=q.device, dtype=torch.float32)
        _tri_kernel[(mblocks, Hk, B)](q, k, v, o, lse, n, sb, sd, float(scale), float(softcap or 1.0), tau_inv, *args,
                                      o.stride(0), o.stride(1), o.stride(2), lse.stride(0), lse.stride(1), *sargs, Sq, G, VG, chunk, 1, 0, 0, win, **kw)
        return o, lse
    op = torch.empty(splits, B, Sq, H, DV, device=q.device, dtype=torch.float32)
    lp = torch.empty(splits, B, H, Sq, device=q.device, dtype=torch.float32)
    _tri_kernel[(mblocks, Hk, B * splits)](q, k, v, op, lp, n, sb, sd, float(scale), float(softcap or 1.0), tau_inv, *args,
                                            op.stride(1), op.stride(2), op.stride(3), lp.stride(1), lp.stride(2), *sargs, Sq, G, VG, chunk, splits,
                                            op.stride(0), lp.stride(0), win, **kw)
    o = out if out is not None else torch.empty(B, Sq, H, DV, device=q.device, dtype=q.dtype)
    lse = torch.empty(B, H, Sq, device=q.device, dtype=torch.float32)
    _merge_kernel[(B * Sq * H,)](op, lp, o, lse, splits, Sq, H, op.stride(0), op.stride(1), op.stride(2), op.stride(3), lp.stride(0), lp.stride(1),
                                 lp.stride(2), o.stride(0), o.stride(1), o.stride(2), lse.stride(0), lse.stride(1), DV=DV, num_warps=1)
    return o, lse


wide_v = tri                                            # alias of tri


def _pad(x, w):
    """x (..., dk) zero-padded to width w: the extra dims add nothing to q . k."""
    return torch.nn.functional.pad(x, (0, w - x.shape[-1]))


def attn(q, k, v, scale, causal=False, window=None, seqused_k=None, out=None, v_head_div=1, sink=None, splits=0, pack=None, softcap=0.0):
    """kernels.attn on Ampere.  FA2 for the plain calls; the Triton kernel for wide values, per-head key layouts and the sink-scale ramp
    (the far pass of a prefill with plain scoring goes to FA2 on zero-padded q and k when PAD_FAR, which is faster than the kernel there)."""
    f = _fa2()
    special = sink is not None or v_head_div != 1 or v.shape[-1] != q.shape[-1]
    if special:
        if v_head_div != 1 and k.shape[2] != q.shape[2]:                   # per-head layouts: one key head per query head
            raise NotImplementedError(f"v_head_div {v_head_div} with {k.shape[2]} key heads for {q.shape[2]} query heads")
        many = q.shape[1] * (q.shape[2] // k.shape[2]) >= 64 and (window is None or window[0] < 0)
        if sink is None and many and v_head_div != 1 and v.shape[-1] == q.shape[-1]:
            v = v.repeat_interleave(v_head_div, dim=2)                      # per-head prefill: FA2 with the values per query head
        elif sink is None and many and v_head_div == 1 and seqused_k is None and FAR_KERNEL:
            return far_prefill(q, k, v, scale, causal, out, softcap=softcap)   # far prefill: the narrow-key kernel
        elif PAD_FAR and sink is None and many and v_head_div == 1 and v.shape[-1] <= PAD_MAX:
            q, k = _pad(q, v.shape[-1]), _pad(k, v.shape[-1])            # far prefill with key counts: FA2 on zero-padded q, k
        else:
            return tri(q, k, v, scale, causal, seqused_k, out, softcap, window, sink)
    ws = tuple(window) if window is not None else (-1, -1)
    if seqused_k is None:
        o, lse, _ = f["func"](q, k, v, softmax_scale=scale, causal=causal, window_size=ws, softcap=float(softcap or 0.0), return_attn_probs=True)
    else:
        o, lse = f["kvcache"](q, k, v, cache_seqlens=seqused_k, softmax_scale=scale, causal=causal, window_size=ws, softcap=float(softcap or 0.0),
                              return_softmax_lse=True, num_splits=splits or 0)
    lse = lse.masked_fill(lse == float("inf"), float("-inf"))           # FA2 marks a row without keys +inf; the engine merges on -inf
    if out is not None:
        out.copy_(o)
        o = out
    return o, lse
