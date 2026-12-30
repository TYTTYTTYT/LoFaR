"""attn() in PyTorch: the fallback where the FlashAttention-3 library is not built or the GPU is not Hopper.  Same contract as
lofar.kernels.attn (docs/KERNELS.md Section 2), checked by tests/test_attn_ref.py with LOFAR_KERNELS=torch.

  - many query rows (prefill): FlexAttention, compiled; the mask (causal and window aligned bottom-right to the keys each batch element
    uses) as a block mask, the sink modifier as a score_mod in scaled units;
  - a few query rows (decode): plain tensor products in float32 over chunks of keys, merged by their log-sum-exp.
splits and pack are FlashAttention's work partitioning: they do not change the result and are ignored here."""
import functools

import torch

BF = torch.bfloat16
FLEX_MIN_ROWS = 128            # query rows from which FlexAttention is used
KEY_CHUNK = 32768              # keys per chunk of the small-row path


@functools.lru_cache(maxsize=1)
def _flex():
    """The compiled FlexAttention.  The engine calls it with a handful of shapes (batch 1 or several, head dims 128 and 64 / 128, GQA or
    not, with or without the sink modifier), each a compilation of its own, so the recompile limit is raised; past it torch would run
    FlexAttention uncompiled, which materializes every score, so hitting it raises instead."""
    import torch._dynamo
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    cfg = torch._dynamo.config
    cfg.recompile_limit = max(cfg.recompile_limit, 64)
    cfg.accumulated_recompile_limit = max(cfg.accumulated_recompile_limit, 512)
    cfg.fail_on_recompile_limit_hit = True
    return torch.compile(flex_attention, dynamic=True), create_block_mask


def attn(q, k, v, scale, causal=False, window=None, seqused_k=None, out=None, v_head_div=1, sink=None, splits=0, pack=None, softcap=0.0):
    if softcap:
        raise NotImplementedError("the PyTorch attention fallback has no soft cap (Gemma 2 needs the FlashAttention-3 build)")
    B, Sq, H, _ = q.shape
    if v_head_div > 1:                         # values per key head, as FlashAttention reads them
        v = v.repeat_interleave(v_head_div, dim=2)
    o, lse = (_flex_attn if Sq >= FLEX_MIN_ROWS else _small)(q, k, v, scale, causal, window, seqused_k, sink)
    if out is not None:
        out.copy_(o)
        o = out
    return o, lse


def _flex_attn(q, k, v, scale, causal, window, seqused_k, sink):
    """The mask and the sink modifier read their parameters from tensors only: closures over Python numbers would make torch.compile
    build a new kernel for every new value (it stops at 8 and runs FlexAttention uncompiled, with bf16 scores)."""
    flex, create_block_mask = _flex()
    B, Sq, H, _ = q.shape
    Sk, Hk = k.shape[1], k.shape[2]
    dev = q.device
    n = seqused_k if seqused_k is not None else torch.full((B,), Sk, device=dev, dtype=torch.int32)
    wl, wr = window if window is not None else (-1, -1)
    prm = torch.tensor([Sq, int(bool(causal)), wl, wr], device=dev, dtype=torch.int32)

    def mask_mod(b, h, i, j):
        top = i + n[b] - prm[0]                # the last key row i sees
        m = j < n[b]
        m = m & ((prm[1] == 0) | (j <= top))
        m = m & ((prm[2] < 0) | (j >= top - prm[2]))
        m = m & ((prm[3] < 0) | (j <= top + prm[3]))
        return m

    bm = create_block_mask(mask_mod, B, None, Sq, Sk, device=dev, _compile=True)
    score_mod = None
    if sink is not None:                       # s - delta g(s) on raw scores = the same in scaled units with b, delta, tau scaled
        sb, sd, tau = sink
        bs, ds = (sb.float() * scale).contiguous(), (sd.float() * scale).contiguous()
        ts = torch.tensor(float(tau) * scale, device=dev, dtype=torch.float32)

        def score_mod(s, b, h, i, j):
            th = bs[b, h, i]
            ramp = (((th - s) / torch.where(ts > 0, ts, 1.0)) + 0.5).clamp(0, 1)
            g = torch.where(ts > 0, ramp, (s < th).to(s.dtype))
            return s - ds[b, h, i] * g

    o, lse = flex(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), score_mod=score_mod, block_mask=bm, scale=scale,
                  enable_gqa=Hk != H, return_lse=True)
    return o.transpose(1, 2).contiguous(), lse.float()


def _small(q, k, v, scale, causal, window, seqused_k, sink):
    """Per batch element, query heads grouped by key head, keys in chunks; float32 throughout, merged by log-sum-exp."""
    B, Sq, H, d = q.shape
    Sk, Hk, dv = k.shape[1], k.shape[2], v.shape[3]
    rep = H // Hk
    wl, wr = window if window is not None else (-1, -1)
    used = seqused_k.tolist() if seqused_k is not None else [Sk] * B
    o_all = torch.empty(B, Sq, H, dv, device=q.device, dtype=BF)
    lse_all = torch.empty(B, H, Sq, device=q.device, dtype=torch.float32)
    i = torch.arange(Sq, device=q.device).repeat(rep)                         # query row of each grouped row (r * Sq + i)
    for b in range(B):
        n = used[b]
        qg = q[b].float().view(Sq, Hk, rep, d).permute(1, 2, 0, 3).reshape(Hk, rep * Sq, d)
        if sink is not None:
            th = sink[0][b].view(Hk, rep * Sq, 1).float()
            dl = sink[1][b].view(Hk, rep * Sq, 1).float()
        top = (i + n - Sq)[None, :, None]
        lse = torch.full((Hk, rep * Sq), float("-inf"), device=q.device)
        acc = torch.zeros(Hk, rep * Sq, dv, device=q.device)
        for c0 in range(0, n, KEY_CHUNK):
            c1 = min(c0 + KEY_CHUNK, n)
            kc = k[b, c0:c1].float().permute(1, 2, 0)                          # (Hk, d, C)
            s = torch.bmm(qg, kc)                                               # raw scores
            if sink is not None:
                tau = sink[2]
                g = ((th - s) / tau + 0.5).clamp(0, 1) if tau > 0 else (s < th).float()
                s = s - dl * g
            s = s * scale
            j = torch.arange(c0, c1, device=q.device)[None, None, :]
            m = torch.zeros_like(s, dtype=torch.bool)
            if causal:
                m |= j > top
            if wl >= 0:
                m |= j < top - wl
            if wr >= 0:
                m |= j > top + wr
            s = s.masked_fill(m, float("-inf"))
            lc = torch.logsumexp(s, -1)
            new = torch.logaddexp(lse, lc)
            p = torch.exp(s - torch.where(torch.isfinite(new), new, 0)[..., None])
            p = torch.nan_to_num(p, nan=0.0)
            vc = v[b, c0:c1].float().permute(1, 0, 2)                           # (Hk, C, dv)
            keep = torch.where(torch.isfinite(new), torch.exp(lse - new), torch.zeros_like(new))
            acc = acc * keep[..., None] + torch.bmm(p, vc)
            lse = new
        o_all[b] = acc.view(Hk, rep, Sq, dv).permute(2, 0, 1, 3).reshape(Sq, H, dv).to(BF)
        lse_all[b] = lse.view(Hk, rep, Sq).reshape(H, Sq)
    return o_all, lse_all
