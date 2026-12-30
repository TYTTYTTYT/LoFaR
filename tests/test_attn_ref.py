"""attn() against a plain PyTorch implementation of its contract (docs/KERNELS.md Section 2): causal masks aligned bottom-right,
windows, keys used per batch element, GQA, keys per query head (v_head_div), head dim 64 for q and k with 128 for v, the sink-scale
score modifier (hard and ramp), and lse.  Shapes are chosen across tile edges (lengths that are not multiples of the tiles, key counts
below one tile), and decode rows run with every split and packing setting the engine uses.

The reference is computed in float64 ("exact").  The same formula computed in bf16 the way PyTorch would (bf16 scores, bf16
probabilities into the value product) gives the error that bf16 itself costs; as in FlashAttention's own tests, the kernel passes when
  max |o - o_exact|   <= 2 * max |o_bf16 - o_exact| + half a bf16 step at the largest output (the rounding of the output itself)
  max |lse - lse_exact| <= LSE_TOL   (the kernel scores in float32, so its lse is close to exact; the engine merges passes by lse)
Rows with no key are not part of the contract and are not tested.  Any new attention backend (FlashAttention-4) must pass this unchanged.
  PYTHONPATH=. python tests/test_attn_ref.py [--only substring]"""
import argparse
import math

import torch

from lofar.kernels import attn

BF, F64, dev = torch.bfloat16, torch.float64, "cuda"
LSE_TOL = 1e-4


def reference(q, k, v, scale, causal=False, window=None, seqused_k=None, v_head_div=1, sink=None, dtype=F64):
    """o (B, Sq, H, dv) and lse (B, H, Sq) in float32, computed in `dtype` (float64: exact; bf16: as PyTorch in bf16)."""
    B, Sq, H, _ = q.shape
    Sk, Hk, Hv = k.shape[1], k.shape[2], v.shape[2]
    kh = torch.arange(H, device=q.device) // (H // Hk)          # the key head of each query head
    vh = kh // v_head_div                                         # and its value head
    assert int(vh.max()) < Hv
    outs, lses = [], []
    for b in range(B):
        n = int(seqused_k[b]) if seqused_k is not None else Sk
        qb = q[b].to(dtype).transpose(0, 1)                       # (H, Sq, d)
        kb = k[b, :n][:, kh].to(dtype).transpose(0, 1)            # (H, n, d)
        vb = v[b, :n][:, vh].to(dtype).transpose(0, 1)            # (H, n, dv)
        s = (qb @ kb.transpose(1, 2)).to(F64)                     # raw scores q.k; bf16: rounded as a bf16 product would be
        if sink is not None:
            sb, sd, tau = sink
            th, dl = sb[b].to(F64)[:, :, None], sd[b].to(F64)[:, :, None]
            g = ((th - s) / tau + 0.5).clamp(0, 1) if tau > 0 else (s < th).to(F64)
            s = s - dl * g
        s = s * scale
        i = torch.arange(Sq, device=q.device)[:, None]
        j = torch.arange(n, device=q.device)[None]
        top = i + n - Sq                                          # bottom-right alignment
        mask = torch.zeros(Sq, n, dtype=torch.bool, device=q.device)
        if causal:
            mask |= j > top
        if window is not None:
            left, right = window
            if left >= 0:
                mask |= j < top - left
            if right >= 0:
                mask |= j > top + right
        assert not mask.all(-1).any(), "a row without keys"
        s = s.masked_fill(mask, float("-inf"))
        lses.append(torch.logsumexp(s, -1).float())
        p = torch.softmax(s, -1).to(dtype)
        outs.append((p @ vb).float().transpose(0, 1))
    return torch.stack(outs), torch.stack(lses)


def rnd(*shape, dtype=BF):
    return torch.randn(*shape, device=dev, dtype=torch.float32).to(dtype)


def plant(q, k, used=None, causal=False, window=None, n_hot=6, gain=0.5):
    """Peaked attention without a single winner: per batch element, a few keys copy (times `gain`) a query that can see them, in every
    key head from a query head that reads it; half of them sit on the edges of what that query sees (its last key, and its first under
    a window), where off-by-one masks and key counts go wrong.  gain 0.5 gives each copy a few hundred times the weight of a background
    key, so a wrong mask, key count or head mapping moves the output, and the background keys still count."""
    B, Sq, H = q.shape[:3]
    Hk = k.shape[2]
    rep = H // Hk                                                 # query heads per key head; key head h is read by h * rep ...
    for b in range(B):
        n = int(used[b]) if used is not None else k.shape[1]
        for t in range(n_hot):
            i = int(torch.randint(0, Sq, (1,)))
            top = i + n - Sq                                      # the last key row i sees (bottom-right alignment)
            lo, hi = 0, n - 1
            if causal:
                hi = min(hi, top)
            if window is not None:
                lo = max(lo, top - window[0]) if window[0] >= 0 else lo
                hi = min(hi, top + window[1]) if window[1] >= 0 else hi
            j = (hi, lo)[t % 2] if t < n_hot // 2 else int(torch.randint(lo, hi + 1, (1,)))
            k[b, j, :, :q.shape[-1]] = (q[b, i, ::rep].float() * gain).to(k.dtype)
    return k


def sink_args(B, H, Sq, d, scale, ramp):
    """Thresholds 1.5 standard deviations above the mean raw score (both branches occur), shifts up to 3 nats, some rows unshifted."""
    sb = (torch.randn(B, H, Sq, device=dev) * 0.3 + 1.5) * d ** 0.5
    sd = torch.rand(B, H, Sq, device=dev) * 3.0 / scale
    sd[:, :, 3::7] = 0.0                                          # unshifted rows ...
    sd[:, 1::5, :] = 0.0                                          # ... and heads (decode cases have one row)
    return sb.contiguous(), sd.contiguous(), (0.5 / scale if ramp else 0.0)


def cases():
    """name -> function building the inputs: (q, k, v, kwargs of attn)."""
    def prefill(Sq, Sk, H, Hk, causal=True, window=None, d=128, dv=128, sink=None):
        def f():
            q, k, v = rnd(1, Sq, H, d), rnd(1, Sk, Hk, d), rnd(1, Sk, Hk, dv)
            plant(q, k, causal=causal, window=window)
            kw = dict(causal=causal, window=window)
            if sink is not None:
                kw["sink"] = sink_args(1, H, Sq, d, d ** -0.5, sink == "ramp")
            return q, k, v, kw
        return f

    def decode(B, rows, H, Hk, lo, hi, d=128, dv=128, sink=None, Sq=1, causal=False, **split):
        def f():
            q, k, v = rnd(B, Sq, H, d), rnd(B, rows, Hk, d), rnd(B, rows, Hk, dv)
            used = torch.randint(lo, hi + 1, (B,), device=dev, dtype=torch.int32)
            plant(q, k, used, causal)
            kw = dict(causal=causal, seqused_k=used, **split)
            if sink is not None:
                kw["sink"] = sink_args(B, H, Sq, d, d ** -0.5, sink == "ramp")
            return q, k, v, kw
        return f

    def per_head(Sq, Sk, H, Hk, causal=True, B=1, used=None, **split):
        def f():
            q, k, v = rnd(B, Sq, H, 128), rnd(B, Sk, H, 128), rnd(B, Sk, Hk, 128)
            kw = dict(causal=causal, v_head_div=H // Hk, **split)
            if used is not None:
                kw["seqused_k"] = torch.randint(used[0], used[1] + 1, (B,), device=dev, dtype=torch.int32)
            plant(q, k, kw.get("seqused_k"), causal)
            return q, k, v, kw
        return f

    return {
        # prefill: the native, near-field and baseline passes
        "prefill causal GQA 32/8, 1000 x 1000": prefill(1000, 1000, 32, 8),
        "prefill causal chunk 300 rows of 1500 keys": prefill(300, 1500, 32, 8),
        "prefill non-causal 257 x 777": prefill(257, 777, 32, 8, causal=False),
        "prefill causal window (300, 0), 2000": prefill(2000, 2000, 32, 8, window=(300, 0)),
        "prefill window (100, 50), non-causal 600 x 900": prefill(600, 900, 32, 8, causal=False, window=(100, 50)),
        "prefill causal MHA 32/32, 700": prefill(700, 700, 32, 32),
        "prefill causal GQA 40/8 (Qwen3-14B), 600": prefill(600, 600, 40, 8),
        "prefill causal 1 row of 5000 keys": prefill(1, 5000, 32, 8),
        # decode: keys used per slot, every split and packing setting
        "decode B=8, 1-5000 keys, auto": decode(8, 5000, 32, 8, 1, 5000),
        "decode B=8, 1-5000 keys, splits=1 pack": decode(8, 5000, 32, 8, 1, 5000, splits=1, pack=True),
        "decode B=8, 1-5000 keys, splits=1 no pack": decode(8, 5000, 32, 8, 1, 5000, splits=1, pack=False),
        "decode B=4, 20000-30000 keys, splits=16": decode(4, 30000, 32, 8, 20000, 30000, splits=16),
        "decode B=16, 1-40 keys (below a tile), splits=1 pack": decode(16, 64, 32, 8, 1, 40, splits=1, pack=True),
        "decode B=8 MHA, 1-3000 keys, splits=1": decode(8, 3000, 32, 32, 1, 3000, splits=1),
        "decode B=1, 200000 keys, auto": decode(1, 200000, 32, 8, 199990, 200000),
        # the LoFaR far pass: head dim 64 / 128, sink-scale
        "far 64/128 causal 500 rows, 3000 keys used": decode(1, 3100, 32, 8, 3000, 3000, d=64, Sq=500, causal=True),
        "far 64/128 causal 500 rows, sink hard": decode(1, 3100, 32, 8, 3000, 3000, d=64, Sq=500, causal=True, sink="hard"),
        "far 64/128 causal 500 rows, sink ramp": decode(1, 3100, 32, 8, 3000, 3000, d=64, Sq=500, causal=True, sink="ramp"),
        "far 64/128 decode row, 50000 keys, sink ramp, auto": decode(1, 50000, 32, 8, 49000, 50000, d=64, sink="ramp"),
        "far 64/128 decode B=8, sink ramp, splits=1 pack": decode(8, 6000, 32, 8, 100, 6000, d=64, sink="ramp", splits=1, pack=True),
        "far 64/128 decode B=4, sink hard, splits=8": decode(4, 20000, 32, 8, 10000, 20000, d=64, sink="hard", splits=8),
        "sink-scale head dim 128, causal 400 x 2000, ramp": prefill(400, 2000, 32, 8, d=128, sink="ramp"),
        # keys per query head, values per key head (DPE)
        "v_head_div 4, causal 700": per_head(700, 700, 32, 8),
        "v_head_div 4, non-causal 300 x 1100": per_head(300, 1100, 32, 8, causal=False),
        "v_head_div 4, decode B=8, 1-4000 keys, splits=1": per_head(1, 4000, 32, 8, causal=False, B=8, used=(1, 4000), splits=1),
    }


def check(name, make):
    torch.manual_seed(0)
    q, k, v, kw = make()
    scale = q.shape[-1] ** -0.5
    out = torch.empty(*q.shape[:3], v.shape[-1], device=dev, dtype=BF)
    o, lse = attn(q, k, v, scale, out=out, **kw)
    assert o.data_ptr() == out.data_ptr(), "out= was not written in place"
    rk = {x: kw[x] for x in ("causal", "window", "seqused_k", "v_head_div", "sink") if x in kw}
    o_x, lse_x = reference(q, k, v, scale, dtype=F64, **rk)
    o_b, _ = reference(q, k, v, scale, dtype=BF, **rk)
    e_k = (o.float() - o_x).abs().max().item()
    e_b = (o_b - o_x).abs().max().item()
    half = 2.0 ** (math.floor(math.log2(max(o_x.abs().max().item(), 1e-30))) - 8)    # half a bf16 step at the largest output
    e_l = (lse - lse_x).abs().max().item()
    ok = e_k <= 2 * e_b + half and e_l <= LSE_TOL
    print(f"{'ok  ' if ok else 'FAIL'} {name:55s} max|o - exact| {e_k:.4f} (bf16 PyTorch {e_b:.4f}), max|lse - exact| {e_l:.5f}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="substring of the case names")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    from lofar.kernels import BACKENDS
    print(f"attention backend: {BACKENDS['attn']}, {torch.cuda.get_device_name()}", flush=True)
    res = [check(n, f) for n, f in cases().items() if a.only in n]
    bad = len(res) - sum(res)
    print(f"{sum(res)} of {len(res)} cases agree with the PyTorch reference")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
