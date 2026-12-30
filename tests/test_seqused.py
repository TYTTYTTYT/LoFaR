"""FA3 with per-slot key counts against one call per slot, for short key counts and every split setting of the decoder.
  PYTHONPATH=. python tests/test_seqused.py"""
import numpy as np, torch
from lofar.kernels import attn
dev = "cuda"; d = 128; scale = d ** -0.5
torch.manual_seed(0)
for H, Hk in ((32, 32), (32, 8)):
    for B in (1, 8, 44, 128):
        rows = 4096
        K = torch.randn(B, rows, Hk, d, device=dev, dtype=torch.bfloat16) / d ** .5 * 3
        V = torch.randn(B, rows, Hk, d, device=dev, dtype=torch.bfloat16)
        q = torch.randn(B, 1, H, d, device=dev, dtype=torch.bfloat16) / d ** .5 * 3
        for name, kw in (("auto", dict()), ("split1", dict(splits=1, pack=True if Hk < H else None))):
            for lo, hi in ((1, 20), (20, 130), (100, 300), (300, 900), (900, 3000)):
                used = torch.randint(lo, hi, (B,), device=dev, dtype=torch.int32)
                o, lse = attn(q, K, V, scale, seqused_k=used, **kw)
                worst, wl = 0.0, 0.0
                for b in range(B):
                    n = int(used[b])
                    or_, lr = attn(q[b:b + 1], K[b:b + 1, :n], V[b:b + 1, :n], scale)
                    worst = max(worst, (o[b].float() - or_[0].float()).abs().max().item())
                    wl = max(wl, (lse[b] - lr[0]).abs().max().item())
                assert worst < 0.02 and wl < 1e-2, f"H={H} Hk={Hk} B={B} {name}: {worst} {wl}"
                flag = ""
                print(f"H={H} Hk={Hk:2d} B={B:3d} {name:6s} keys {lo:4d}-{hi:4d}: max|o - ref| {worst:.3f}, max|lse - ref| {wl:.4f}{flag}", flush=True)
