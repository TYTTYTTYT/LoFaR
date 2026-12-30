"""Fused kernels against a PyTorch float reference, then their cost in a CUDA graph.
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_fused.py [--timing]"""
import argparse, itertools, time
import numpy as np, torch
from lofar.kernels import lc

dev = "cuda"
BF = torch.bfloat16
torch.manual_seed(0)


def rnd(x):
    return x.to(BF).float()


def rot(x, c, s):
    """x (..., d) float, c s (..., d/2): the rotation with the reference's bf16 rounding of each product."""
    P = x.shape[-1] // 2
    a, b = x[..., :P], x[..., P:]
    return torch.cat([rnd(a * c) - rnd(b * s), rnd(b * c) + rnd(a * s)], -1)


def rms(x, w, eps, dims=1):
    return x * torch.rsqrt(x.pow(2).flatten(-dims).mean(-1, keepdim=True).unsqueeze(-1).squeeze(-1) if dims == 1 else 0) * w


def close(a, b, what, rel=2e-2):
    a, b = a.float(), b.float()
    e = ((a - b).abs() / (b.abs() + 2e-2)).max().item()
    assert e < rel, f"{what}: max rel error {e:.4f}"
    print(f"  {what:44s} max rel error {e:.1e}")


def test_combine():
    for R, D in ((1, 4096), (7, 4096), (128, 4096), (5, 1024), (5, 2560), (5, 5120), (5, 8192)):
        h = torch.randn(R, D, device=dev).to(BF); y = torch.randn(R, D, device=dev).to(BF); w = (torch.randn(D, device=dev) + 2).to(BF)
        h0 = h.clone(); x = torch.empty_like(h)
        lc.combine(h, y, x, w, 0, 0, 1e-6)
        hr = (h0.float() + y.float()).to(BF)
        close(h, hr, f"combine add R={R}")
        xr = hr.float() * torch.rsqrt(hr.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
        close(x, rnd(hr.float() * torch.rsqrt(hr.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * w.float(), f"combine norm R={R}")
        h = h0.clone()
        lc.combine(h, y, None, w, 1, 0, 1e-6)
        yn = (y.float() * torch.rsqrt(y.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(BF).float() * w.float()
        close(h, (h0.float() + yn.to(BF).float()).to(BF), f"combine post-norm R={R}", rel=1e-3)
        h = h0.clone()
        lc.combine(h, None, x, w, 0, 0, 1e-6)
        close(x, rnd(h0.float() * torch.rsqrt(h0.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * w.float(), f"combine norm only R={R}")


def tables(T, P):
    f = torch.arange(T, device=dev, dtype=torch.float32)[:, None] * (1.0 / 10000 ** (torch.arange(P, device=dev, dtype=torch.float32) / P))[None]
    return f.cos(), f.sin()


def test_qkv():
    # R = 9: a block per 32 heads; R = 3: the decode layout, a block per (output, head)
    for (H, Hk, d, norm), R in itertools.product(((32, 8, 128, 0), (32, 8, 128, 1), (32, 32, 128, 2), (32, 4, 64, 1), (16, 16, 256, 0), (40, 8, 128, 0),
                                                  (64, 8, 128, 0), (16, 8, 128, 0)), (9, 3)):
        T, P_ = 300, d // 2
        P = torch.randn(R, (H + 2 * Hk) * d, device=dev).to(BF)
        slot = torch.arange(R, device=dev, dtype=torch.int32).flip(0)
        pos = torch.randint(0, T, (R,), device=dev, dtype=torch.int32)
        cos, sin = tables(T, P_)
        cc, sc = cos[7], sin[7]
        qw = (torch.randn(d if norm == 1 else H * d, device=dev) + 2).to(BF) if norm else None
        kw = (torch.randn(d if norm == 1 else Hk * d, device=dev) + 2).to(BF) if norm else None
        q1 = torch.empty(R, 1, H, d, device=dev, dtype=BF); q2 = q1.clone()
        K = torch.zeros(R, T, Hk, d, device=dev, dtype=BF); V = torch.zeros(R, T, Hk, d, device=dev, dtype=BF)
        ring = torch.zeros(R, 16, Hk, d, device=dev, dtype=BF); Ku = torch.zeros(R, T, Hk, d, device=dev, dtype=BF)
        mask = (torch.rand(P_, device=dev) > .5).to(torch.uint8)
        q3 = q1.clone()
        KH = torch.zeros(R, T, H, d, device=dev, dtype=BF)
        mh = (torch.rand(H, P_, device=dev) > .5).to(torch.uint8)
        comp = torch.full((R, T, Hk, 32), 7.0, device=dev, dtype=BF)
        cf = P_ - 8
        dst = [q1, q2, K, ring, V, q3, KH, comp]
        cfg = [0, 0, -1, 1, 0, 0,  0, 0, -1, 1, 0, 0,  1, 0, 0, 1, 0, 0,  1, 16, 0, 1, 0, 0,  2, 0, 0, 1, 0, 0,  0, 0, -1, 1, 0, 0,  1, 0, 0, H // Hk, 0, 0,  1, 0, 0, 1, cf, 0]
        lc.qkv(P, slot, pos, qw, kw, H, Hk, d, norm, 0, 1e-6, dst, [cos, cc, cos, cos, None, cos, cc, None], [sin, sc, sin, sin, None, sin, sc, None],
               [None, None, None, None, None, cc, cos, None], [None, None, None, None, None, sc, sin, None],
               [None, None, None, None, None, mask, mh, None], cfg)
        Pf = P.float()
        q0 = Pf[:, :H * d].view(R, H, d); k0 = Pf[:, H * d:(H + Hk) * d].view(R, Hk, d); v0 = Pf[:, (H + Hk) * d:].view(R, Hk, d)
        if norm == 1:
            q0 = rnd(rnd(q0 * torch.rsqrt(q0.pow(2).mean(-1, keepdim=True) + 1e-6)) * qw.float())
            k0 = rnd(rnd(k0 * torch.rsqrt(k0.pow(2).mean(-1, keepdim=True) + 1e-6)) * kw.float())
        if norm == 2:
            q0 = rnd(rnd(q0.flatten(1) * torch.rsqrt(q0.flatten(1).pow(2).mean(-1, keepdim=True) + 1e-6)) * qw.float()).view(R, H, d)
            k0 = rnd(rnd(k0.flatten(1) * torch.rsqrt(k0.flatten(1).pow(2).mean(-1, keepdim=True) + 1e-6)) * kw.float()).view(R, Hk, d)
        c, s = cos[pos.long()], sin[pos.long()]
        tag = f"H={H} Hk={Hk} d={d} norm={norm} R={R}"
        close(q1[slot.long(), 0], rot(q0, c[:, None], s[:, None]), f"qkv q rotated by row {tag}")
        close(q2[slot.long(), 0], rot(q0, cc, sc), f"qkv q constant table {tag}")
        kr = rot(k0, c[:, None], s[:, None])
        close(K[slot.long(), pos.long()], kr, f"qkv k into the store {tag}")
        close(ring[slot.long(), pos.long() % 16], kr, f"qkv k into a ring {tag}")
        close(V[slot.long(), pos.long()], v0, f"qkv v {tag}")
        cm = torch.where(mask.bool(), c, cc); sm = torch.where(mask.bool(), s, sc)
        close(q3[slot.long(), 0], rot(q0, cm[:, None], sm[:, None]), f"qkv q plane mask {tag}")
        kh = k0.repeat_interleave(H // Hk, 1)
        cm = torch.where(mh[None].bool(), cc[None, None], c[:, None]); sm = torch.where(mh[None].bool(), sc[None, None], s[:, None])
        close(KH[slot.long(), pos.long()], rot(kh, cm, sm), f"qkv per-head keys {tag}")
        w = P_ - cf
        cu = torch.zeros(R, Hk, 32, device=dev)
        cu[..., :w] = k0[..., cf:P_]; cu[..., w:2 * w] = k0[..., P_ + cf:]
        close(comp[slot.long(), pos.long()], cu, f"qkv compact un-rotated {tag}")
        lam = (torch.rand(R, device=dev) * 2 + 1).to(BF).float()      # ReRoPE log-n: the query scaled before its rotation, in bf16
        q4 = torch.empty_like(q1)
        lc.qkv(P, slot, pos, qw, kw, H, Hk, d, norm, 0, 1e-6, [q4], [cos], [sin], [None], [None], [None], [0, 0, -1, 1, 0, 0], lam)
        close(q4[slot.long(), 0], rot(rnd(q0 * lam[:, None, None]), c[:, None], s[:, None]), f"qkv q scaled before the rotation {tag}")
        if R <= 4 and norm != 2:              # decode layout: an output times a row scale after its rounding (fused LoFaR decode)
            q5 = torch.empty_like(q1)
            sc5 = torch.rand(R, device=dev) + 1
            lc.qkv(P, slot, pos, qw, kw, H, Hk, d, norm, 0, 1e-6, [q5], [cos], [sin], [None], [None], [None], [0, 0, -1, 1, 0, 0], None, sc5, 0)
            by_slot = torch.empty_like(sc5); by_slot[slot.long()] = sc5
            assert torch.equal(q5, (q1.float() * by_slot[:, None, None, None]).to(BF)), f"qkv output scale {tag}"
            print(f"  {'qkv output times a row scale ' + tag:44s} exact")


def test_qkv_layouts():
    """The two layouts of qkv, a block per 32 heads (many rows) and a block per (output, head) (a decode step), give the same
    bits: the first three rows of a nine-row call against a three-row call."""
    for H, Hk, d, norm in ((32, 8, 128, 0), (32, 8, 128, 1), (32, 32, 128, 2), (16, 16, 128, 2), (32, 8, 128, 2)):
        T, P_, R = 300, d // 2, 9
        P = torch.randn(R, (H + 2 * Hk) * d, device=dev).to(BF)
        pos = torch.randint(0, T, (R,), device=dev, dtype=torch.int32)
        cos, sin = tables(T, P_)
        qw = (torch.randn(d if norm == 1 else H * d, device=dev) + 2).to(BF) if norm else None
        kw = (torch.randn(d if norm == 1 else Hk * d, device=dev) + 2).to(BF) if norm else None
        mask = (torch.rand(P_, device=dev) > .5).to(torch.uint8)
        cfg = [0, 0, -1, 1, 0, 0,  1, 0, 0, 1, 0, 0,  2, 0, 0, 1, 0, 0,  0, 0, -1, 1, 0, 0]
        outs = []
        for n in (R, 3):
            q = torch.zeros(n, 1, H, d, device=dev, dtype=BF); K = torch.zeros(n, T, Hk, d, device=dev, dtype=BF); V = torch.zeros_like(K); q2 = q.clone()
            lc.qkv(P[:n].contiguous(), torch.arange(n, device=dev, dtype=torch.int32), pos[:n].contiguous(), qw, kw, H, Hk, d, norm, 0, 1e-6, [q, K, V, q2],
                   [cos, cos, None, cos], [sin, sin, None, sin], [None, None, None, cos[7]], [None, None, None, sin[7]], [None, None, None, mask], cfg)
            outs.append((q[:3], K[:3], V[:3], q2[:3]))
        same = all(bool((x == y).all()) for x, y in zip(*outs))
        assert same, f"qkv layouts differ: H={H} Hk={Hk} d={d} norm={norm}"
        print(f"  qkv block per 32 heads == block per output and head, H={H} Hk={Hk} d={d} norm={norm}: bit-identical")


def test_merge():
    for R, H in ((1, 32), (33, 32), (5, 16), (5, 40), (5, 64)):
        d, n = 128, 3
        o = [torch.randn(R, H, d, device=dev).to(BF) for _ in range(n)]
        lse = [torch.randn(R, H, device=dev) * 3 for _ in range(n)]
        cnt = [torch.randint(0, 2, (R,), device=dev, dtype=torch.int32) + (i == 0) for i in range(n)]
        out = torch.empty(R, H * d, device=dev, dtype=BF)
        lc.merge(o, lse, cnt, out, H, d, 1)
        L = torch.stack([torch.where((c > 0)[:, None], l, torch.full_like(l, -torch.inf)) for l, c in zip(lse, cnt)])
        w = torch.exp(L - L.amax(0))
        r = sum(x.float() * wi[..., None] for x, wi in zip(o, w)) / w.sum(0)[..., None]
        close(out.view(R, H, d), r, f"merge {n} passes R={R} H={H}", rel=4e-2)


def test_gate():
    for R in (1, 5, 128):
        M = 11008
        gu = torch.randn(R, 2 * M, device=dev).to(BF); out = torch.empty(R, M, device=dev, dtype=BF)
        lc.gate(gu, out)
        g, u = gu[:, :M].float(), gu[:, M:].float()
        close(out, rnd(torch.nn.functional.silu(g)) * u, f"gate R={R}")


def timing():
    print("cost in a graph of 32 calls, one step of a 32-layer model")
    def timed(fn):
        with torch.no_grad():
            fn(); fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            ts = []
            for _ in range(200):
                t = time.perf_counter(); g.replay(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        return np.median(ts) * 1e6 / 32
    H, Hk, d, D, M = 32, 32, 128, 4096, 11008
    cos, sin = tables(2000, d // 2)
    for B in (1, 32, 128):
        h = torch.randn(B, D, device=dev).to(BF); y = torch.randn(B, D, device=dev).to(BF); x = torch.empty_like(h); w = torch.ones(D, device=dev).to(BF)
        P = torch.randn(B, (H + 2 * Hk) * d, device=dev).to(BF)
        slot = torch.arange(B, device=dev, dtype=torch.int32); pos = torch.full((B,), 1000, device=dev, dtype=torch.int32)
        q = torch.empty(B, 1, H, d, device=dev, dtype=BF); K = torch.zeros(B, 1100, Hk, d, device=dev, dtype=BF); V = K.clone(); ring = torch.zeros(B, 256, Hk, d, device=dev, dtype=BF)
        o = [torch.randn(B, H, d, device=dev).to(BF) for _ in range(2)]; lse = [torch.randn(B, H, device=dev) for _ in range(2)]; out = torch.empty(B, H * d, device=dev, dtype=BF)
        gu = torch.randn(B, 2 * M, device=dev).to(BF); gout = torch.empty(B, M, device=dev, dtype=BF)
        t1 = timed(lambda: [lc.combine(h, y, x, w, 0, 0, 1e-6) for _ in range(32)])
        cfg = [0, 0, -1, 1, 0, 0,  1, 0, 0, 1, 0, 0,  1, 256, 0, 1, 0, 0,  2, 0, 0, 1, 0, 0,  2, 256, 0, 1, 0, 0]
        t2 = timed(lambda: [lc.qkv(P, slot, pos, None, None, H, Hk, d, 0, 0, 1e-6, [q, K, ring, V, ring], [cos, cos, cos, None, None], [sin, sin, sin, None, None], [None] * 5, [None] * 5, [None] * 5, cfg) for _ in range(32)])
        qw = torch.ones(H * d, device=dev).to(BF); kw = torch.ones(Hk * d, device=dev).to(BF)
        t3 = timed(lambda: [lc.qkv(P, slot, pos, qw, kw, H, Hk, d, 2, 0, 1e-6, [q, K, ring, V, ring], [cos, cos, cos, None, None], [sin, sin, sin, None, None], [None] * 5, [None] * 5, [None] * 5, cfg) for _ in range(32)])
        t4 = timed(lambda: [lc.merge(o, lse, [None, None], out, H, d, 1) for _ in range(32)])
        t5 = timed(lambda: [lc.gate(gu, gout) for _ in range(32)])
        print(f"  B={B:3d}: combine {t1:6.1f} us, qkv {t2:6.1f} us, qkv + whole norm {t3:6.1f} us, merge {t4:6.1f} us, gate {t5:6.1f} us per call")


def test_sink_merge():
    """The sink pass, the pivot constant on the far pass and the merge (near, sink, far) of a decode row."""
    if not hasattr(lc, "sink_merge"):
        print("  sink_merge: not in this backend, skipped")
        return
    for H, Hk, d, ns in ((32, 8, 128, 128), (32, 32, 128, 128), (16, 8, 128, 64), (32, 4, 64, 128), (8, 8, 256, 64)):
        scale = d ** -0.5
        for cs, cfar, zero in ((ns, 1000, False), (ns - 5, 1000, False), (ns, 0, False), (ns, 1000, True)):
            q = torch.randn(1, 1, H, d, device=dev).to(BF)
            K, V = torch.randn(1, ns, Hk, d, device=dev).to(BF), torch.randn(1, ns + 7, Hk, d, device=dev).to(BF)
            o_n, o_f = (torch.randn(1, 1, H, d, device=dev).to(BF) for _ in range(2))
            lse_n, lse_f = (torch.randn(1, H, 1, device=dev) * 3 for _ in range(2))
            cnt = [torch.tensor([c], device=dev, dtype=torch.int32) for c in (4097, cs, cfar)]
            oml, shift = torch.tensor([-0.37], device=dev), torch.tensor([0.8], device=dev)
            out = torch.empty(1, H * d, device=dev, dtype=BF)
            lc.sink_merge(q, K, V, cnt, oml, shift, o_n, lse_n, o_f, lse_f, out, H, Hk, d, ns, scale, zero)
            Kr, Vr = (x[0, :cs].float().repeat_interleave(H // Hk, 1) for x in (K, V))
            sc = torch.einsum("hd,nhd->hn", q[0, 0].float(), Kr)
            o_s = rnd(torch.einsum("hn,nhd->hd", torch.softmax(scale * sc, -1), Vr))
            piv = oml * ((0.0 if zero else sc.amax(-1)) - shift)
            L = torch.stack([lse_n.view(H), torch.logsumexp(scale * sc, -1), lse_f.view(H) + piv])
            if cfar == 0:
                L[2] = -torch.inf
            w = torch.exp(L - L.amax(0))
            r = sum(x * wi[:, None] for x, wi in zip((o_n.view(H, d).float(), o_s, o_f.view(H, d).float()), w)) / w.sum(0)[:, None]
            close(out.view(H, d), r, f"sink_merge H={H} Hk={Hk} d={d} ns={ns} sinks={cs} far={cfar} zero={int(zero)}", rel=4e-2)


def test_parts():
    """merge_parts: the sink pass, the pivot constant on the far splits and the merge of far splits, near splits and the sink pass,
    against one softmax over all of them (a split of output o and log-sum-exp l is one key of value o and score l).  A call the
    scheduler ran as one split has its result in the bf16 output instead of the splits."""
    if not hasattr(lc, "merge_parts"):
        print("  merge_parts: not in this backend, skipped")
        return
    for H, Hk, d, ns in ((32, 8, 128, 128), (32, 32, 128, 128), (16, 8, 128, 64), (32, 4, 64, 128), (8, 8, 256, 64)):
        scale = d ** -0.5
        # (near keys, sinks, far keys, far splits and those in use, near splits and those in use, zero reference); 0 splits: a call
        # that cannot split; no count of splits in use (None): a call without a key count, every split in use
        for cn, cs, cfar, S, uf, Sn, un, zero in ((4097, ns, 1000, 14, 14, 14, None, False), (4097, ns, 1000, 16, 9, 14, 3, False),
                                                  (300, ns - 5, 1000, 4, 4, 0, 1, False), (4097, ns, 0, 14, 14, 14, 14, False),
                                                  (4097, ns, 1000, 14, 14, 14, 14, True), (4097, ns, 1000, 0, 1, 6, 6, False),
                                                  (1, 0, 0, 14, 1, 14, 1, False), (4097, ns, 118, 4, 1, 4, 3, False),
                                                  (4097, ns, 1000, 120, 120, 100, 100, False)):
            q = torch.randn(1, 1, H, d, device=dev).to(BF)
            K, V = torch.randn(1, ns, Hk, d, device=dev).to(BF), torch.randn(1, ns + 7, Hk, d, device=dev).to(BF)
            def call(S, used):
                """What an attention call leaves: (o16, l1, o parts, l parts, meta), and the passes that hold its result."""
                o16, l1 = torch.randn(1, 1, H, d, device=dev).to(BF), torch.randn(1, H, 1, device=dev) * 3
                meta = None if used is None else torch.tensor([used, 1, 0, 7], device=dev, dtype=torch.int32)
                if S == 0:
                    return (o16, l1, None, None, meta), (o16[0, 0].float()[None], l1[0, :, 0][None])
                o, l = torch.randn(S, 1, H, 1, d, device=dev), torch.randn(S, 1, H, 1, device=dev) * 3
                n = S if used is None else used
                o[n:], l[n:] = float("nan"), float("nan")                    # splits the scheduler did not use hold anything
                if n > 1:
                    l[n - 1, 0, 0] = -torch.inf                              # a split without keys
                    return (o16 * float("nan"), l1 * float("nan"), o, l, meta), (o[:n, 0, :, 0], l[:n, 0, :, 0])
                return (o16, l1, o * float("nan"), l * float("nan"), meta), (o16[0, 0].float()[None], l1[0, :, 0][None])
            far, (fo_r, fl_r) = call(S, uf)
            near, (no_r, nl_r) = call(Sn, un)
            cnt = [torch.tensor([c], device=dev, dtype=torch.int32) for c in (cn, cs, cfar)]
            oml, shift = torch.tensor([-0.37], device=dev), torch.tensor([0.8], device=dev)
            out = torch.empty(1, H * d, device=dev, dtype=BF)
            lc.merge_parts(q, K, V, *far, *near, cnt, oml, shift, out, H, Hk, d, ns, scale, zero)
            assert all(m is None or int(m[-1]) == 0 for m in (far[4], near[4])), "merge_parts resets the semaphores"
            g = H // Hk
            Kr, Vr = (x[0, :cs].float().repeat_interleave(g, 1) for x in (K, V))
            raw = torch.einsum("hd,nhd->hn", q[0, 0].float(), Kr)
            L, Vals = [nl_r.T], [no_r]
            if cs > 0:
                L.append(scale * raw); Vals.append(Vr)
            if cfar > 0:
                piv = oml * ((0.0 if zero else raw.amax(-1)) - shift)
                L.append((fl_r + piv[None]).T); Vals.append(fo_r)
            r = torch.einsum("hn,nhd->hd", torch.softmax(torch.cat(L, 1), -1), torch.cat(Vals, 0))
            close(out.view(H, d), r, f"parts H={H} Hk={Hk} d={d} ns={ns} near={cn} {un}/{Sn} sinks={cs} far={cfar} {uf}/{S} zero={int(zero)}", rel=4e-2)


def test_chunks():
    """near_parts (the recent field and the sinks in chunks of 128 keys, or the sink chunk alone) and merge_chunks (far splits,
    the recent call's splits if the recent field ran as an attention call, chunks, pivot constant) of a decode row against one
    softmax over the three fields."""
    if not hasattr(lc, "near_parts"):
        print("  near_parts / merge_chunks: not in this backend, skipped")
        return

    def call(H, d, S, used):
        """What an attention call leaves, (o16, l1, o parts, l parts, meta), and the passes that hold its result."""
        o16, l1 = torch.randn(1, 1, H, d, device=dev).to(BF), torch.randn(1, H, 1, device=dev) * 3
        meta = None if used is None else torch.tensor([used, 1, 0, 7], device=dev, dtype=torch.int32)
        if S == 0:                                                           # a call that cannot split
            return (o16, l1, None, None, meta), (o16[0, 0].float()[None], l1[0, :, 0][None])
        o, l = torch.randn(S, 1, H, 1, d, device=dev), torch.randn(S, 1, H, 1, device=dev) * 3
        n = S if used is None else used
        o[n:], l[n:] = float("nan"), float("nan")                            # splits the scheduler did not use hold anything
        if n > 1:
            l[n - 1, 0, 0] = -torch.inf                                      # a split without keys
            return (o16 * float("nan"), l1 * float("nan"), o, l, meta), (o[:n, 0, :, 0], l[:n, 0, :, 0])
        return (o16, l1, o * float("nan"), l * float("nan"), meta), (o16[0, 0].float()[None], l1[0, :, 0][None])   # one split in use

    for H, Hk, d, ns, cap in ((32, 8, 128, 128, 4097), (32, 32, 128, 128, 769), (32, 8, 128, 128, 1025), (16, 8, 128, 64, 300), (32, 4, 64, 128, 513)):
        scale = d ** -0.5
        # (recent keys, sinks, far keys, far splits and those in use, zero reference, the recent field as an attention call:
        # None or its splits and those in use)
        for cn, cs, cfar, S, used, zero, ncall in ((cap, ns, 1000, 15, 15, False, None), (cap - 77, ns, 1000, 16, 9, False, None),
                                                   (100, ns - 5, 1000, 4, 4, False, None), (cap, ns, 0, 15, 15, False, None),
                                                   (cap, ns, 1000, 15, 15, True, None), (cap, ns, 1000, 0, 1, False, None),
                                                   (cap, ns, 118, 4, 1, False, None), (1, 0, 0, 15, 1, False, None),
                                                   (cap, ns, 1000, 120, 120, False, None), (cap, ns, 1000, 15, 15, False, (14, None)),
                                                   (cap, ns, 1000, 15, 15, False, (14, 12)), (300, ns - 5, 1000, 15, 15, False, (14, 1)),
                                                   (cap, ns, 118, 4, 1, True, (0, 1)), (1, 0, 0, 15, 1, False, (4, 1))):
            q, qs = (torch.randn(1, 1, H, d, device=dev).to(BF) for _ in range(2))
            Kn, Vn = (torch.randn(1, cap, Hk, d, device=dev).to(BF) for _ in range(2))
            Ks, Vs = torch.randn(1, ns, Hk, d, device=dev).to(BF), torch.randn(1, ns + 7, Hk, d, device=dev).to(BF)
            far, (fo_r, fl_r) = call(H, d, S, used)
            near, (no_r, nl_r) = call(H, d, *ncall) if ncall else ((None,) * 5, (None, None))
            cnt = [torch.tensor([c], device=dev, dtype=torch.int32) for c in (cn, cs, cfar)]
            oml, shift = torch.tensor([-0.37], device=dev), torch.tensor([0.8], device=dev)
            P = 1 if ncall else -(-cap // 128) + 1
            po = torch.full((P, H, d), float("nan"), device=dev); pl = torch.full((P, H), float("nan"), device=dev); ref = torch.zeros(H, device=dev)
            out = torch.empty(1, H * d, device=dev, dtype=BF)
            none = torch.empty(0, device=dev, dtype=BF)
            lc.near_parts(q, qs, none if ncall else Kn, none if ncall else Vn, Ks, Vs, cnt[0], cnt[1], po, pl, ref, H, Hk, d, ns, scale)
            lc.merge_chunks(*far, *near, po, pl, ref, cnt, oml, shift, out, H, d, zero)
            assert all(m is None or int(m[-1]) == 0 for m in (far[4], near[4])), "merge_chunks resets the semaphores"
            g = H // Hk
            rep = lambda x, n: x[0, :n].float().repeat_interleave(g, 1)                      # (n, H, d)
            raw = torch.einsum("hd,nhd->hn", qs[0, 0].float(), rep(Ks, cs))
            if ncall:
                L, Vals = [nl_r.T], [no_r]
            else:
                L, Vals = [scale * torch.einsum("hd,nhd->hn", q[0, 0].float(), rep(Kn, cn))], [rep(Vn, cn)]
            if cs > 0:
                L.append(scale * raw); Vals.append(rep(Vs, cs))
            if cfar > 0:
                piv = oml * ((0.0 if zero else raw.amax(-1)) - shift)
                L.append((fl_r + piv[None]).T); Vals.append(fo_r)
            r = torch.einsum("hn,nhd->hd", torch.softmax(torch.cat(L, 1), -1), torch.cat(Vals, 0))
            close(out.view(H, d), r, f"chunks H={H} Hk={Hk} d={d} recent={cn}/{cap} call={ncall} sinks={cs} far={cfar} {used}/{S} zero={int(zero)}", rel=4e-2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--timing", action="store_true"); a = p.parse_args()
    if a.timing:
        timing()
    else:
        test_combine(); test_qkv(); test_qkv_layouts(); test_merge(); test_sink_merge(); test_parts(); test_chunks(); test_gate()
        print("fused kernels agree with the reference")
