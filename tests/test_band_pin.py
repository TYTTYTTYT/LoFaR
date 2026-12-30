"""The pinned mode of tools/static_attn/static_attn.py (--pin) on random tensors, no GPU:   python tests/test_band_pin.py
Two fields and no sinks: recent = keys of lag <= L at their true lag; far = every other key, its low-frequency planes scored at lag L.
attend_pin (the FlashAttention pass replaced by a dense pass of the same contract, rows in chunks) is compared with a dense float64
reference that takes every plane's logit from the closed form Re(zq conj(zk) e^{i (lag theta - phase)}): lag = L on the low planes of
a far key, phase = the key's random phase where the condition scrambles the plane, no term where it drops it.  Conditions: the
control and every <near|far>_<group>_<scramble|shared|drop>.  Also compared with that reference: the tool's own float32 reference
(--check) in the pinned mode, the un-pinned fields (sinks, recent, far at true lags) under the same conditions, and the pinned passes
on bf16 tensors (the tool's dtype) within the rounding of bf16."""
import math
import os
import sys
import types

import torch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "tools", "static_attn"))
try:
    import pandas  # noqa: F401
except ImportError:                                          # the tool imports the PG-19 reader; nothing here reads a book
    sys.modules["pandas"] = types.ModuleType("pandas")
import static_attn as sa  # noqa: E402

T, L, NS, D, H, HK = 96, 16, 4, 16, 4, 2
P, SCALE, TOL = D // 2, D ** -0.5, 1e-4
GROUPS = ("high", "mid", "low", "highmid")
CONDS = ["none"] + [f"{f}_{g}_{m}" for f in ("near", "far") for g in GROUPS for m in ("scramble", "shared", "drop")]


def kattn(q, K, V, scale, causal, window=None):
    """bands.kattn, dense: q (c, H, d), K / V (n, Hk, d) -> o (c, H, d), lse (c, H) float32.  Query row i is aligned to key
    top = n - c + i (bottom-right); causal: no key after top; window (left, right): keys top - left .. top + right.  Query head h reads
    key head h // (H / Hk).  A row without keys: lse -inf and a NaN output."""
    c, n, rep = q.shape[0], K.shape[0], q.shape[1] // K.shape[1]
    s = torch.einsum("chd,nhd->hcn", q.float(), K.float().repeat_interleave(rep, 1)) * scale
    top, j = torch.arange(c)[:, None] + n - c, torch.arange(n)[None]
    keep = torch.ones(c, n, dtype=torch.bool)
    if causal:
        keep &= j <= top
    if window is not None:
        keep &= (j >= top - window[0]) & (j <= top + window[1])
    s = s.masked_fill(~keep, float("-inf"))
    return torch.einsum("hcn,nhd->chd", torch.softmax(s, -1), V.float().repeat_interleave(rep, 1)), torch.logsumexp(s, -1).T


def rotate(x, ang):
    """x (n, h, d) with plane j (dims j, j + P) rotated by ang (n, P), float32."""
    a, b, c, s = x[..., :P].double(), x[..., P:].double(), ang.cos()[:, None], ang.sin()[:, None]
    return torch.cat([a * c - b * s, b * c + a * s], -1).float()


def dense(qu, ku, v, spec, cond, ns, pin):
    """o (T, H, d) float64 of every row over the keys n <= m, from the un-rotated qu (T, H, d), ku / v (T, Hk, d).  Key n < ns: a sink
    (true lag, never changed); else recent if m - n <= L, far otherwise."""
    fld, g, mode = cond.split("_") if cond != "none" else (None, None, None)
    planes = [] if g is None else [j for gg in (("high", "mid") if g == "highmid" else (g,)) for j in spec.planes[gg]]
    m, n = torch.arange(T)[:, None], torch.arange(T)[None]
    far = (n >= ns) & (m - n > L)
    hit = (far if fld == "far" else (n >= ns) & ~far) if fld else torch.zeros(T, T, dtype=torch.bool)    # pairs the condition changes
    rand = sa.phases(T, max(planes) + 1, "cpu").double() if mode in ("scramble", "shared") else None      # the tool's table: key, plane
    zq = torch.complex(qu[..., :P].double(), qu[..., P:].double())                                       # (T, H, P)
    zk = torch.complex(ku[..., :P].double(), ku[..., P:].double()).repeat_interleave(H // HK, 1)
    s = torch.zeros(H, T, T, dtype=torch.float64)
    for j in range(P):
        lag = (m - n).double()
        if pin and j in spec.planes["low"]:
            lag = torch.where(far, float(L), lag)
        ang = lag * float(spec.inv[j])
        if rand is not None and j in planes:
            ang = ang - torch.where(hit, (rand[:, j] if mode == "scramble" else rand[:1, j].expand(T))[None], 0.0)
        term = (zq[:, :, j].T[:, :, None] * zk[:, :, j].conj().T[:, None, :] * torch.polar(torch.ones_like(ang), ang)[None]).real
        s += term * ~hit if mode == "drop" and j in planes else term
    p = torch.softmax((s * SCALE).masked_fill(n > m, float("-inf")), -1)
    return torch.einsum("hmn,nhd->mhd", p, v.double().repeat_interleave(H // HK, 1))


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)                                 # tensors of a few thousand elements
    sa.kattn = kattn
    inv = 2 * math.pi / torch.tensor([5.0, 11.0, 23.0, 47.0, 260.0, 300.0, 330.0, 420.0])    # periods: planes 0-3 high, 4-5 mid, 6-7 low
    spec = sa.Spec(D, D, inv, L, 6)
    assert [len(spec.planes[g]) for g in ("high", "mid", "low")] == [4, 2, 2]
    qu, ku, v = torch.randn(T, H, D), torch.randn(T, HK, D), torch.randn(T, HK, D)
    ang = torch.arange(T).double()[:, None] * inv.double()[None]
    qr, kr = rotate(qu, ang), rotate(ku, ang)
    low = spec.dims("low", "cpu")
    cl, sl = (L * inv.double()).cos().float(), (L * inv.double()).sin().float()
    zq, zk = torch.zeros(H, D), torch.zeros(HK, D)

    def fast(cond, cq, pin, dtype=torch.float32):
        """The tool's passes over rows in chunks of cq, as EngineRun.run calls them."""
        f, o = spec.fields(cond, "cpu"), torch.empty(T, H, D)
        q, k, val, qun, kun = (x.to(dtype) for x in (qr, kr, v, qu, ku))
        kp = sa.pin_rows(k, kun, low)
        for q0 in range(0, T, cq):
            q1 = min(q0 + cq, T)
            if pin:
                qp = sa.pin_rows(q[q0:q1], qun[q0:q1], low, cl, sl) if q1 > L + 1 else None
                o[q0:q1] = sa.attend_pin(q[q0:q1], k[:q1], val[:q1], qp, kp, f, q0, q1, L, SCALE)
            else:
                o[q0:q1] = sa.attend(q[q0:q1], k[:q1], val[:q1], None, None, f, q0, q1, L, NS, SCALE)
        return o

    worst, n, ctl = 0.0, 0, {}
    for pin in (True, False):
        for cond in CONDS:
            ref = dense(qu, ku, v, spec, cond, 0 if pin else NS, pin)
            if cond == "none":
                ctl[pin] = ref
            else:                                            # the condition changes the attention: the comparison is not vacuous
                assert float((ref - ctl[pin]).abs().max()) > 0.1, (cond, pin)
            got = [fast(cond, cq, pin) for cq in (T, 40, 7)]
            if pin:
                got.append(sa.attend_ref(qu, ku, v, zq, zk, spec, spec.fields(cond, "cpu"), 0, L, 0, SCALE, True))
            for o in got:
                err = float((o.double() - ref).abs().max())
                assert err < TOL and bool(torch.isfinite(o).all()), (cond, pin, err)
                worst, n = max(worst, err), n + 1
    assert set(sa.PIN_CONDS) <= set(CONDS)
    for cond in sa.PIN_CONDS:                                # the tool's dtype, bf16: the same passes within its rounding
        err = float((fast(cond, 40, True, torch.bfloat16).double() - dense(qu, ku, v, spec, cond, 0, True)).abs().max())
        assert err < 0.05, (cond, err)
    plain = kattn(qr, kr, v, SCALE, True)[0].double()        # the model's own attention: every key at its true lag
    assert float((ctl[True] - plain).abs().max()) > 0.1      # holding the far low planes at lag L changes the control,
    assert float((ctl[False] - plain).abs().max()) < TOL     # the split into fields alone does not
    assert float((dense(qu, ku, v, spec, "far_low_shared", 0, True) - dense(qu, ku, v, spec, "far_low_scramble", 0, True)).abs().max()) > 0.1
    print(f"ok: {n} comparisons with the closed form ({len(CONDS)} conditions, pinned and un-pinned), largest difference {worst:.1e}")


if __name__ == "__main__":
    main()
