"""The fused layer kernels (kernels/fused) in plain PyTorch: the fallback where the CUDA library is not built for this GPU.  Same
signatures as torch.ops.lc, same results up to the rounding of float32 sums (the kernels' warp reductions add in another order), the
same bf16 rounding points (fused/fused.cuh, `rnd`).  Slow: tensors per output and per head instead of one launch, and host
synchronization where a kernel reads row counts on the device, so the engine runs its decode steps without CUDA graphs here."""
import torch

BF = torch.bfloat16


def _rnd(x):
    return x.to(BF).float()


def qkv(P, slot, pos, qw, kw, H, Hk, d, norm, norm_single, eps, dst, cos, sin, cos2, sin2, mask, cfg, qscale=None):
    """Packed QKV (rows, (H + 2 Hk) d) -> QK norm, rotations and layouts of every output (fused_args.h, Out)."""
    R = P.shape[0]
    Ph = d // 2
    srcs = []
    for src, heads, base in ((0, H, 0), (1, Hk, H * d), (2, Hk, (H + Hk) * d)):
        x = P[:, base:base + heads * d].float().view(R, heads, d)
        if norm and src < 2:
            w = (qw if src == 0 else kw).float()
            if norm == 2:                                      # over the whole projection
                g = torch.rsqrt(x.pow(2).reshape(R, -1).mean(-1) + eps)[:, None, None]
                w = w.view(heads, d)
            else:
                g = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
            x = _rnd((x * g if norm_single else _rnd(x * g)) * w)
        if src == 0 and qscale is not None:
            x = _rnd(x * qscale.float()[:, None, None])
        srcs.append(x)
    pos_l = pos.long()
    slot_l = slot.long()
    for o in range(len(dst)):
        src, period, row_off, rep, plane0, row_max = cfg[6 * o:6 * o + 6]
        t = dst[o]
        x = srcs[src]
        if rep > 1:
            x = x.repeat_interleave(rep, 1)
        heads = x.shape[1]
        a, b = x[..., :Ph], x[..., Ph:]
        if cos[o] is not None:
            def table(c, s):
                if c.dim() == 2:
                    return c[pos_l][:, None, :], s[pos_l][:, None, :]
                return c[None, None, :], s[None, None, :]
            cs, sn = table(cos[o], sin[o])
            if mask[o] is not None:
                m = mask[o].bool()
                m = m.view(1, heads, Ph) if m.dim() == 2 else m.view(1, 1, Ph)
                if cos2[o] is not None:
                    c2, s2 = table(cos2[o], sin2[o])
                else:
                    c2, s2 = torch.ones_like(cs), torch.zeros_like(sn)
                cs, sn = torch.where(m, cs, c2), torch.where(m, sn, s2)
            if norm_single:
                a1, a2 = a * cs - b * sn, b * cs + a * sn
            else:
                a1, a2 = _rnd(a * cs) - _rnd(b * sn), _rnd(b * cs) + _rnd(a * sn)
        else:
            a1, a2 = a, b
        if plane0 == 0 and t.shape[3] == d:
            val = torch.cat([a1, a2], -1)
        else:                                                  # compact layout: planes from plane0, then the zero pad
            w = Ph - plane0
            val = torch.zeros(R, heads, t.shape[3], device=P.device)
            val[..., :w] = a1[..., plane0:]
            val[..., w:2 * w] = a2[..., plane0:]
        rowi = torch.zeros_like(pos_l) if row_off < 0 else pos_l - row_off
        if period:
            rowi = rowi % period
        keep = torch.ones(R, dtype=torch.bool, device=P.device) if not row_max else rowi < row_max
        if not bool(keep.all()):
            idx = keep.nonzero()[:, 0]
            t[slot_l[idx], rowi[idx]] = val[idx].to(t.dtype)
        else:
            t[slot_l, rowi] = val.to(t.dtype)


def combine(h, y, x, w, mode, norm_single, eps):
    """mode 0: h += y (if y), x = RMSNorm(h) (if x and w).  mode 1: h += RMSNorm(y)."""
    if mode == 0:
        if y is not None:
            h.copy_((h.float() + y.float()).to(BF))
        v = h.float()
    else:
        v = y.float()
    if w is None:
        return
    g = torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    v = v * g
    if not norm_single:
        v = _rnd(v)
    v = v * w.float()
    if mode == 0:
        if x is not None:
            x.copy_(v.to(BF))
    else:
        h.copy_((_rnd(v) + h.float()).to(BF))


def merge(os, lses, counts, out, H, d, S):
    """Log-sum-exp merge of attention passes: os (rows, H, d) each, lses (B, H, S) float32, counts (rows,) int32 or None (0: the pass
    has no key for that row), out (rows, H d)."""
    rows = out.shape[0]
    B = rows // S
    ls = []
    for lse, c in zip(lses, counts):
        l = lse.float().reshape(B, H, S).permute(0, 2, 1).reshape(rows, H)     # read flat as the kernel does; row = b * S + s
        if c is not None:
            l = torch.where((c > 0)[:, None], l, torch.full_like(l, -3.4e38))
        ls.append(l)
    L = torch.stack(ls)                                         # (n, rows, H)
    mx = L.max(0).values
    W = torch.where(L > -3.0e38, torch.exp(L - mx[None]), torch.zeros_like(L))
    tot = W.sum(0)
    acc = sum(torch.where(W[p][..., None] > 0, W[p][..., None] * os[p].reshape(rows, H, d).float(), 0.0) for p in range(len(os)))   # a pass
    # without keys is skipped, not weighted by 0: its output may hold NaN
    out.copy_((acc / tot[..., None]).reshape(rows, H * d).to(BF))


def gate(gu, out, act=0):
    """out = up * act(gate), the activation rounded to bf16 first: gu (rows, 2 M) = [gate | up].  act 0: SiLU, 1: GeLU (tanh)."""
    M = out.shape[1]
    g, u = gu[:, :M].float(), gu[:, M:].float()
    a = torch.nn.functional.gelu(g, approximate="tanh") if act == 1 else g / (1.0 + torch.exp(-g))
    out.copy_((u * _rnd(a)).to(BF))


def copy_rows(src, dst, slot, first, n, max_rows, period, src_fixed):
    """Rows [first[e], n[e]) of src[e] (src[0] if src_fixed) into dst[slot[e]], at row % period when period > 0."""
    for e, (s, f, m) in enumerate(zip(slot.tolist(), first.tolist(), n.tolist())):
        if m <= f:
            continue
        rows = torch.arange(f, m, device=dst.device)
        se = 0 if src_fixed else e
        dst[s, rows % period if period else rows] = src[se, f:m]
