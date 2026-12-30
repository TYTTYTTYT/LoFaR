"""attn() on FlashAttention-4 (CuTe DSL, flash-attn-4 / the fork's flash_attn/cute): the backend for Blackwell (sm_100), experimental.
Checked on Hopper (FA4's Hopper path) against tests/test_attn_ref.py; docs/KERNELS.md Section 7 lists its limits.
Contract: docs/KERNELS.md Section 2.

  - the sink modifier is a score_mod.  FA4 hands score_mod the scaled score s * scale, so b, delta and tau go in scaled units:
    s' = s - delta * clamp((b - s) / tau + 1/2, 0, 1), with 1 / tau = 1e30 for the hard step (equal to [s < b] except at s == b).
    b and delta are read per (batch, head, query row) from aux tensors.
  - v_head_div: FA4 wants as many value heads as key heads, so V is repeated per key head (a copy per call; DPE only).
  - splits: FA4's Hopper path runs one split only, so there it is always 1; on Blackwell splits is passed on, 0 taking FA4's own
    heuristic (num_splits < 1), which splits the far pass too (d 64 / dv 128) once the keys are long.  pack None lets FA4 choose."""
import functools

import torch

INV_TAU_HARD = 1e30


@functools.lru_cache(maxsize=1)
def _fa4():
    import cutlass
    import cutlass.cute as cute
    from flash_attn.cute.interface import _flash_attn_fwd

    @cute.jit
    def sink_mod(tSrS_ssa, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        """FA4 calls this on vectors of scores with the batch, head and row of each element (rows of several heads with PackGQA), so
        the per-row threshold and shift are read element by element."""
        th_t, dl_t, inv_t = aux_tensors[0], aux_tensors[1], aux_tensors[2]
        n = cute.size(tSrS_ssa.shape)
        th_v = cute.make_rmem_tensor(n, cutlass.Float32)
        dl_v = cute.make_rmem_tensor(n, cutlass.Float32)
        for j in cutlass.range_constexpr(n):
            th_v[j] = th_t[b_idx[j], h_idx[j], q_idx[j]]
            dl_v[j] = dl_t[b_idx[j], h_idx[j], q_idx[j]]
        g = (th_v.load() - tSrS_ssa) * inv_t[0] + 0.5
        g = cute.where(g < 0.0, cute.full_like(g, 0.0), g)
        g = cute.where(g > 1.0, cute.full_like(g, 1.0), g)
        return tSrS_ssa - dl_v.load() * g

    return _flash_attn_fwd, sink_mod


def attn(q, k, v, scale, causal=False, window=None, seqused_k=None, out=None, v_head_div=1, sink=None, splits=0, pack=None):
    fwd, sink_mod = _fa4()
    if v_head_div > 1:
        v = v.repeat_interleave(v_head_div, dim=2)
    wl, wr = window if window is not None else (None, None)
    kw = dict(seqused_k=seqused_k, softmax_scale=scale, causal=causal,
              window_size_left=None if wl is None or wl < 0 else wl, window_size_right=None if wr is None or wr < 0 else wr,
              num_splits=splits if torch.cuda.get_device_capability(q.device)[0] >= 10 else 1, pack_gqa=pack,
              return_lse=True, out=out)
    if sink is not None:
        b, dl, tau = sink
        # a fill on the device, not a copy from the host: decode captures this call in a CUDA graph
        inv = torch.full((1,), 1.0 / (float(tau) * scale) if tau > 0 else INV_TAU_HARD, device=q.device, dtype=torch.float32)
        kw.update(score_mod=sink_mod, aux_tensors=[(b * scale).contiguous(), (dl * scale).contiguous(), inv])
    o, lse = fwd(q, k, v, **kw)[:2]
    return o, lse
