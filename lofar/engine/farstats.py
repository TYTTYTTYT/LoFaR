"""Far-field sample statistics of the LoFaR calibration.  Every statistic is taken over n_sample evenly spaced far content keys
among the first nv of them; a row with N far keys uses nv = stat_nvalid(N), so that consecutive rows share one sample and the rule
is causal and the same in prefill and decode."""
import torch

STAT_BLOCK = 512
STAT_FINE = 64


def stat_nvalid(n_far):
    f = n_far.long().clamp(min=1)
    return torch.where(f < STAT_FINE, f, torch.where(f < STAT_BLOCK, f // STAT_FINE * STAT_FINE, f // STAT_BLOCK * STAT_BLOCK))


def row_groups(n_valid, c):
    """[(r0, r1, nv)]: row ranges sharing one sample size; a one-element tensor stays on the device (decode, graph safe)."""
    if n_valid.numel() == 1:
        return [(0, c, n_valid.reshape(()))]
    vals, counts = torch.unique_consecutive(n_valid, return_counts=True)
    out, r = [], 0
    for v, k in zip(vals.tolist(), counts.tolist()):
        out.append((r, r + k, v))
        r += k
    return out


def sample_keys(K_far, n_sample, nv):
    j = torch.arange(n_sample, device=K_far.device)
    idx = ((j * nv) // n_sample).clamp(max=K_far.shape[0] - 1).long()
    return K_far.index_select(0, idx)


def far_stats(q_far, K_far, n_valid, n_sample=2048):
    """(mean, sd) per (row, head) of the raw scores q_far . K_far: q_far (c, H, dq), K_far (n, Hk, dq)."""
    H, Hk = q_far.shape[1], K_far.shape[1]
    mus, sds = [], []
    for r0, r1, nv in row_groups(n_valid, q_far.shape[0]):
        Ks = sample_keys(K_far, n_sample, nv).float().repeat_interleave(H // Hk, dim=1)
        s = torch.einsum("chd,nhd->chn", q_far[r0:r1].float(), Ks)
        mus.append(s.mean(-1))
        sds.append(s.std(-1))
    return (mus[0], sds[0]) if len(mus) == 1 else (torch.cat(mus), torch.cat(sds))


def sink_ref(q_sink, K_sink, rows=4096):
    """Per (row, head) maximum raw score over the sink keys, (c, H); computed in row blocks."""
    H, Hk = q_sink.shape[1], K_sink.shape[1]
    Kr = K_sink.float().repeat_interleave(H // Hk, dim=1)
    if q_sink.shape[0] <= rows:
        return torch.einsum("chd,nhd->chn", q_sink.float(), Kr).amax(-1)
    return torch.cat([torch.einsum("chd,nhd->chn", q_sink[r:r + rows].float(), Kr).amax(-1) for r in range(0, q_sink.shape[0], rows)])
