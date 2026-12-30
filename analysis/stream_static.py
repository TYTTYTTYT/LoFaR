"""Summary of tools/stream_static.py stats by DuoAttention gate group.  python analysis/stream_static.py [model ...]
Reads $LOFAR_OUT/stream_static/stats_<model>.npz and the gates of $LOFAR_OUT/heads/<model>/duoq, prints one line per gate group and
writes the per-head numbers to stream_static/summary_<model>.npz."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lofar.heads import duo  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

SS = f"{OUTPUTS}/stream_static"


def load(model):
    z = np.load(f"{SS}/stats_{model}.npz")
    g = duo.load(f"{OUTPUTS}/heads/{model}/duoq")
    return z, g


def per_head(z):
    lag = z["lag"].mean(0)                         # (layers, 3, H, NEAR): mean over windows
    lag = lag.transpose(0, 2, 1, 3)                # (layers, H, 3, NEAR)
    r = lag.sum(2)                                 # the static profile r(d)
    d = np.arange(r.shape[-1])
    rc = r - r.mean(-1, keepdims=True)
    var = (rc ** 2).mean(-1)
    share = ((lag - lag.mean(-1, keepdims=True)) * rc[:, :, None]).mean(-1) / np.maximum(var[..., None], 1e-12)   # (layers, H, 3), sums to 1
    C, inv, scale = z["C"].mean(0), z["inv"], float(z["scale"])                 # (layers, H, planes)
    ran = scale * np.real(C[..., None] * np.exp(1j * inv[None, None, :, None] * d[None, None, None])).sum(2)
    corr = np.array([[np.corrcoef(ran[l, h], r[l, h])[0, 1] for h in range(r.shape[1])] for l in range(r.shape[0])])
    pbar = z["pbar"].mean(0)                       # (layers, H, NEAR)
    return dict(r2=z["r2"].mean(0), tv=z["tv"].mean(0), near=z["near"].mean(0), share=share, corr=corr, std=np.sqrt(var),
                peak=r.max(-1) - np.median(r, -1), argmax=r.argmax(-1), p4=pbar[..., :5].sum(-1), p1=pbar[..., 1],
                ent=-(pbar * np.log(np.maximum(pbar, 1e-30))).sum(-1))


def main(models):
    for model in models:
        z, g = load(model)
        s = per_head(z)
        grp = z["group"]
        print(f"== {model}: planes fast {int((grp == 0).sum())}, mid {int((grp == 1).sum())}, slow {int((grp == 2).sum())}; {z['lag'].shape[0]} windows of {int(z['T'])} tokens, nearest {int(z['near_keys'])} keys")
        sets = [("gate = 0 (strongest streaming)", g <= 1e-6), ("0 < gate < median", (g > 1e-6) & (g < np.median(g))),
                ("median <= gate < 1", (g >= np.median(g)) & (g < 0.9999)), ("gate = 1 (strongest retrieval)", g >= 0.9999)]
        md = lambda x, sel: float(np.median(x[sel]))
        print(f"  {'':32s} heads | lag explains (R2) median, share > 0.5 | TV to the mean profile | mass on nearest 256 | lag profile from fast / mid / slow bands | closed form corr | r(d) spread (nats) | mean attention at d <= 4")
        for name, sel in sets:
            print(f"  {name:32s} {int(sel.sum()):5d} | {md(s['r2'], sel):.2f}, {100 * (s['r2'][sel] > .5).mean():3.0f}% | {md(s['tv'], sel):.2f} | {md(s['near'], sel):.2f} | "
                  f"{md(s['share'][..., 0], sel):.2f} / {md(s['share'][..., 1], sel):.2f} / {md(s['share'][..., 2], sel):.2f} | {md(s['corr'], sel):.2f} | {md(s['std'], sel):.2f} | {md(s['p4'], sel):.2f}")
        # heads that are static and local: lag explains more than half of the near logits and most attention is near
        stat = (s["r2"] > 0.5)
        print("  static heads (lag explains > 50% of the near logits):", int(stat.sum()), "of", stat.size,
              "| by group:", [f"{100 * stat[sel].mean():.0f}%" for _, sel in sets],
              "| of the static heads, gate 0:", f"{100 * (stat & sets[0][1]).sum() / max(stat.sum(), 1):.0f}%", "gate 1:", f"{100 * (stat & sets[3][1]).sum() / max(stat.sum(), 1):.0f}%")
        loc = stat & (s["near"] > 0.5)
        print("  static and local (also > 50% of all attention on the nearest 256):", int(loc.sum()), "| by group:", [f"{100 * loc[sel].mean():.0f}%" for _, sel in sets],
              "| their lag profile from fast / mid / slow:", [round(float(np.median(s["share"][..., i][loc])), 2) for i in range(3)], "| closed-form corr", round(float(np.median(s["corr"][loc])), 2),
              "| argmax lag counts:", dict(zip(*np.unique(s["argmax"][loc], return_counts=True)))if loc.sum() else {})
        np.savez(f"{SS}/summary_{model}.npz", gate=g, **s)


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3-8b", "qwen3-4b"])
