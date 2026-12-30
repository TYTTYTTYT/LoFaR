"""Where the sink sits against the far field: for the last row of a long PG-19 prompt, per (layer, head), the sink reference (the
largest score over the sink keys) against the far keys' slow-band scores (largest, mean, standard deviation), in nats.  The pinned
runtime with the given geometry and no calibration (c = 0).

  CUDA_VISIBLE_DEVICES=N python tools/sink_ref_diag.py --model qwen3-8b --Lc 4096 --cf 36 [--T 131072] [--stream 0] [--out FILE]

Prints the median over heads of sink - far max, the share of heads whose sink is above every far key, and (sink - mean) / sd, and
saves them with the per-head values in FILE (default <results root>/sinkdiag/<model>.pt, the file of the sink-level table of
analysis/analysis_tables_extra.py).  The rows of that table, each model at its recent field and first low-frequency plane:

  python tools/sink_ref_diag.py --model llama3-8b-instruct --Lc 1024 --cf 32
  python tools/sink_ref_diag.py --model qwen3-8b --Lc 4096 --cf 36
  python tools/sink_ref_diag.py --model olmo2-7b-instruct --Lc 768 --cf 32"""
import argparse, json, os, sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lofar.engine import farstats as fs
from lofar.engine.bound import Bound
from lofar.engine.engine import Engine
from lofar.engine.pin import PinRun
from lofar.eval.benchmarks import perplexity as pp
from lofar.methods import build
from lofar.methods.options import resolve
from lofar.model.spec import snapshot
from lofar.paths import OUTPUTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--Lc", type=int, required=True); ap.add_argument("--cf", type=int, required=True)
    ap.add_argument("--T", type=int, default=131072); ap.add_argument("--stream", type=int, default=0); ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = a.out or f"{OUTPUTS}/sinkdiag/{a.model}.pt"
    eng = Engine(a.model)
    tok = AutoTokenizer.from_pretrained(snapshot(eng.entry.repo))
    m = build("lofar", eng, resolve("lofar", eng, dict(recipe=dict(L_c=a.Lc, cf=a.cf, logn_c=0.0, pivot_delta=0.0))))
    ids = pp.stream_ids(tok, a.T, a.stream, books=pp.HELDOUT16)[:a.T]
    T = len(ids)
    run = PinRun(eng, Bound(eng, m), T + 16, one_layer=False)
    rec = []
    far0 = run.far

    def far(qf, q64, Ksink, Kfar, Vfar, pos, causal, **kw):
        if int(pos[-1]) == T - 1 and kw.get("step") is None:              # the chunk that holds the prompt's last row: every far key is its
            scale = run.scale
            sink = scale * fs.sink_ref(qf[-1:], Ksink)[0]                  # (H,)
            K = Kfar[0].float()                                            # (n, Hk, 64)
            H, Hk = q64.shape[1], K.shape[1]
            q = q64[-1].float().view(Hk, H // Hk, -1)
            mx = torch.full((Hk, H // Hk), -1e30, device=K.device); s1 = torch.zeros_like(mx); s2 = torch.zeros_like(mx)
            for i in range(0, K.shape[0], 16384):
                s = scale * torch.einsum("kgd,nkd->nkg", q, K[i:i + 16384])
                mx = torch.maximum(mx, s.amax(0)); s1 += s.sum(0); s2 += (s * s).sum(0)
            n = K.shape[0]
            mu = s1 / n; sd = (s2 / n - mu * mu).clamp(min=0).sqrt()
            rec.append(dict(sink=sink.cpu(), far_max=mx.reshape(-1).cpu(), far_mean=mu.reshape(-1).cpu(), far_sd=sd.reshape(-1).cpu(), n_far=n))
        return far0(qf, q64, Ksink, Kfar, Vfar, pos, causal, **kw)

    run.far = far
    with torch.no_grad():
        run.prefill(ids, 0)
    assert len(rec) == eng.a.layers, (len(rec), eng.a.layers)
    sink = torch.stack([r["sink"] for r in rec]); fmax = torch.stack([r["far_max"] for r in rec])
    mu = torch.stack([r["far_mean"] for r in rec]); sd = torch.stack([r["far_sd"] for r in rec])
    d = sink - fmax
    res = dict(model=a.model, tag=m.tag(), T=T, n_far=rec[0]["n_far"], median_sink_minus_far_max=float(d.median()),
               quartiles=[float(x) for x in d.flatten().quantile(torch.tensor([0.25, 0.75]))], share_sink_above_all_far=float((d > 0).float().mean()),
               median_z=float(((sink - mu) / sd.clamp(min=1e-6)).median()), far_mean=float(mu.median()), far_sd=float(sd.median()), sink=float(sink.median()))
    print(json.dumps(res), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(dict(res, sink=sink, far_max=fmax, far_mean=mu, far_sd=sd), out)


if __name__ == "__main__":
    main()
