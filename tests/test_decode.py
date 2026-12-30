"""Decode against a teacher-forced prefill of the same tokens: the prefill computes every row from scratch, so it is an independent
reference.  Every method, one slot, batch with refills and a shared prefix, next-token logits.  Single logits carry bf16 noise, so the
measure is the change of the log-odds between the reference's top two tokens, and flips where the reference's margin is clear.
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_decode.py --model llama3-8b-instruct"""
import argparse
import json

import torch
from transformers import AutoTokenizer

from lofar.model.spec import snapshot
from lofar.engine.engine import Engine
from lofar.engine.generate import Generator
from lofar.eval.benchmarks import perplexity as pp
from lofar.methods import build
from lofar.methods.options import resolve
from lofar.model.registry import entry

NOISE = 1.5
NOISE_MOE = 3.0      # a router near-tie (bf16 logits, exact ties common) picks another expert, and one early flip can cascade: several
                     # layers of a decode step may choose another expert set than the reference, each moving the log-odds a little
METHODS = "plain,rerope,selfextend,dpe,dca,ntk,jetlong,lofar"


def gap(ref, z):
    v, i = ref.topk(2, -1)
    fl = z.argmax(-1) != i[..., 0]
    m_ref = v[..., 0] - v[..., 1]
    m_new = z.gather(-1, i[..., :1])[..., 0] - z.gather(-1, i[..., 1:2])[..., 0]
    return (m_ref - m_new).abs().max().item(), int(fl.sum()), int((fl & (m_ref >= NOISE)).sum())


p = argparse.ArgumentParser()
p.add_argument("--model", default="llama3-8b-instruct")
p.add_argument("--methods", default=METHODS)
p.add_argument("--n", type=int, default=16)
p.add_argument("--Ts", default="")
p.add_argument("--arena", type=float, default=60.0)
p.add_argument("--recipe", default="")
p.add_argument("--options", default="", help='per-method options, e.g. {"rerope": {"rerope_logn": 4096}}')
a = p.parse_args()
e = entry(a.model)
L0 = e.train
tok = AutoTokenizer.from_pretrained(snapshot(e.repo))
eng = Engine(a.model, arena_gb=a.arena)
if eng.a.moe:
    NOISE = NOISE_MOE
Ts = [int(x) for x in a.Ts.split(",")] if a.Ts else [300, 1000, L0 // 4 - 10, 3 * L0 // 4 - 10, L0 + 500, 2 * L0 + 3000]
stream = pp.stream_ids(tok, max(Ts) + 4 * a.n + 8, 0)
for name in a.methods.split(","):
    opts = {"recipe": json.loads(a.recipe)} if name == "lofar" and a.recipe else {}
    opts.update((json.loads(a.options) if a.options else {}).get(name, {}))
    m = build(name, eng, resolve(name, eng, opts))
    eng.release([0] * len(eng.shards))
    g = Generator(eng, m, tok, ())
    dynamic = getattr(m, "dynamic", False)
    worst, flips, clear = 0.0, 0, 0
    for T in Ts:
        ids, force = stream[:T], stream[T:T + a.n]
        it = iter(force)
        _, info, ln = g.generate_one(ids, a.n, keep_logits=True, sample=lambda z: next(it))
        if dynamic:                                  # keys of decoded rows carry their own frequencies: only the first step has a prefill to match
            ref = g.forward(ids, keep_last=1).float().cpu()
            ln = ln[:1]
        else:
            ref = g.forward(ids + force[:-1], keep_last=a.n, T_prompt=T).float().cpu()
        gp, f, c = gap(ref, torch.stack(ln))
        worst, flips, clear = max(worst, gp), flips + f, clear + c
    print(f"{name:11s} one slot: log-odds change {worst:.3f}, flips {flips} ({clear} clear) of {a.n * len(Ts)}", flush=True)
    assert worst < NOISE and clear == 0, name
    if getattr(m, "runtime", None) == "pin":              # past its window LoFaR runs one prompt at a time: no batch; its next-token path
        reqs = [dict(id=T, ids=stream[:T], max_new=0) for T in Ts]
        z = {r["id"]: l for r, l in g.logits(reqs)}
        gp = max(gap(g.forward(stream[:T], keep_last=1)[0].float().cpu(), z[T])[0] for T in Ts)
        print(f"{name:11s} next-token logits: log-odds change {gp:.3f}", flush=True)
        assert gp < NOISE, name
        continue
    if dynamic:
        continue
    short = [T for T in Ts if T <= L0 + 500]
    reqs = []
    for T in short:
        for j in range(2):
            r = dict(ids=stream[:T] + [11 + j] * 3, max_new=a.n, stop=[], T=T, j=j, force=stream[T + 8:T + 8 + a.n], trace=[])
            reqs.append(r)
    ref = {(r["T"], r["j"]): g.forward(r["ids"] + r["force"][:-1], keep_last=a.n, T_prompt=len(r["ids"])).float().cpu() for r in reqs}
    g.batch = 3
    worst, flips, clear = 0.0, 0, 0
    for r, out, info in g.generate(reqs):
        gp, f, c = gap(ref[r["T"], r["j"]], torch.stack(r["trace"]))
        worst, flips, clear = max(worst, gp), flips + f, clear + c
    print(f"{name:11s} batch and shared prefix: log-odds change {worst:.3f}, flips {flips} ({clear} clear) of {a.n * len(reqs)}", flush=True)
    assert worst < NOISE and clear == 0, name
    z = {id(r): l for r, l in g.logits(reqs)}
    gp = max(gap(ref[r["T"], r["j"]][0], z[id(r)])[0] for r in reqs)
    print(f"{name:11s} next-token logits: log-odds change {gp:.3f}", flush=True)
    assert gp < NOISE, name
print("decode agrees with the teacher-forced prefill", flush=True)
