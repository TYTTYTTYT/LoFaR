"""A model spread over GPUs against the same model on one GPU: bit-identical logits, prefill and decode, every method.  Same kernels on the
same numbers, so anything short of equality is a bug in the hand-over between shards.
  CUDA_VISIBLE_DEVICES=N,M PYTHONPATH=. python tests/test_shards.py --model qwen3-0.6b"""
import argparse
import gc

import numpy as np
import torch
from transformers import AutoTokenizer

from lofar.model.spec import snapshot
from lofar.engine.engine import Engine
from lofar.engine.generate import Generator
from lofar.eval.benchmarks import perplexity as pp
from lofar.methods import build
from lofar.methods.options import resolve

METHODS = ("plain", "rerope", "selfextend", "dpe", "dca", "ntk", "jetlong", "lofar")

p = argparse.ArgumentParser()
p.add_argument("--model", default="qwen3-0.6b")
p.add_argument("--methods", default=",".join(METHODS))
p.add_argument("--Ts", default="3000,70000")
p.add_argument("--new", type=int, default=24)
p.add_argument("--arena", type=float, default=24.0)
p.add_argument("--recipe", default='{"L_c": 8192, "cf": 38, "logn_c": 5.0}')
a = p.parse_args()
import json
Ts = [int(x) for x in a.Ts.split(",")]
tok = AutoTokenizer.from_pretrained(snapshot(__import__("lofar.model.registry", fromlist=["entry"]).entry(a.model).repo))
ids = pp.stream_ids(tok, max(Ts) + 2 * a.new, 0, books=pp.XLONG30)


def run(devices):
    eng = Engine(a.model, arena_gb=a.arena / len(devices) + 1.0, devices=devices)
    out = {}
    for name in a.methods.split(","):
        opts = {"recipe": json.loads(a.recipe)} if name == "lofar" else {}
        m = build(name, eng, resolve(name, eng, opts))
        for T in Ts:
            eng.release([0] * len(eng.shards))
            g = Generator(eng, m, tok, ())
            force = ids[T:T + a.new]
            toks, info, lg = g.generate_one(ids[:T], a.new, keep_logits=True, sample=(lambda z, it=iter(force): next(it)))
            n = g.forward(ids[:T], nll=True).cpu()
            out[name, T] = (torch.stack(lg), n, toks, info)
        reqs = [dict(id=i, ids=ids[:900] + ids[1000 + 37 * i:1200 + 53 * i], max_new=12, stop=[]) for i in range(6)]    # a shared prefix, then their own text
        reqs += [dict(id=6 + i, ids=ids[5000 + i * 700:5300 + i * 500], max_new=12, stop=[]) for i in range(4)]
        eng.release([0] * len(eng.shards))
        g = Generator(eng, m, tok, (), batch=8)
        out[name, "batch"] = {r["id"]: t for r, t, _ in g.generate(reqs)}
        print(f"  {name:11s} done on {len(devices)} GPU(s)", flush=True)
    del g, eng, m
    gc.collect()
    torch.cuda.empty_cache()
    return out


n = torch.cuda.device_count()
assert n > 1, "needs at least two visible GPUs"
one = run(["cuda:0"])
many = run([f"cuda:{i}" for i in range(n)])
bad = 0
for key, v in one.items():
    if key[1] == "batch":
        same = v == many[key]
        print(f"{key[0]:11s} batch and shared prefix: tokens {'identical' if same else 'DIFFER'}", flush=True)
        bad += not same
        continue
    lg, nll, toks, info = v
    lg2, nll2, toks2, info2 = many[key]
    same = torch.equal(lg, lg2) and torch.equal(nll, nll2) and toks == toks2
    print(f"{key[0]:11s} T={key[1]}: logits and perplexity {'identical' if same else 'DIFFER'} on {n} GPUs; next-token gap {(lg - lg2).abs().max():.4f}, "
          f"nll gap {(nll - nll2).abs().max():.5f}; prefill {info['prefill_s']:.2f}s -> {info2['prefill_s']:.2f}s, decode {info['decode_s']:.2f}s -> {info2['decode_s']:.2f}s", flush=True)
    bad += not same
assert bad == 0, f"{bad} cases differ"
print("shards identical to one GPU", flush=True)
