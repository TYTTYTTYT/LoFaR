"""Numbers of record of the engine: mean NLL along a real text and greedy tokens, every method on the reference models.  The test
compares the engine with the record, so a change that moves a result shows here.
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_golden.py [--write] [--models ...]
Each GPU model has its own record (golden/engine.json: H200): on another GPU cuBLAS picks other kernels for the small products of a
decode step, so greedy tokens at near ties differ even where the mean NLL agrees.  A GPU without a record of its own is compared
with the H200 one."""
import argparse
import json
import os
import re

import torch
from transformers import AutoTokenizer

from lofar.model.spec import snapshot
from lofar.engine.engine import Engine
from lofar.engine.generate import Generator
from lofar.eval.benchmarks import perplexity as pp
from lofar.methods import build
from lofar.methods.options import resolve
from lofar.model.registry import entry

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")


def fast_path():
    """True on the fast decode path (LOFAR_GEMV or LOFAR_FUSED_DECODE on; the default with FA3): its sums run in another order than on
    the cuBLAS path, so a greedy token at a near tie can differ (mean NLL identical) and each path has its own records."""
    from lofar.engine.engine import GEMV
    from lofar.engine.pin import FUSED_DECODE
    return GEMV or FUSED_DECODE


def record_file(gpu, fast=None):
    """The record of a GPU model: engine.json for the H200, engine_<model>.json for any other; with _fast before
    .json for the fast decode path (records of the cuBLAS path: LOFAR_GEMV=0 LOFAR_FUSED_DECODE=0)."""
    fast = fast_path() if fast is None else fast
    if "A100" in gpu and "80GB" in gpu:                 # PCIe and SXM4: one chip (GA100), the same kernels and numbers
        gpu = "NVIDIA A100-SXM4-80GB"
    base = "engine" if "H200" in gpu else "engine_" + re.sub(r"[^a-z0-9]+", "_", gpu.lower()).strip("_")
    return os.path.join(HERE, base + ("_fast" if fast else "") + ".json")
METHODS = {"qwen3-8b": "plain,rerope,selfextend,dpe,dca,ntk,jetlong,lofar", "llama3-8b-instruct": "plain,rerope,selfextend,dpe,dca,ntk,jetlong,lofar",
           "olmo2-7b-instruct": "plain,rerope,selfextend,dpe,dca,ntk,jetlong",
           "qwen3-30b-a3b": "plain,rerope,selfextend,dpe,dca,ntk,jetlong,lofar"}    # MoE
TEST_RECIPES = {"qwen3-8b": dict(L_c=8192, cf=38, logn_c=5.0),        # the recipes the records were made with: the test holds the
                                                                     # runtime, not the recipe
                "qwen3-30b-a3b": dict(L_c=8192, cf=38, logn_c=5.0),   # the values of Qwen3-8B, to hold the runtime on MoE
                "llama3-8b-instruct": dict(L_c=1536, cf=33, logn_c=0.5, pivot_delta=0.0, sink_delta=0.0, sink_ref="auto", sink_ref_k=1.0, row_adapt=0.5,
                                           pivot_ref="sink", pivot_sel="neff", neff_thr=100.0)}
NLL_TOL = 2e-4                     # mean NLL; a change of driver or cuBLAS may move single values, not the mean.  Greedy tokens must match
                                   # on the same driver; after a driver update a near tie may flip, then look at the tokens and record again

p = argparse.ArgumentParser()
p.add_argument("--write", action="store_true")
p.add_argument("--models", default="qwen3-8b,llama3-8b-instruct,olmo2-7b-instruct", help=f"of {', '.join(METHODS)}")
p.add_argument("--Ts", default="3000,40000")
p.add_argument("--new", type=int, default=16)
p.add_argument("--arena", type=float, default=40.0)
a = p.parse_args()
FILE = record_file(torch.cuda.get_device_name(0))
if not a.write and not os.path.exists(FILE):
    print(f"no record for {torch.cuda.get_device_name(0)}: comparing with the H200 record (greedy tokens at near ties may differ)", flush=True)
    FILE = record_file("H200")
print(f"record: {os.path.relpath(FILE, HERE)}", flush=True)
gold = json.load(open(FILE)) if os.path.exists(FILE) else {}
Ts = [int(x) for x in a.Ts.split(",")]
bad = 0
for model in a.models.split(","):
    tok = AutoTokenizer.from_pretrained(snapshot(entry(model).repo))
    eng = Engine(model, arena_gb=a.arena)
    ids = pp.stream_ids(tok, max(Ts) + 1, 0)
    for name in METHODS[model].split(","):
        opts = {"recipe": TEST_RECIPES[model]} if name == "lofar" and model in TEST_RECIPES else {}
        m = build(name, eng, resolve(name, eng, opts))
        for T in Ts:
            eng.release([0] * len(eng.shards))
            g = Generator(eng, m, tok, ())
            nll = float(g.forward(ids[:T], nll=True).mean())
            toks, _ = g.generate_one(ids[:T], a.new)
            key = f"{model}/{name}/{T}"
            if a.write:
                gold[key] = dict(nll=nll, tokens=toks)
                print(f"{key}: {nll:.5f}", flush=True)
                continue
            same = sum(x == y for x, y in zip(toks, gold[key]["tokens"]))
            print(f"{key}: mean NLL {nll:.5f} (record {gold[key]['nll']:.5f}), {same}/{len(toks)} tokens as recorded", flush=True)
            bad += abs(nll - gold[key]["nll"]) >= NLL_TOL or same != len(gold[key]["tokens"])
    del eng, g, m
    torch.cuda.empty_cache()
if a.write:
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    json.dump(gold, open(FILE, "w"), indent=0)
assert bad == 0, f"{bad} cases moved"
print("engine at its numbers of record", flush=True)
