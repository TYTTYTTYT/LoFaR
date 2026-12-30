"""A key layout read at bounded lag may be kept as a window in forward(): bit-identical to full buffers, chunks smaller and larger than
the window.  With --stored FILE (a torch file whose "nll" is a reference per-token NLL of rerope on the same stream), the engine's NLL
on the same tokens must agree with it in the mean (causal rows only).
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_window.py --model olmo2-7b-instruct"""
import argparse
import os

import torch
from transformers import AutoTokenizer

from lofar.model.spec import snapshot
from lofar.engine.engine import Engine
from lofar.engine.generate import Generator
from lofar.eval.benchmarks import perplexity as pp
from lofar.methods import build
from lofar.methods.options import resolve

p = argparse.ArgumentParser()
p.add_argument("--model", default="olmo2-7b-instruct")
p.add_argument("--stored", default="", help="reference NLL file of rerope, xlong30 stream")
a = p.parse_args()
eng = Engine(a.model, arena_gb=30)
tok = AutoTokenizer.from_pretrained(snapshot(eng.entry.repo))
ids = pp.stream_ids(tok, 2097152, 0, books=pp.XLONG30)
base = eng.arena.mark()
for name in ("rerope", "jetlong", "selfextend"):             # the methods with a layout read at bounded lag
    m = build(name, eng, resolve(name, eng, {}))
    for T, cq in ((5000, 512), (9000, 2048), (70000, 32768)):
        eng.arena.release(base)
        g = Generator(eng, m, tok, (), cq=cq)
        w = g.forward(ids[:T], nll=True).cpu()
        g.window_keys = False
        f = g.forward(ids[:T], nll=True).cpu()
        same = torch.equal(w, f)
        print(f"{name:11s} T={T} cq={cq}: mean NLL {w.mean():.5f}, window identical to full buffers: {same}", flush=True)
        assert same, name
from lofar.engine.pin import PinRun                        # the pinned runtime: its one-after-the-other prefill with one shared window
from lofar.methods.lofar import RECIPES
if a.model in RECIPES:
    m = build("lofar", eng, resolve("lofar", eng, {}))
    for T, cq in ((5000, 512), (9000, 2048), (70000, 32768)):
        eng.arena.release(base)
        g = Generator(eng, m, tok, (), cq=cq)
        PinRun.shared_window = True
        w = g.forward(ids[:T], nll=True).cpu()
        PinRun.shared_window = False
        f = g.forward(ids[:T], nll=True).cpu()
        same = torch.equal(w, f)
        print(f"lofar     T={T} cq={cq}: mean NLL {w.mean():.5f}, shared window identical to full buffers: {same}", flush=True)
        assert same, "lofar"
if a.stored and os.path.exists(a.stored):
    eng.arena.release(base)
    m = build("rerope", eng, resolve("rerope", eng, {}))
    old = torch.load(a.stored, weights_only=False)["nll"]
    T = 70000
    n = Generator(eng, m, tok, ()).forward(ids[:T], nll=True).cpu()
    o = old[:T - 1]
    d = n - o
    print(f"stored reference on the same tokens: mean {o.mean():.5f} new {n.mean():.5f} diff {d.mean():+.5f} +- {d.std() / len(d) ** .5:.5f}, max |diff| {d.abs().max():.3f}", flush=True)
    assert abs(d.mean()) < 0.002
print("window tests passed", flush=True)
