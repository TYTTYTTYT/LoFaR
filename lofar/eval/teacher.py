"""Teacher-forced runs on the GPU: perplexity along a book stream, passkey retrieval, the passkey length sweep.  Result files are
laid out by eval/benchmarks/perplexity.py and passkey.py."""
import json
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from lofar.model.spec import snapshot
from lofar.engine.capacity import heap_gb
from lofar.engine.engine import Engine
from lofar.engine.generate import Generator
from lofar.eval.benchmarks import passkey as pk
from lofar.eval.benchmarks import perplexity as pp
from lofar.methods import build as build_method
from lofar.methods.options import resolve


def load(spec, rows=4194304):
    eng = Engine(spec["model"], arena_gb=spec.get("arena_gb"), yarn=spec.get("yarn", 0.0), heap_gb=heap_gb(rows), devices=spec.get("devices"))
    method = build_method(spec["method"], eng, resolve(spec["method"], eng, spec.get("options", {})))
    tok = AutoTokenizer.from_pretrained(snapshot(eng.entry.repo))
    return eng, method, tok, Generator(eng, method, tok, (), cq=spec.get("cq", 32768))


def nll(spec, T, streams=1, stream0=0, root=None, books=pp.XLONG):
    from lofar.eval.run import method_tag
    tag = method_tag(spec)
    out = pp.out_dir(spec["model"], root) if root else pp.out_dir(spec["model"])
    os.makedirs(out, exist_ok=True)
    paths = {s: pp.result_path(out, spec["model"], T, tag, s) for s in range(stream0, stream0 + streams)}
    todo = [s for s, p in paths.items() if not os.path.exists(p)]
    if not todo:
        return
    eng, method, tok, g = load(spec, T)
    for s in todo:
        path = paths[s]
        ids = pp.disjoint_ids(tok, T, s, books) if books == pp.TEST89 else pp.stream_ids(tok, T, s, books=books)
        t0 = time.time()
        x = g.forward(ids, nll=True)
        torch.save({"nll": x.cpu(), "T": T, "stream": s}, path + ".tmp")
        os.replace(path + ".tmp", path)                    # a killed run must not leave a file that counts as done
        print(f"stream {s} ({time.time() - t0:.0f}s): " + "  ".join(f"{k} {v:.2f}" for k, v in pp.summary(x.cpu(), T).items()), flush=True)


def passkey(spec, L, D, n, seed=0, root=None, g_loaded=None):
    eng, method, tok, g = g_loaded or load(spec)
    out = pk.out_dir(spec["model"], root) if root else pk.out_dir(spec["model"])
    os.makedirs(out, exist_ok=True)
    path = pk.result_path(out, spec["model"], method.tag(), L, D)
    res = pk.read_result(path, L, D)
    for i, key in enumerate(pk.keys(seed, n)):
        if i < len(res["samples"]):
            continue
        ids, ans = pk.sample(tok, L, D, key, seed, i)
        t0 = time.time()
        lg = g.forward(list(ids) + list(ans), keep_last=len(ans) + 1, T_prompt=len(ids))[:-1].cpu().numpy()
        ok, x = pk.score_logits(lg, ans)
        res["samples"].append({"key": key, "ok": ok, "nll": x, "sec": time.time() - t0})
        with open(path + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(path + ".tmp", path)
        print(f"passkey L={L} D={D} sample {i}: ok {ok} answer NLL {x:.2f} ({time.time() - t0:.0f}s)", flush=True)
    return res


def sweep(spec, root=None):
    """Lengths from 2 x train upward, three depths, until fewer than half of the samples are right."""
    loaded = load(spec)
    train = loaded[0].entry.train
    for L, n in pk.sweep_lengths(train):
        ok, tot = 0, 0
        for D in pk.depths(L):
            r = passkey(spec, L, D, n, root=root, g_loaded=loaded)
            ok += sum(s["ok"] for s in r["samples"])
            tot += len(r["samples"])
        print(f"[sweep] L={L}: {ok}/{tot}", flush=True)
        if pk.stop_sweep(ok, tot):
            break
