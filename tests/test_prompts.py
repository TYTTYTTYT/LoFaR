"""What the benchmarks send to the model and how they score it.  Token ids and generation settings of every item against recorded digests
(a digest that moves means a prompt changed), then the stored predictions of finished runs through the current scorers.  CPU only;
tokenizes without the disk cache.
  PYTHONPATH=. python tests/test_prompts.py [--write]"""
import argparse
import functools
import glob
import hashlib
import json
import os
import tempfile

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from lofar.eval import benchmarks, pipeline  # noqa: E402
from lofar.eval.benchmarks.common import OUTPUTS  # noqa: E402
from lofar.model.registry import entry  # noqa: E402

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "prompts.json")
MODELS = ("qwen3-8b", "llama3-8b-instruct", "olmo2-7b-instruct")
CONFIGS = (("gsm8k", {}), ("mmlu", {}), ("math500", {}), ("humaneval", {}), ("mmlu_pro", {}), ("ruler", {"length": 131072}), ("lme", {}), ("lbv1", {}),
           ("lbv1", {"trunc": 3500}), ("lbv2", {"trunc": 120000}), ("lbv2", {"trunc": 3500}), ("ib", {"trunc": 127000, "per_task": 100}), ("niah4", {}), ("niah4", {"hint": True}))


def gen_repr(g):
    stop = None
    if g.stop_text is not None:
        stop = (type(g.stop_text).__name__, sorted((k, repr(v)) for k, v in vars(g.stop_text).items()))
    return repr((g.max_new, g.stop, stop, sorted(g.eos) if g.eos else None, g.ban_first, g.sampling))


def digest(model, name, opts):
    make = functools.partial(benchmarks.make, name, model=model, **opts)
    bench = make()
    items = bench.load()
    tokens = pipeline.tokenize(make, bench, items, entry(model).repo)
    h = hashlib.sha256()
    for it in items:
        ids, g = tokens[it["id"]]
        h.update(str(it["id"]).encode())
        h.update(np.asarray(ids, dtype=np.int32).tobytes())
        h.update(gen_repr(g).encode())
    return len(items), h.hexdigest()


def stored_scores(model, name, opts, limit=400):
    """(rows checked, rows whose stored score the current scorer does not give) over every finished run of this configuration."""
    bench = benchmarks.make(name, model=model, **opts)
    if not hasattr(bench, "out_dir"):                       # the layout of the runs under bench/; the others have their own tests of record
        return 0, []
    items = {it["id"]: it for it in bench.load()}
    root = bench.run_root(OUTPUTS, model)
    n, bad = 0, []
    for d in sorted(glob.glob(f"{root}/*")):
        if not os.path.isdir(d) or "INVALID" in " ".join(os.listdir(d)):
            continue
        tag = os.path.basename(d)
        if bench.trunc and not tag.endswith(f"_tr{bench.trunc}") or not bench.trunc and "_tr" in tag:
            continue
        rows = [r for r in bench.read_rows(OUTPUTS, model, tag.replace(f"_tr{bench.trunc}", "")) if r.get("id") in items and "pred" in r][:limit // 4]
        for r in rows:
            new = bench.score(items[r["id"]], r.get("pred_raw") or r["pred"], {k: r.get(k, 0) for k in ("prompt_len", "n_gen", "prefill_s", "decode_s")})
            n += 1
            if new["correct"] != r["correct"]:
                bad.append(f"{tag}/{r['id']}")
    return n, bad


pipeline.CACHE = tempfile.mkdtemp(prefix="lc_tokens_")
p = argparse.ArgumentParser()
p.add_argument("--write", action="store_true")
p.add_argument("--models", default=",".join(MODELS))
a = p.parse_args()
gold = json.load(open(FILE)) if os.path.exists(FILE) else {}
bad = 0
for model in a.models.split(","):
    for name, opts in CONFIGS:
        key = f"{model}/{name}/{json.dumps(opts, sort_keys=True)}"
        try:
            n, d = digest(model, name, opts)
        except FileNotFoundError as e:
            if key in gold:                                  # recorded once, so the data must be here
                raise
            print(f"{key}: no data ({e})", flush=True)
            continue
        if a.write:
            gold[key] = [n, d]
        else:
            ok = gold.get(key) == [n, d]
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {key}: {n} items", flush=True)
            m, wrong = stored_scores(model, name, opts)
            bad += len(wrong)
            if m:
                print(f"{'ok  ' if not wrong else 'FAIL'} {key}: {m} stored scores" + (f", {len(wrong)} differ, e.g. {wrong[:3]}" if wrong else ""), flush=True)
if a.write:
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    json.dump(gold, open(FILE, "w"), indent=0)
assert bad == 0, f"{bad} digests moved"
print("prompts at their digests", flush=True)
