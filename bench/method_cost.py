"""Cost of the eight methods of a model at their settings (lofar.settings) with the same engine on one GPU, for the accuracy-cost
figure (analysis/fig_pareto.py): one prompt of T tokens at batch 1 (a held-out PG-19 window), prefill seconds and decode
milliseconds per token over `--new` greedy tokens without stopping, and the keys and values the engine stores for the prompt
(lofar.engine.capacity.kv_bytes, GB).  Each method runs once to warm up (tables, graphs) and then --reps times; the medians are kept.
Run one measurement at a time on an otherwise idle machine: LoFaR launches several times as many kernels as a plain cache (near,
sink and far passes and their merges), so CPU contention from other jobs slows it more than the baselines; the host load average is
recorded.  One engine per process: a YaRN factor is an engine setting, so the YaRN column runs in a child process of its own.

    CUDA_VISIBLE_DEVICES=N python bench/method_cost.py run --model qwen3-8b [--out FILE] [--T 131072 --new 128 --reps 3]

Output: <results root>/cost/<model>_T<T>.json, one entry per method tag; a tag that the file already holds is not measured again."""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lofar import settings  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402


def specs(model):
    """The run spec of every column of a model's settings, with the column (key) and the method tag."""
    return [dict(settings.spec(model, c), key=c, tag=settings.PAPER[model][c]) for c in settings.COLUMNS]


def run_group(specs, T, new, out, reps=3):
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    from lofar.engine.capacity import heap_gb, kv_bytes
    from lofar.engine.engine import Engine
    from lofar.engine.generate import Generator
    from lofar.eval.benchmarks.perplexity import HELDOUT16, stream_ids
    from lofar.eval.run import method_tag
    from lofar.methods import build
    from lofar.methods.options import resolve
    from lofar.model.spec import snapshot
    model, yarn = specs[0]["model"], specs[0].get("yarn", 0.0)
    t0 = time.time()
    eng = Engine(model, yarn=yarn, heap_gb=heap_gb(T + new))
    tok = AutoTokenizer.from_pretrained(snapshot(eng.entry.repo))
    ids = stream_ids(tok, T, 0, n_books=max(1, -(-T // 150000)), books=HELDOUT16)[:T]      # a held-out book has over 150k tokens: one for 128k
    print(f"[cost] {model} yarn {yarn}: engine in {time.time() - t0:.0f}s, prompt {len(ids)} tokens", flush=True)
    res = json.load(open(out)) if os.path.exists(out) else {}
    for sp in specs:
        assert method_tag(sp) == sp["tag"], (method_tag(sp), sp["tag"])
        if sp["tag"] in res:
            continue
        method = build(sp["method"], eng, resolve(sp["method"], eng, sp.get("options", {})))
        g = Generator(eng, method, tok, (), cq=32768)
        runs = []
        for _ in range(reps + 1):
            torch.cuda.synchronize()
            _, info = g.generate_one(ids, new, eos=())
            torch.cuda.synchronize()
            runs.append(info)
        pre = [r["prefill_s"] for r in runs[1:]]
        dec = [r["decode_s"] / max(r["n_gen"] - 1, 1) * 1e3 for r in runs[1:]]
        rows = -(-(T + new) // 16384) * 16384
        res[sp["tag"]] = dict(key=sp["key"], model=model, T=len(ids), new=runs[-1]["n_gen"], prefill_s=round(float(np.median(pre)), 3),
                              decode_ms=round(float(np.median(dec)), 2), prefill_runs=[round(x, 3) for x in pre],
                              decode_runs=[round(x, 2) for x in dec], warm_prefill_s=round(runs[0]["prefill_s"], 3),
                              kv_gb=round(kv_bytes(method, eng.a, rows) / 2**30, 3), load_avg=round(os.getloadavg()[0], 1),
                              gpu=torch.cuda.get_device_name())
        r = res[sp["tag"]]
        print(f"[cost] {sp['key']:7s} {sp['tag']}: prefill {r['prefill_s']}s {r['prefill_runs']}, decode {r['decode_ms']} ms/token "
              f"{r['decode_runs']}, keys and values {r['kv_gb']} GB, load {r['load_avg']}", flush=True)
        json.dump(res, open(out + ".tmp", "w"), indent=1)
        os.replace(out + ".tmp", out)
        g.dec.clear()                            # the decoders' buffers go back to the engine's arena before the next method
        eng.release(g.base)
        del g, method
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--model", required=True, choices=settings.MODELS)
    s.add_argument("--out", default="", help="default: <results root>/cost/<model>_T<T>.json")
    s.add_argument("--T", type=int, default=131072)
    s.add_argument("--new", type=int, default=128)
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--group", type=float, default=None, help="internal: run only the specs of this YaRN factor")
    a = p.parse_args()
    out = a.out or f"{OUTPUTS}/cost/{a.model}_T{a.T}.json"
    todo = specs(a.model)
    if a.group is not None:
        run_group([sp for sp in todo if sp.get("yarn", 0.0) == a.group], a.T, a.new, out, a.reps)
        return
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for y in sorted({sp.get("yarn", 0.0) for sp in todo}):                         # one engine per process
        subprocess.run([sys.executable, os.path.abspath(__file__), "run", "--model", a.model, "--out", out, "--T", str(a.T),
                        "--new", str(a.new), "--reps", str(a.reps), "--group", str(y)], check=True)


if __name__ == "__main__":
    main()
