"""Top the 4-needle NIAH cells (no hint) of the paper's methods up to N items per length (default 100).

  python tools/niah_topup.py --model olmo2-7b-instruct --cols lofar,rerope --lens 262144,524288 --gpus 0,1,2,3 [--n 100]

Settings: the model's tags of lofar.settings.PAPER, one per column (lofar, yarn, ntk, se, dpe, jl, rerope, dca), each run with the spec
that lofar.settings.spec_of gives for it.  Items: niah4 with LOFAR_N4_N = n; seeds 0..n-1 are fixed per (length, index), so the first 20
are the items of a default run and every method gets the same ones.
One length at a time (min/max_tokens on the nominal length T), shortest first; results go to <root>/bench/niah4<sfx>/<tag>/ as every run's,
and the items already there do not run again (with another --root, copy a cell's results_*.jsonl and its .options.json there first).
A length outside the model's list (4096, or 8192 / 16384 for Qwen3) is added to it for this run (LOFAR_N4_LENS)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--cols", required=True, help="columns of lofar.settings.PAPER: lofar,yarn,...")
    ap.add_argument("--lens", required=True, help="nominal lengths, e.g. 262144,524288,1048576")
    ap.add_argument("--gpus", default="0"); ap.add_argument("--n", type=int, default=100); ap.add_argument("--root", default=None)
    ap.add_argument("--arena-gb", type=float, default=None, help="e.g. 115 for Gemma-2 1M (SE, DPE)")
    a = ap.parse_args()
    os.environ["LOFAR_N4_N"] = str(a.n)
    os.environ["LOFAR_N4_LENS"] = a.lens              # lengths outside the model's list (e.g. 4096) join it; the others are in it already
    from lofar.eval.run import ROOT, method_tag, run
    from lofar.settings import PAPER, spec_of
    root = a.root or ROOT
    for col in a.cols.split(","):
        tag = PAPER[a.model][col]
        spec = spec_of(a.model, tag)
        assert method_tag(spec) == tag, (method_tag(spec), tag)
        if a.arena_gb:
            spec["arena_gb"] = a.arena_gb
        for L in sorted(int(x) for x in a.lens.split(",")):
            print(f"[niah_topup] {a.model} {col} {tag} T={L}: {a.n} items on GPUs {a.gpus}", flush=True)
            try:
                run(spec, "niah4", {}, a.gpus.split(","), root, min_tokens=L, max_tokens=L + 100)
            except Exception as e:                       # noqa: BLE001  one failed cell (e.g. out of memory) must not stop the others
                print(f"[niah_topup] FAILED {a.model} {col} T={L}: {type(e).__name__}: {e}", flush=True)
    print("[niah_topup] done", flush=True)
