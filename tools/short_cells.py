"""The retrieval cells at or below a model's training window that the tables and figures show and the suite does not run (its passkey
sweep starts at twice the window, its 4-needle lengths of a Qwen3 model at the window), for every method column at its setting of
lofar.settings:

  passkey      8k, 16k, 32k on Qwen3-8B, 8k on Llama-3-8B-Instruct; 3 keys at each of the three depths (two of them coincide at 8k)
  4 needles    with and without the hint, 8k and 16k on Qwen3-8B, 20 items per length

    python tools/short_cells.py --model qwen3-8b --gpus 0,1,2,3 [--only passkey,niah4] [--cols lofar,rerope] [--dry]

The results join the model's other cells: <root>/<rope folder>/long/<model>_<tag>_L<L>_D<D>.json and <root>/bench/niah4[_hint]/<tag>/
(the 4-needle lengths are added to the model's list through LOFAR_N4_LENS, same run folders and item ids)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lofar.eval.suite import Job, run_suite  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402
from lofar.settings import COLUMNS, PAPER, spec  # noqa: E402

# model: (passkey lengths, 4-needle lengths)
PLAN = {"qwen3-8b": ((8192, 16384, 32768), (8192, 16384)), "llama3-8b-instruct": ((8192,), ())}


def jobs(model, cols, only):
    pk_lens, n4_lens = PLAN[model]
    out = []
    for col in cols:
        s = spec(model, col)
        kw = dict(method=s["method"], yarn=s["yarn"], options=s["options"])
        if "passkey" in only and pk_lens:
            out.append(Job(f"passkey_short/{col}", bench="passkey", bench_opts=dict(lengths=list(pk_lens), n=3), **kw))
        if "niah4" in only and n4_lens:                # every length up to the longest short one in one run, no stop rule
            for hint in (False, True):
                out.append(Job(f"niah4{'_hint' if hint else ''}_short/{col}", bench="niah4", bench_opts=dict(hint=True) if hint else {},
                               run_opts=dict(max_tokens=max(n4_lens) + 100), **kw))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(PLAN))
    p.add_argument("--gpus", default="0")
    p.add_argument("--only", default="passkey,niah4", help="comma list of passkey, niah4")
    p.add_argument("--cols", default=",".join(COLUMNS), help="columns of lofar.settings")
    p.add_argument("--root", default=OUTPUTS)
    p.add_argument("--arena-gb", type=float, default=None)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    cols = a.cols.split(",")
    js = jobs(a.model, cols, a.only.split(","))
    for j in js:
        print(f"{j.label:28s} {PAPER[a.model][j.label.split('/')[1]]:32s} {j.bench} {j.bench_opts} {j.run_opts}", flush=True)
    if not a.dry:
        from lofar.eval.run import method_tag
        for col in cols:
            assert method_tag(spec(a.model, col)) == PAPER[a.model][col], (col, method_tag(spec(a.model, col)), PAPER[a.model][col])
        os.environ["LOFAR_N4_LENS"] = ",".join(str(L) for L in PLAN[a.model][1])
        run_suite(a.model, a.gpus.split(","), js, a.root, a.arena_gb)
