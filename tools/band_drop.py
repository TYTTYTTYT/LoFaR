"""Far bands dropped inside a model's own window: the unmodified model against the far high-frequency bands dropped and the far
high- and mid-frequency bands dropped, both with the far low-frequency bands at the TRUE distance (`far_true`: nothing pinned, sinks
plain, no calibration).  For a model whose window holds the prompts (Qwen3-4B-Instruct-2507, 262k window): perplexity and passkey
first, then the five long test benchmarks with the options of the suite's DCA column (as tools/tune.py full), all in one GPU pool.

    python tools/band_drop.py --model qwen3-4b-instruct --gpus 0,1,2,3 [--dry]

The rows of the band-drop table (farnative.tex of analysis/analysis_tables_extra.py): the five benchmarks, then the official
LongMemEval judge over the three run folders:

    python tools/band_drop.py --model qwen3-4b-instruct --lc 4096 --only lme,ruler,lbv1,lbv2,ib --gpus 0,1,2,3
    python tools/lme_rejudge.py <results root>/lme_qwen34binstruct/{plain,lc4096f16ftlognpx0,lc4096f32ftlognpx0}

Conditions: plain; `high` = cf at the first plane with a period of 256 tokens or more (the high-frequency bands); `highmid` = cf 32
(half the planes).  --lc: the recent field of the two drops."""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lofar.eval.run import method_tag  # noqa: E402
from lofar.eval.suite import Job, matrix, run_suite  # noqa: E402
from lofar.model.registry import arch  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

BENCHES = ("lme", "ruler", "lbv1", "lbv2", "ib")


def conditions(model, L_c=4096, cf_highmid=32):
    a = arch(model)
    period = [2 * math.pi * a.theta ** (2 * j / a.d) for j in range(a.d // 2)]
    cf_high = sum(p < 256 for p in period)
    far = lambda cf: dict(L_c=L_c, cf=cf, logn_c=0.0, pivot_delta=0.0, far_true=True)
    return [("plain", "plain", {}), ("high", "lofar", dict(recipe=far(cf_high))), ("highmid", "lofar", dict(recipe=far(cf_highmid)))]


def jobs(model, T, lengths, n, L_c=4096):
    conds = conditions(model, L_c)
    out = []
    for name, method, opts in conds:                  # teacher-forced first: perplexity, then passkey, one job each
        out.append(Job(f"nll/{name}", method, "nll", dict(T=T), options=opts))
    for name, method, opts in conds:
        out.append(Job(f"passkey/{name}", method, "passkey", dict(lengths=lengths, n=n), options=opts))
    col = [j for j in matrix(model, with_lofar=False) if j.label.endswith("/dca") and j.label.split("/")[0] in BENCHES]
    for j in col:                                     # benchmark by benchmark, the three conditions together
        for name, method, opts in conds:
            out.append(Job(f"{j.label.split('/')[0]}/{name}", method, j.bench, j.bench_opts, options=opts, run_opts=j.run_opts, gpus=j.gpus))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3-4b-instruct")
    p.add_argument("--gpus", default="0")
    p.add_argument("--T", type=int, default=131072, help="perplexity stream length")
    p.add_argument("--lengths", default="16384,32768,65536,131072", help="passkey lengths")
    p.add_argument("--n", type=int, default=3, help="passkey samples per depth")
    p.add_argument("--lc", type=int, default=4096, help="recent field of the two drops")
    p.add_argument("--only", default="", help="comma list of job label prefixes (nll, passkey, lme, ruler, lbv1, lbv2, ib)")
    p.add_argument("--labels", default="", help="comma list of job labels (e.g. ruler/high), run in this order: one machine's share of the jobs")
    p.add_argument("--wide", action="store_true", help="every job takes all --gpus (one worker per GPU on a shared prompt queue)")
    p.add_argument("--root", default=OUTPUTS)
    p.add_argument("--arena-gb", type=float, default=None)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    js = jobs(a.model, a.T, [int(x) for x in a.lengths.split(",")], a.n, a.lc)
    if a.only:
        js = [j for j in js if j.label.split("/")[0] in a.only.split(",")]
    if a.labels:
        by = {j.label: j for j in js}
        js = [by[x] for x in a.labels.split(",")]
    if a.wide:
        for j in js:
            j.gpus = 0
    for j in js:
        print(f"{j.label:18s} {method_tag(dict(model=a.model, method=j.method, options=j.options)):24s} gpus={j.gpus} {json.dumps(j.bench_opts)}",
              flush=True)
    if not a.dry:
        run_suite(a.model, a.gpus.split(","), js, a.root, a.arena_gb)
