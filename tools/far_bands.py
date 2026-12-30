"""The far high- and mid-frequency bands beyond the training window.  LoFaR's position encoding without calibration, at the recent
field and first low-frequency plane of the analysis experiments, in two variants: the far keys keep every band (the high- and
mid-frequency planes at their true distance, the low-frequency planes at L_c), or they keep the low-frequency planes only.  Each
variant runs the perplexity along a 1M-token PG-19 stream and RULER at 128k; analysis/analysis_numbers.py prints the pairs.

On Llama-3-8B, RULER also runs for the second variant with the calibration at c = 0.5 and c = 2 (and no offset): the runs behind
the variable-tracking numbers that analysis/experiment_numbers.py prints.

    python tools/far_bands.py --model llama3-8b-instruct --gpus 0,1
    python tools/far_bands.py --tags                                   (the result tags of the variants per model; no GPU)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GEOMETRY = {"llama3-8b-instruct": (1536, 33), "qwen3-8b": (8192, 38)}     # model -> (L_c, first low-frequency plane)
CALIBRATED = {"llama3-8b-instruct": (0.5, 2.0)}                          # model -> c of the calibrated RULER runs
T_STREAM = 1048576
RULER_LENGTH = 131072


def recipes(model):
    """variant -> complete LoFaR recipe."""
    L_c, cf = GEOMETRY[model]
    dropped = dict(L_c=L_c, cf=cf, logn_c=0.0, pivot_delta=0.0)
    return dict(kept={**dropped, "far_full": True}, dropped=dropped)


def calibrated(model):
    """variant -> the recipe of the dropped variant with the calibration at c (RULER only)."""
    return {f"c{c:g}": {**recipes(model)["dropped"], "logn_c": c} for c in CALIBRATED.get(model, ())}


def tags(model):
    from lofar.eval.run import method_tag
    return {name: method_tag(dict(model=model, method="lofar", options=dict(recipe=r)))
            for name, r in {**recipes(model), **calibrated(model)}.items()}


def jobs(model):
    from lofar.engine.capacity import gpu_bytes, gpus_needed
    from lofar.eval.run import method_of
    from lofar.eval.suite import Job
    from lofar.model.registry import arch
    a, per_gpu = arch(model), gpu_bytes()
    out = []
    for name, r in recipes(model).items():
        o = dict(recipe=r)
        scheme = method_of(dict(model=model, method="lofar", options=o))
        wide = {T: gpus_needed(scheme, a, T + 2048, per_gpu) or 0 for T in (T_STREAM, RULER_LENGTH)}    # 0: every GPU given
        out.append(Job(f"nll/{name}", "lofar", "nll", dict(T=T_STREAM), options=o, gpus=wide[T_STREAM]))
        out.append(Job(f"ruler/{name}", "lofar", "ruler", dict(length=RULER_LENGTH), options=o, gpus=wide[RULER_LENGTH]))
    for name, r in calibrated(model).items():
        o = dict(recipe=r)
        scheme = method_of(dict(model=model, method="lofar", options=o))
        out.append(Job(f"ruler/{name}", "lofar", "ruler", dict(length=RULER_LENGTH), options=o,
                       gpus=gpus_needed(scheme, a, RULER_LENGTH + 2048, per_gpu) or 0))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(GEOMETRY))
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--tags", action="store_true", help="print the result tags and stop")
    a = ap.parse_args()
    if a.tags:
        for m in ([a.model] if a.model else sorted(GEOMETRY)):
            print(m, *tags(m).values())
        raise SystemExit(0)
    if not a.model:
        ap.error("--model is required")
    from lofar.eval.suite import run_suite
    done, failed = run_suite(a.model, [int(g) for g in a.gpus.split(",")], jobs=jobs(a.model))
    raise SystemExit(1 if failed else 0)
