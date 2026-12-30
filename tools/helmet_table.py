"""HELMET category scores per method, computed the way the official third_party/HELMET/scripts/collect_results.py does: its
dataset_to_metrics, custom_avgs and arguments (get_path: -gpt4eval_o.json if judged, .score for ALCE, else .score / .json;
get_averaged_metric: gpt-4-score x 100/3, gpt-4-f1 x 100) are imported, over outputs/helmet/<model>/<tag>/ with the run tag 'eval',
for the seven 128k configs (recall, rag, rerank, cite, longqa, summ, icl).  Categories are the means of their datasets' metrics (the
official custom_avgs); Avg is the mean of the seven categories.  Unlike the official pandas mean, a category with a missing dataset is
left empty and the missing file is listed, so a partial run never looks complete.  A method folder whose tag is one of the model's
settings in lofar.settings.PAPER is shown under its column name (lofar, yarn, ntk, se, dpe, jl, rerope, dca) and in that order, any
other folder under its tag.

    python tools/helmet_table.py outputs/helmet/qwen3-8b [--base] [--json out.json]
"""
import argparse
import contextlib
import io
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELMET = os.environ.get("LOFAR_HELMET", os.path.join(ROOT, "third_party", "HELMET"))
CONFIGS = ("recall", "rag", "rerank", "cite", "longqa", "summ", "icl")
CATS = ("Recall", "RAG", "ICL", "Cite", "Re-rank", "LongQA", "Summ")


def dataset_configs():
    import yaml
    out = []
    for name in CONFIGS:
        c = yaml.safe_load(open(os.path.join(HELMET, "configs", f"{name}.yaml")))
        g = c["generation_max_length"]
        n = len(c["datasets"].split(","))
        g = ",".join([str(g)] * n) if isinstance(g, int) else g          # as collect_results.py
        for d, t, l, gl in zip(c["datasets"].split(","), c["test_files"].split(","), str(c["input_max_length"]).split(","), g.split(",")):
            out.append({"dataset": d, "test_name": os.path.basename(os.path.splitext(t)[0]), "input_max_length": int(l),
                        "generation_max_length": int(gl), "max_test_samples": c["max_test_samples"],
                        "use_chat_template": c["use_chat_template"], "shots": c["shots"]})
    return out


def method_scores(tag_dir, base=False):
    sys.path.insert(0, os.path.join(HELMET, "scripts"))
    import collect_results as cr
    vals, missing = {}, []
    for dc in dataset_configs():
        a = cr.arguments()
        a.tag, a.output_dir = "eval", tag_dir
        a.update(dc)
        if base:
            a.update({"use_chat_template": False})
        with contextlib.redirect_stdout(io.StringIO()):
            m = a.get_averaged_metric()
            dsimple, _ = a.get_metric_name()
        if m is None:
            missing.append(os.path.basename(a.get_path()))
            continue
        for k, v in m.items():
            vals[f"{dsimple} {k}"] = v
    cats = {}
    for c in CATS:
        items = cr.custom_avgs[c]
        cats[c] = sum(vals[i] for i in items) / len(items) if all(i in vals for i in items) else float("nan")
    cats["Avg"] = sum(cats[c] for c in CATS) / len(CATS)
    return cats, vals, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--base", action="store_true", help="base model run with --use_chat_template False")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    md = os.path.abspath(a.model_dir)
    model = os.path.basename(md)
    sys.path.insert(0, ROOT)
    from lofar.settings import COLUMNS, PAPER
    col_of = {t: c for c, t in PAPER.get(model, {}).items()}
    rows, out = [], {}
    for tag in sorted(os.listdir(md)):
        if not os.path.isdir(os.path.join(md, tag)):
            continue
        cats, vals, missing = method_scores(os.path.join(md, tag), a.base)
        name = col_of.get(tag, tag)
        rows.append((name, cats, missing))
        out[name] = dict(tag=tag, categories=cats, datasets=vals, missing=missing)
    order = list(COLUMNS)
    rows.sort(key=lambda r: order.index(r[0]) if r[0] in order else 99)
    f = lambda v: "   -  " if isinstance(v, float) and math.isnan(v) else f"{v:6.1f}"
    print(f"{model}  " + " ".join(f"{c:>7s}" for c in CATS + ("Avg",)))
    for name, cats, missing in rows:
        print(f"{name:10s}" + " ".join(f"{f(cats[c]):>7s}" for c in CATS + ("Avg",)) + (f"   missing {len(missing)}" if missing else ""))
    for name, cats, missing in rows:
        for m in missing:
            print(f"  missing ({name}): {m}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
