"""Compare two HELMET output directories item by item (validation of the engine backend against the official HF one, or any two
methods): per dataset file, items whose prompt length differs (must be 0 for the same model), items with the same output text,
and the averaged metrics of both sides (ALCE from its .score file).

    python tools/helmet_compare.py outputs/helmet_ref/llama3.1-8b-instruct/hf outputs/helmet/llama3.1-8b-instruct/plain [--show 3]"""
import argparse
import glob
import json
import os

SKIP = {"input_len", "output_len"}


def load(path):
    d = json.load(open(path))
    m = dict(d.get("averaged_metrics") or {})
    if os.path.exists(path + ".score") and "alce" in os.path.basename(path):
        m.update(json.load(open(path + ".score")))
    return d["data"], m


def fmt(v):
    return f"{v:7.2f}" if isinstance(v, (int, float)) else f"{str(v):>7s}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--show", type=int, default=0, help="print this many differing outputs per dataset")
    a = ap.parse_args()
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a.a, "*.json")) if not f.endswith("run_meta.json"))
    for f in files:
        fb = os.path.join(a.b, f)
        if not os.path.exists(fb):
            print(f"{f[:60]}: missing in {a.b}")
            continue
        da, ma = load(os.path.join(a.a, f))
        db, mb = load(fb)
        n = min(len(da), len(db))
        lens = sum(x.get("input_len") != y.get("input_len") for x, y in zip(da, db))
        same = sum(x.get("output", "").strip() == y.get("output", "").strip() for x, y in zip(da, db))
        print(f"\n{f.split('_in')[0]}: {n} items ({len(da)} / {len(db)}), prompt length differs {lens}, same output {same}/{n}")
        for k in sorted(set(ma) | set(mb)):
            if k in SKIP or not isinstance(ma.get(k, mb.get(k)), (int, float)):
                continue
            print(f"    {k:28s} {fmt(ma.get(k))} {fmt(mb.get(k))}")
        shown = 0
        for i, (x, y) in enumerate(zip(da, db)):
            if shown >= a.show:
                break
            if x.get("output", "").strip() != y.get("output", "").strip():
                print(f"    [{i}] A: {x.get('output', '')[:200]!r}\n        B: {y.get('output', '')[:200]!r}")
                shown += 1


if __name__ == "__main__":
    main()
