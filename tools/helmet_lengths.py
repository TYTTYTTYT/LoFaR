"""Prompt lengths of a HELMET output directory, as a reference or as a check against one: the prompts are built by the official
HELMET code from the data and the tokenizer alone, so two machines (or two methods) with the same tokenizer and chat template must
produce the same input_len item by item.  A difference points at the environment (transformers / datasets versions, the HF exports,
the Llama-2 truncation tokenizer), not at the method.

    python tools/helmet_lengths.py dump  outputs/helmet/qwen3-8b/yarn4 tools/helmet_ref/qwen3_input_len.json
    python tools/helmet_lengths.py check <your output dir (e.g. a --backend dry run)> tools/helmet_ref/qwen3_input_len.json

Files are matched by name without the tag part; check reports, per dataset, items compared and items that differ; exit 1 on any
difference.  Qwen3-8B and Qwen3-235B-A22B share tokenizer and template, so the Qwen3-8B reference holds for both."""
import argparse
import glob
import json
import os
import sys


def lengths(out_dir):
    res = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        name = os.path.basename(f)
        if name == "run_meta.json" or name.endswith("-gpt4eval_o.json"):
            continue
        d = json.load(open(f))
        if isinstance(d, dict) and isinstance(d.get("data"), list):
            res[name] = [x.get("input_len") for x in d["data"]]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("dump", "check"))
    ap.add_argument("out_dir")
    ap.add_argument("ref")
    a = ap.parse_args()
    got = lengths(a.out_dir)
    if a.mode == "dump":
        os.makedirs(os.path.dirname(os.path.abspath(a.ref)), exist_ok=True)
        json.dump(got, open(a.ref, "w"))
        print(f"{len(got)} dataset files, {sum(len(v) for v in got.values())} items -> {a.ref}")
        return
    ref = json.load(open(a.ref))
    bad = 0
    for name, ls in sorted(got.items()):
        r = ref.get(name)
        if r is None:
            print(f"{name[:70]}: not in the reference")
            continue
        n = min(len(ls), len(r))                   # a run with --max-test-samples covers the first items of the reference
        diff = sum(1 for x, y in zip(ls[:n], r[:n]) if x != y)
        bad += diff
        print(f"{name.split('_in')[0][:50]:50s} {n:4d} items compared, {diff} differ")
    missing = sorted(set(ref) - set(got))
    if missing:
        print(f"{len(missing)} reference files not in {a.out_dir} (not run yet?)")
    print("OK: every compared prompt has the reference length" if bad == 0 else f"MISMATCH: {bad} prompts differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
