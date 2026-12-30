"""Generate the official RULER synthetic benchmark data with the vendored generator.

    python tools/ruler_prepare.py --len 16384 --num-samples 500 --jobs 13
    python tools/ruler_prepare.py --len 131072 --tasks niah_single_1,qa_1 --num-samples 100

Usually run through `python -m lofar.data prepare` (it picks tokenizer, seed and QA offset per family and split).
Writes <out>/<len>/<task>.jsonl (skipped when a file with >= num-samples
records exists).  --jobs fans the tasks out to separate processes (each task is one fresh
interpreter, exactly like RULER's prepare.py, so RNG streams match the official ones).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lofar.eval.ruler_tasks.constants import TASK_ORDER  # noqa: E402
from lofar.paths import OUTPUTS, RULER_DATA  # noqa: E402


def count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    with open(p, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--len", type=int, required=True, help="max_seq_length (input + generated tokens)")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--num-samples", type=int, default=500)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", default=f"{RULER_DATA}/qwen3/test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--qa-offset", type=int, default=0, help="first QA question index: a held-out set takes questions the test set does not")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--task", default=None, help="(internal) single-task worker mode")
    args = ap.parse_args()

    out_dir = Path(args.out) / str(args.len)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = TASK_ORDER if args.tasks == "all" else args.tasks.split(",")

    if args.task is not None:                       # worker
        from lofar.eval.ruler_tasks import prepare_task
        t0 = time.time()
        p = prepare_task(args.task, args.tokenizer, args.len, args.num_samples,
                         out_dir / f"{args.task}.jsonl", random_seed=args.seed, qa_offset=args.qa_offset)
        print(json.dumps({"task": args.task, "len": args.len, "n": count_lines(p),
                          "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
        return

    todo = [t for t in tasks if count_lines(out_dir / f"{t}.jsonl") < args.num_samples]
    print(f"[ruler_prepare] len={args.len}: {len(tasks) - len(todo)} tasks present, {len(todo)} to generate", flush=True)
    procs = []
    log_dir = Path(OUTPUTS) / "logs" / "ruler_prepare"
    log_dir.mkdir(parents=True, exist_ok=True)
    while todo or procs:
        while todo and len(procs) < args.jobs:
            t = todo.pop(0)
            log = open(log_dir / f"{args.len}_{t}.log", "w")
            cmd = [sys.executable, __file__, "--len", str(args.len), "--task", t, "--num-samples",
                   str(args.num_samples), "--tokenizer", args.tokenizer, "--out", args.out, "--seed", str(args.seed),
                   "--qa-offset", str(args.qa_offset)]
            procs.append((t, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(2)
        still = []
        for t, pr, log in procs:
            if pr.poll() is None:
                still.append((t, pr, log))
            else:
                log.close()
                n = count_lines(out_dir / f"{t}.jsonl")
                print(f"[ruler_prepare] {t}@{args.len}: exit {pr.returncode}, {n} records", flush=True)
        procs = still
    print("[ruler_prepare] done", flush=True)


if __name__ == "__main__":
    main()
