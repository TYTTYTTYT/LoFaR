"""Judge LongMemEval answer files with the official per-type prompts (lofar.eval.benchmarks.lme.judge, protocol "official").  The
judgments go to judged_official.jsonl and metrics_official.json in the run folder, the files the table generators read; the files of
the generic judge (judged.jsonl, metrics.json) are left untouched.  Resumable.  The key of the judge is read from $OPENAI_API_KEY.

  python tools/lme_rejudge.py --paper [--model M]       every LongMemEval run of the paper's tables under the results root: the eight
                                                        methods of each model at their settings (lofar.settings) and the reference
                                                        run (llama3.1-8b-instruct, unmodified); --model: the runs of one model
  python tools/lme_rejudge.py RUN_DIR [RUN_DIR ...] [--threads 12] [--limit N]      (--limit: only the first N answers, a dry check)
  --list: print the run folders and what each holds, judge nothing"""
import argparse, json, os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "analysis")]
from lofar.eval.benchmarks import lme            # noqa: E402


def paper_runs(model=None):
    """The run folders of the paper's LongMemEval results, of every model or of one."""
    import paper_data as P
    runs = [(c["model"], c[k]) for c in P.MODELS for k, _ in P.ROWS] + [P.REFERENCE]
    if model and model not in {m for m, _ in runs}:
        sys.exit(f"no LongMemEval run of the paper for {model} (models: {', '.join(dict(runs))})")
    return [P.run_dir("lme", m, t) for m, t in runs if not model or model == m]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*"); ap.add_argument("--paper", action="store_true"); ap.add_argument("--model", default="")
    ap.add_argument("--threads", type=int, default=12); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    runs = (paper_runs(a.model) if a.paper else []) + a.runs
    if a.list:
        for d in runs:
            n = len(lme.read_jsonl(f"{d}/results.jsonl")) if os.path.exists(f"{d}/results.jsonl") else 0
            j = len(lme.read_jsonl(f"{d}/judged_official.jsonl")) if os.path.exists(f"{d}/judged_official.jsonl") else 0
            print(f"{d}: {n} answers, {j} judged" if n else f"not found: {d}/results.jsonl")
        sys.exit(0)
    if runs and not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set: the judge needs a key")
    for k, d in enumerate(runs):
        if not os.path.exists(f"{d}/results.jsonl"):
            print(f"[rejudge] no results.jsonl in {d}", flush=True); continue
        if a.limit:                                  # a dry check on a copy of the first rows, nothing written into the run folder
            import tempfile
            t = tempfile.mkdtemp(prefix="lme_rejudge_")
            open(f"{t}/results.jsonl", "w").writelines(open(f"{d}/results.jsonl").readlines()[:a.limit])
            m = lme.judge(t, threads=a.threads, protocol="official")
            old = {json.loads(l)["question_id"]: json.loads(l) for l in open(f"{d}/judged.jsonl")} if os.path.exists(f"{d}/judged.jsonl") else {}
            for r in lme.read_jsonl(f"{t}/judged_official.jsonl"):
                o = old.get(r["question_id"], {}).get("score")
                print(f"   {r['question_id']:22s} {r['question_type'][:18]:18s} generic {o}  official {r['score']}  | gold: {str(r['answer'])[:40]!r} | answer: {r['prediction'][:60]!r}")
            continue
        m = lme.judge(d, threads=a.threads, protocol="official")
        g = json.load(open(f"{d}/metrics.json"))["overall"]["mean"] if os.path.exists(f"{d}/metrics.json") else float("nan")
        print(f"[rejudge] {k + 1}/{len(runs)} {d}: overall generic {100 * g:.1f} -> official {100 * m['overall']['mean']:.1f}  (n {m['overall']['n']})", flush=True)
