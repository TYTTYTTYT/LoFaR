"""python -m lofar.cli run --model M --method rerope --bench gsm8k --gpus 0,1"""
import argparse
import json

from lofar.eval.run import ROOT, run


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--method", default="plain")
    r.add_argument("--yarn", type=float, default=0.0)
    r.add_argument("--bench", required=True)
    r.add_argument("--bench-opts", default="{}", help="JSON options of the benchmark")
    r.add_argument("--options", default="{}", help="JSON options of the method")
    r.add_argument("--gpus", default="0")
    r.add_argument("--batch", type=int, default=128)
    r.add_argument("--arena-gb", type=float, default=None, help="per GPU; default: what the weights leave")
    r.add_argument("--root", default=ROOT)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--no-reuse", action="store_true")
    r.add_argument("--min-tokens", type=int, default=0)
    r.add_argument("--max-tokens", type=int, default=0)
    r.add_argument("--no-judge", action="store_true")
    r.add_argument("--ids", default="", help="comma list of item ids")
    s = sub.add_parser("suite")
    s.add_argument("--model", required=True)
    s.add_argument("--gpus", default="0")
    s.add_argument("--root", default=ROOT)
    s.add_argument("--arena-gb", type=float, default=None)
    s.add_argument("--only", default="", help="comma list of label prefixes")
    v = sub.add_parser("verify")
    v.add_argument("--model", required=True)
    t = sub.add_parser("report", help="tables of a model's results, from the result files")
    t.add_argument("--model", required=True)
    t.add_argument("--root", default=ROOT)
    t.add_argument("--json", default=None, help="also write every aggregate to this file")
    a = p.parse_args()
    if a.cmd == "report":
        from lofar.eval import report
        report.main(a.model, a.root, a.json)
        return
    if a.cmd == "verify":
        from lofar.verify import verify
        raise SystemExit(0 if verify(a.model) else 1)
    if a.cmd == "suite":
        from lofar.eval.suite import matrix, run_suite
        jobs = matrix(a.model)
        if a.only:
            jobs = [j for j in jobs if any(j.label.startswith(x) for x in a.only.split(","))]
        run_suite(a.model, a.gpus.split(","), jobs, a.root, a.arena_gb)
        return
    spec = dict(model=a.model, method=a.method, yarn=a.yarn, options=json.loads(a.options), batch=a.batch, arena_gb=a.arena_gb)
    out = run(spec, a.bench, json.loads(a.bench_opts), a.gpus.split(","), a.root, reuse=not a.no_reuse, limit=a.limit, min_tokens=a.min_tokens, max_tokens=a.max_tokens, judge=not a.no_judge,
              ids=a.ids.split(",") if a.ids else None)
    if out:
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
