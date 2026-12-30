"""The results of one model's suite as tables, read from the result files only (CPU, nothing is run):

    python -m lofar.cli report --model qwen3-8b                 # headline metric per method and benchmark, perplexity, reach
    python -m lofar.cli report --model qwen3-8b --json out.json # every aggregate as well

The jobs and their output tags come from the suite's matrix (eval/suite.py), so the tables show exactly what `suite` writes.
A cell is the benchmark's headline metric over the rows present; a run without all of its items shows how many it has (`61.2 (310/500)`),
a run without rows shows `-`.

Headline metrics (all in %): short tasks accuracy; LongMemEval overall judged accuracy; RULER mean of the 13 task scores; LongBench v1
mean of the task means; LongBench v2 overall accuracy; InfiniteBench mean of the 7 task scores; 4-needle pass rate at the calibrated
length (128k).  Below the table: perplexity (exp of the mean NLL) per position bin of the 1M-token stream (2M and 4M for the methods
that run there), the passkey reach (the largest length at which at least 85% of the samples pass at every length up to it, as a multiple
of the training length) and the 4-needle reach (pass rate at least 50% at every length from the training length up)."""
import json
import os

import numpy as np

from lofar.eval import benchmarks
from lofar.eval.benchmarks import passkey as pk
from lofar.eval.benchmarks import perplexity as pp
from lofar.eval.run import ROOT, method_tag
from lofar.model.registry import entry

COLUMNS = [("mmlu", "accuracy", "MMLU"), ("mmlu_pro", "accuracy", "MMLU-Pro"), ("gsm8k", "accuracy", "GSM8K"), ("math500", "accuracy", "MATH-500"),
           ("humaneval", "accuracy", "HumanEval"), ("lme", "overall", "LME"), ("ruler", "avg", "RULER"), ("lbv1", "avg_tasks", "LBv1"),
           ("lbv2", "overall", "LBv2"), ("ib", "avg", "IB"), ("niah4", "T131072", "4-needle 128k"), ("niah4_hint", "T131072", "4-needle hint 128k")]
METHOD_ORDER = ["native", "yarn", "ntk", "selfextend", "dpe", "jetlong", "rerope", "dca", "lofar"]
NIAH_REACH = 50.0                          # 4-needle: pass rate per length counted as working


class _Cache:
    """Output tags per method spec and item ids per (benchmark, options), each computed once."""

    def __init__(self, model):
        self.model, self.tags, self.items = model, {}, {}

    def tag(self, job):
        spec = dict(model=self.model, method=job.method, yarn=job.yarn, options=job.options)
        key = json.dumps(spec, sort_keys=True)
        if key not in self.tags:
            self.tags[key] = method_tag(spec)
        return self.tags[key]

    def ids(self, bench, job):
        """(item ids, {length: items} for benchmarks whose items state a length)."""
        key = (job.bench, json.dumps(job.bench_opts, sort_keys=True))
        if key not in self.items:
            items = bench.load()
            per_T = {}
            for it in items:
                if "T" in it:
                    per_T[it["T"]] = per_T.get(it["T"], 0) + 1
            self.items[key] = [it["id"] for it in items], per_T
        return self.items[key]


def _read(bench, root, model, tag):
    if bench.name == "lme":
        return [r for r in bench.read_judged(root, model, tag) if r.get("score") is not None]
    return bench.read_rows(root, model, tag)


def collect(model, root=ROOT):
    """{bench label: {method: {"agg": aggregate, "have": rows of the selection, "want": items}}}, plus "nll" and "passkey"."""
    from lofar.eval.suite import matrix
    jobs = matrix(model)
    c = _Cache(model)
    out = {}
    for j in jobs:
        label, meth = j.label.split("/")
        if j.bench in ("nll", "sweep"):
            continue
        bench_label = label.replace("_long", "")          # niah4_long continues niah4 beyond 140k tokens: the same rows
        if meth in out.get(bench_label, {}):
            continue
        tag = c.tag(j)
        bench = benchmarks.make(j.bench, model=model, **j.bench_opts)
        want, per_T = c.ids(bench, j)
        rows = _read(bench, root, model, tag)
        have = {bench.row_id(r) for r in rows} & set(want)
        sel = [r for r in rows if bench.row_id(r) in have]
        out.setdefault(bench_label, {})[meth] = dict(tag=tag, agg=bench.aggregate(sel) if sel else {}, have=len(have), want=len(want), want_T=per_T)
    out["nll"] = _perplexity(model, root, jobs, c)
    out["passkey"] = _passkey(model, root, jobs, c)
    return out


def _perplexity(model, root, jobs, c):
    """{method: {bin: perplexity}} from the 1M stream, the 2M and 4M streams where they were run."""
    res = {}
    d = pp.out_dir(model, root)
    for j in jobs:
        label, meth = j.label.split("/")
        if j.bench != "nll":
            continue
        T = j.bench_opts["T"]
        f = pp.result_path(d, model, T, c.tag(j), 0)
        if not os.path.exists(f):
            continue
        nll = pp.read_nll(f)
        cells = res.setdefault(meth, {})
        if T == 1048576:
            for a, b, name in pp.TABLE_BINS:
                cells[name] = pp.perplexity(nll, a, b)
        else:
            cells.update({k: v for k, v in pp.summary(nll, T).items() if k in ("1024-2048k", "2048-4096k")})
    return res


def _passkey(model, root, jobs, c):
    """{method: (reach factor, tested factor, {L: (ok, n)})}."""
    L0 = entry(model).train
    d = pk.out_dir(model, root)
    res = {}
    for j in jobs:
        label, meth = j.label.split("/")
        if j.bench != "sweep":
            continue
        cells = pk.summary(d, model, c.tag(j))
        if cells:
            res[meth] = (*pk.multiplier(cells, L0), cells)
    return res


def niah_reach(agg, L0):
    """(largest length / L0 with pass rate >= NIAH_REACH at every tested length from L0, largest tested / L0)."""
    seq = sorted(int(k[1:]) for k in agg if k.startswith("T") and int(k[1:]) >= L0)
    best = None
    for T in seq:
        if agg[f"T{T}"] < NIAH_REACH:
            break
        best = T
    return (None if best is None else best / L0, seq[-1] / L0 if seq else None)


def _cell(c, key):
    if c is None or not c["have"]:
        return "-"
    v = c["agg"].get(key)
    if v is None:
        return "-"
    s = f"{v:.1f}"
    if key.startswith("T") and c["want_T"]:                 # one length of 4-needle: complete when that length is
        have, want = c["agg"][f"n_{key}"], c["want_T"].get(int(key[1:]), 0)
    else:
        have, want = c["have"], c["want"]
    return s if have == want else f"{s} ({have}/{want})"


def _factor(f, tested):
    if tested is None:
        return "-"
    return f"{'<2' if f is None else f'{f:g}'}x (to {tested:g}x)"


def _table(head, rows):
    w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "| " + " | ".join(str(x).ljust(w[i]) for i, x in enumerate(r)) + " |"
    return "\n".join([line(head), "|" + "|".join("-" * (x + 2) for x in w) + "|"] + [line(r) for r in rows])


def methods_of(res):
    seen = {m for b in res.values() for m in b}
    return [m for m in METHOD_ORDER if m in seen] + sorted(seen - set(METHOD_ORDER))


def render(model, res):
    L0 = entry(model).train
    cols = [(b, k, n) for b, k, n in COLUMNS if b in res]
    meths = methods_of({b: res[b] for b, _, _ in cols} | {"nll": res["nll"], "passkey": res["passkey"]})
    tag = {m: c["tag"] for b, _, _ in cols for m, c in res[b].items()}
    out = [f"# {model} (training length {L0 // 1024}k)", "", "Headline metric per benchmark, %. `(have/want)`: an unfinished run.", ""]
    out.append(_table(["method", "tag"] + [n for _, _, n in cols], [[m, tag.get(m, "")] + [_cell(res[b].get(m), k) for b, k, _ in cols] for m in meths]))
    bins = [name for _, _, name in pp.TABLE_BINS] + ["1024-2048k", "2048-4096k"]
    bins = [x for x in bins if any(x in v for v in res["nll"].values())]
    if bins:
        out += ["", "Perplexity along the PG19 stream, by position bin.", ""]
        name = {"1024-2048k": "1-2M", "2048-4096k": "2-4M"}
        out.append(_table(["method"] + [name.get(x, x) for x in bins],
                          [[m] + [f"{res['nll'][m][x]:.2f}" if x in res["nll"].get(m, {}) else "-" for x in bins] for m in meths if m in res["nll"]]))
    reach = []
    for m in meths:
        p = res["passkey"].get(m)
        n4 = res.get("niah4", {}).get(m)
        reach.append([m, _factor(p[0], p[1]) if p else "-", _factor(*niah_reach(n4["agg"], L0)) if n4 and n4["have"] else "-"])
    out += ["", f"Reach, as a multiple of the training length: passkey (>= 85% at every length), 4-needle (>= {NIAH_REACH:g}% at every length).", ""]
    out.append(_table(["method", "passkey", "4-needle"], reach))
    n4 = res.get("niah4", {})
    lens = sorted({int(k[1:]) for c in n4.values() for k in c["agg"] if k.startswith("T")})
    if lens:
        out += ["", "4-needle pass rate by length, % (samples).", ""]
        head = ["method"] + [f"{T // 1024}k" for T in lens]
        out.append(_table(head, [[m] + [f"{c['agg'][f'T{T}']:.0f} ({c['agg'][f'n_T{T}']})" if f"T{T}" in c["agg"] else "-" for T in lens]
                                 for m, c in sorted(n4.items(), key=lambda x: meths.index(x[0])) if c["have"]]))
    return "\n".join(out)


def main(model, root=ROOT, json_path=None):
    res = collect(model, root)
    print(render(model, res))
    if json_path:
        res["passkey"] = {m: dict(reach=r, tested=t, cells={str(L): v for L, v in c.items()}) for m, (r, t, c) in res["passkey"].items()}
        with open(json_path, "w") as f:
            json.dump(res, f, indent=1, default=float)
        print(f"\nwrote {json_path}")
