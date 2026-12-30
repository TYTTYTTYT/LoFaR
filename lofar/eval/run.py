"""One (model, method, benchmark) run, resumable from its results file."""
import functools
import json
import os
import time

from lofar.eval import benchmarks, pipeline, runner
from lofar.model.registry import entry
from lofar.paths import OUTPUTS

ROOT = OUTPUTS


def method_tag(spec):
    """Output tag of a method without loading anything on a GPU."""
    import types

    import torch

    from lofar.methods import build
    from lofar.methods.options import resolve
    from lofar.model.registry import arch
    a = arch(spec["model"])
    stub = types.SimpleNamespace(a=a, entry=entry(spec["model"]), scaling=1.0, yarn=spec.get("yarn", 0.0), name=spec["model"])
    o = resolve(spec["method"], stub, spec.get("options", {}))
    with torch.device("cpu"):
        return build(spec["method"], stub, o).tag()


def method_of(spec):
    """The scheme object for reuse decisions, CPU only."""
    import types

    from lofar.methods import build
    from lofar.methods.options import resolve
    from lofar.model.registry import arch
    a = arch(spec["model"])
    stub = types.SimpleNamespace(a=a, entry=entry(spec["model"]), scaling=1.0, yarn=spec.get("yarn", 0.0), name=spec["model"])
    return build(spec["method"], stub, resolve(spec["method"], stub, spec.get("options", {})))


def data_ref(path):
    """A data location as recorded with results: relative to LOFAR_DATA when inside it, so the record survives a move of the data root."""
    from lofar.paths import DATA
    p = os.path.abspath(path)
    return os.path.relpath(p, DATA) if p.startswith(os.path.abspath(DATA) + os.sep) else path


def options_key(bench, opts):
    """The options of a run that its result path does not show, as they are recorded next to it."""
    return {k: data_ref(v) if k == "data" else v for k, v in sorted(opts.items()) if k not in bench.path_options}


def recorded_options(bench, root, model, tag):
    """The options recorded with the rows of (model, tag); {} when none were (every option is in the path, or all are defaults)."""
    f = bench.results_path(root, model, tag).rstrip("/") + ".options.json"
    return json.load(open(f)) if os.path.exists(f) else {}


def check_options(bench, opts, root, model, tag):
    """Options a result path does not show are recorded next to it.  A run with other values is refused: it would find the stored rows,
    count them as done and report them as its own."""
    keep = options_key(bench, opts)
    f = bench.results_path(root, model, tag).rstrip("/") + ".options.json"
    old = recorded_options(bench, root, model, tag)
    if old == keep:
        return
    if bench.read_rows(root, model, tag):
        raise ValueError(f"{bench.results_path(root, model, tag)} holds rows made with options {old}, this run asks for {keep}")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(keep, open(f, "w"))


def run(spec, bench_name, bench_opts, gpus, root=ROOT, reuse=True, limit=0, tokenize_workers=16, score_workers=8, min_tokens=0, max_tokens=0, judge=True, ids=None):
    """spec: {model, method, yarn, options, batch, arena_gb}.  Runs what the results file does not hold; returns the aggregate."""
    if spec.get("yarn") and spec["method"] != "plain":
        raise ValueError("yarn applies to the plain method: another method's tag does not show it, and native rows would be reused")
    make = functools.partial(benchmarks.make, bench_name, model=spec["model"], **bench_opts)
    bench = make()
    repo = entry(spec["model"]).repo
    m = method_of(spec)
    tag = m.tag()
    check_options(bench, bench_opts, root, spec["model"], tag)
    if hasattr(bench, "check_run_meta"):
        bench.check_run_meta(root, spec["model"], tag)
    items = bench.load()
    keep = (lambda T: T + 100 <= (max_tokens or 1 << 40) and T >= min_tokens) if (min_tokens or max_tokens) else None
    if keep:                                      # 4-needle items state their nominal length; the others are filtered on real tokens below
        items = [it for it in items if "T" not in it or keep(it["T"])]
    if ids:
        want = set(ids)
        items = [it for it in items if it["id"] in want]
    late = keep is not None and any("T" not in it for it in items)   # lengths of these items are known only from their tokens
    if limit and not late:
        items = items[:limit]
    done = {bench.row_id(r): r for r in bench.read_rows(root, spec["model"], tag)}
    todo = [it for it in items if it["id"] not in done]
    t0 = time.time()
    print(f"[run] {bench_name} / {spec['model']} / {tag}: {len(items)} items, {len(done)} done", flush=True)
    writer = pipeline.Writer(make, repo, lambda row: bench.row_path(root, spec["model"], tag, row), score_workers)
    rows = {}
    if reuse and tag != "plain" and todo:
        native = recorded_options(bench, root, spec["model"], "plain")
        if native == options_key(bench, bench_opts):          # native rows made with other prompts, data or stopping are not this run's
            rows = {bench.row_id(r): r for r in bench.read_rows(root, spec["model"], "plain")}
        elif bench.read_rows(root, spec["model"], "plain"):
            print(f"[run] native rows not reused: made with options {native}, this run has {options_key(bench, bench_opts)}", flush=True)
    got = []
    if rows:
        got, left = [], []
        for it in todo:
            r = rows.get(it["id"])
            if r is not None and "prompt_len" in r and m.identical_to_base(r["prompt_len"], r["prompt_len"] + r.get("n_gen", 0)):
                got.append({**r, "reused": "plain"})
            else:
                left.append(it)
        writer.add_rows(got)
        todo = left
        print(f"[run] {len(got)} rows reused from the native run, {len(todo)} to run", flush=True)
    tokens = {}
    if late:                                      # the length filter and the limit cover finished and reused rows too, not only new ones
        length = {i: r["prompt_len"] for i, r in done.items() if "prompt_len" in r}
        length.update({bench.row_id(r): r["prompt_len"] for r in got})
        need = [it for it in items if "T" not in it and it["id"] not in length]
        if need:
            tokens = pipeline.tokenize(make, bench, need, repo, tokenize_workers)
            length.update({i: len(t) for i, (t, _) in tokens.items()})
        items = [it for it in items if "T" in it or keep(length[it["id"]])]
        if limit:
            items = items[:limit]
        chosen = {it["id"] for it in items}
        todo = [it for it in todo if it["id"] in chosen]
    if todo:
        missing = [it for it in todo if it["id"] not in tokens]
        if missing:
            tokens.update(pipeline.tokenize(make, bench, missing, repo, tokenize_workers))
        by_id = {it["id"]: it for it in todo}
        reqs = []
        for it in todo:
            ids, g = tokens[it["id"]]
            r = dict(id=it["id"], ids=ids, max_new=g.max_new, stop=list(g.stop), ban_first=g.ban_first, single=g.sampling is not None)
            if g.stop_text is not None:
                r["stop_text"] = g.stop_text
            if g.eos is not None:
                r["eos"] = set(g.eos)
            if g.sampling is not None:
                r["sampling"] = g.sampling
            reqs.append(r)
        n = [0]

        def on_result(kind, i, payload, info):
            n[0] += 1
            if kind == "logits":
                writer.put(by_id[i], None, info, payload)
            else:
                writer.put(by_id[i], payload, info)
            if n[0] % 500 == 0:
                print(f"[run] {n[0]}/{len(reqs)} in {time.time() - t0:.0f}s", flush=True)
        try:
            runner.run(spec, gpus, reqs, on_result)
        except BaseException:                     # keep what finished; an open pool would keep this process alive
            writer.close()
            raise
    writer.close()
    chosen = [it["id"] for it in items]

    def selected(stored):
        """The rows of this selection; a run that lacks any of them must not look finished."""
        by_id = {bench.row_id(r): r for r in stored}
        missing = [i for i in chosen if i not in by_id]
        if missing:
            raise RuntimeError(f"{bench_name} / {tag}: {len(missing)} of {len(chosen)} items have no row, e.g. {missing[:3]}; a rerun resumes")
        return [by_id[i] for i in chosen]

    rows = bench.read_rows(root, spec["model"], tag)
    print(f"[run] {bench_name} / {tag}: {len(rows)} rows in {time.time() - t0:.0f}s" + (f", {len(writer.failed)} scorers failed" if writer.failed else ""), flush=True)
    rows = selected(rows)
    if bench_name == "lme" and judge:             # the GPT judge runs after the generation, as a CPU step of its own
        from lofar.eval.benchmarks.lme import judge as lme_judge
        lme_judge(bench.run_dir(root, spec["model"], tag))
        rows = selected(bench.read_judged(root, spec["model"], tag))
    return bench.aggregate(rows)
