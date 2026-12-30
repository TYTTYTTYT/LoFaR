"""Tuning LoFaR recipes and baseline settings on the validation set (docs/TUNING.md): held-out RULER (the model's tokenizer family,
split val) plus the synthetic LongMemEval-style set, both prepared by `python -m lofar.data prepare`; the test benchmarks are never
used here.

    python tools/tune.py run    --model qwen3-8b --samples data/tuning/val_mini.json --grid-file grid.json --gpus 0,1,2,3   # small set
    python tools/tune.py report --model qwen3-8b --samples data/tuning/val_mini.json
    python tools/tune.py run    --model qwen3-8b --grid-file candidates.json --gpus 0,1,2,3                               # whole set
    python tools/tune.py report --model qwen3-8b
    python tools/tune.py mini   --model qwen3-8b --out data/tuning/val_mini.json        # rebuild the small set (same for every model)
    python tools/tune.py teach  --model olmo2-7b-instruct --grid '{"logn_c": 2, "pivot_delta": -2}'    # perplexity + passkey check
    python tools/tune.py full   --model olmo2-7b-instruct --grid '{...}' --gpus 0,1,2,3     # the suite's benchmarks for one recipe
    python tools/tune.py full   --model qwen3-8b --method rerope --grid '{"sw": 2048}' --only nll,sweep,... --gpus 0,1,2,3   # a tuned baseline
    python tools/tune.py run    --model qwen3-8b --method selfextend --grid '[{"sw": 2048, "sg": 8}]' --root R --gpus 0   # a baseline's options
    python tools/tune.py geometry --model qwen3-8b --gpus 0,1,2,3      # L_c and cf with the pin alone, held-out PG-19 (GEOMETRY)
    LOFAR_DROP_PAGE_CACHE=1 python tools/tune.py geometry --model qwen3-235b-a22b --one-process --gpus 0,1,2,3   # weights loaded once
    python tools/tune.py rounds --model qwen3-8b --method lofar,rerope --gpus 0,1,2,3   # every round of configs/tuning/<model>/<method>.json
    python tools/tune.py rounds --model qwen3-8b --method rerope --report-only          # the rankings of the rounds from the results present

Results go under --root (default $LOFAR_OUT/tune/<model>); a recipe run later on the whole set reuses its rows of the small set.
Score = (RULER mean of the 13 task means + LME mean) / 2; recipes are ranked by it directly.  Paired test: tools/val_paired.py."""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lofar.eval import benchmarks  # noqa: E402
from lofar.eval.benchmarks.lme import LME_SYN, LongMemEval  # noqa: E402
from lofar.eval.benchmarks.ruler import Ruler, data_dir  # noqa: E402
from lofar.eval.run import data_ref, method_tag  # noqa: E402
from lofar.eval.suite import Job, run_suite  # noqa: E402
from lofar.paths import DATA, OUTPUTS, REPO  # noqa: E402

LENGTH = 131072
MINI = f"{REPO}/data/tuning/val_mini.json"    # the small validation set
POINT = 1.0                                   # the search rule's margin on the score


def spec(model, recipe, method="lofar"):
    """LoFaR takes a grid entry as its recipe; any other method (--method, a baseline) takes it as its options (methods/options.py)."""
    return dict(model=model, method=method, options=dict(recipe=recipe) if method == "lofar" else dict(recipe))


def ruler_scores(root, model, tag):
    b = Ruler(model=model, length=LENGTH)
    return {f"{r['task']}/{r['index']}": r["score"] for r in b.read_rows(root, model, tag)}


def lme_scores(root, model, tag, data=None):
    b = benchmarks.make("lme", model=model, data=data or None)          # the factory: a base model reads its raw-prompt runs
    return {r["question_id"]: r["score"] for r in b.read_judged(root, model, tag) if r.get("score") is not None}


def load_samples(path):
    """The items of a small-set file: RULER rows {group: task, id: sample index}, LME rows {group: type, id: question id}."""
    s = json.load(open(path))
    return s["ruler"], s["lme"]


def rid(x):
    return f"{x['group']}/{x['id']}"


def mini(a):
    """The small validation set, the same for every model: RULER samples 0 .. ruler_per_task - 1 of every task, LME lme_frac of the
    items stratified by type and abstention (largest remainders, fixed seed)."""
    tasks = sorted(f[:-6] for f in os.listdir(f"{a.ruler_data}/{LENGTH}") if f.endswith(".jsonl"))
    ruler = [dict(group=t, id=i, stratum=0, pool=a.ruler_n) for i in range(a.ruler_per_task) for t in tasks]
    items = json.load(open(a.lme_data))
    strata = defaultdict(list)
    for q in items:
        strata[(q["question_type"], q["question_id"].endswith("_abs"))].append(q["question_id"])
    want = round(a.lme_frac * len(items))
    quota = {k: int(a.lme_frac * len(v)) for k, v in strata.items()}
    for k in sorted(strata, key=lambda k: -(a.lme_frac * len(strata[k]) - quota[k]))[: want - sum(quota.values())]:
        quota[k] += 1
    rng = random.Random(a.seed)
    lme = [dict(group=k[0], id=qid, stratum="abs" if k[1] else "", pool=len(strata[k]))
           for k in sorted(strata) for qid in sorted(rng.sample(sorted(strata[k]), quota[k]))]
    json.dump(dict(ruler_per_task=a.ruler_per_task, lme_frac=a.lme_frac, seed=a.seed, lme_data=data_ref(a.lme_data), ruler=ruler, lme=lme),
              open(a.out, "w"), indent=0)
    print(f"[mini] {a.out}: RULER {len(ruler)} ({len(tasks)} tasks x {a.ruler_per_task}), LME {len(lme)} of {len(items)}", flush=True)


def report(a, quiet=False, only=None):
    """Plain scores of every recipe in --root whose rows cover the items (the small set with --samples, else the whole set).
    only: a set of tags, the recipes to read (default: every one found)."""
    qtype = {q["question_id"]: q["question_type"] for q in json.load(open(a.lme_data))}
    if a.samples:
        rows_r, rows_l = load_samples(a.samples)
        want_r, want_l = [rid(x) for x in rows_r], [x["id"] for x in rows_l]
    else:
        want_r = [f"{x['task']}/{x['i']}" for x in Ruler(model=a.model, length=LENGTH, data=a.ruler_data, n=a.ruler_n).load()]
        want_l = list(qtype)
    rdir = Ruler(model=a.model, length=LENGTH).results_path(a.root, a.model, "")
    ldir = os.path.dirname(benchmarks.make("lme", model=a.model, data=a.lme_data).run_dir(a.root, a.model, "x"))
    dirs = lambda d: {t for t in os.listdir(d) if os.path.isdir(f"{d}/{t}")} if os.path.isdir(d) else set()  # noqa: E731
    tags = sorted(t for t in dirs(rdir) | dirs(ldir) if only is None or t in only)
    tasks = sorted({i.split("/")[0] for i in want_r})
    types = sorted({qtype[i] for i in want_l})
    out, partial = [], []
    for t in tags:
        cr, cl = ruler_scores(a.root, a.model, t), lme_scores(a.root, a.model, t, a.lme_data)
        nr, nl = sum(i in cr for i in want_r), sum(i in cl for i in want_l)
        if nr < len(want_r) or nl < len(want_l):
            partial.append(f"{t} ({nr}/{len(want_r)} + {nl}/{len(want_l)})")
            continue
        per = {k: 100 * sum(cr[i] for i in want_r if i.startswith(k + "/")) / sum(1 for i in want_r if i.startswith(k + "/")) for k in tasks}
        r = sum(per.values()) / len(per)
        lt = {k: 100 * sum(cl[i] for i in want_l if qtype[i] == k) / sum(1 for i in want_l if qtype[i] == k) for k in types}
        l = 100 * sum(cl[i] for i in want_l) / len(want_l)  # noqa: E741
        out.append(((r + l) / 2, t, r, l, per, lt))
    out.sort(reverse=True)
    if quiet:
        return out
    short = lambda k: k.replace("niah_", "").replace("multi", "m").replace("single", "s")[:6]  # noqa: E731
    print(f"{a.model}: {len(want_r)} RULER + {len(want_l)} LME items; score = (RULER + LME) / 2")
    print(f"{'tag':48s} {'score':>6s} {'RULER':>6s} {'LME':>6s} | " + " ".join(f"{short(k):>6s}" for k in tasks) + " | "
          + " ".join(f"{k.split('-')[-1][:6]:>6s}" for k in types))
    for sc, t, r, l, per, lt in out:  # noqa: E741
        print(f"{t:48s} {sc:6.1f} {r:6.1f} {l:6.1f} | " + " ".join(f"{per[k]:6.0f}" for k in tasks) + " | " + " ".join(f"{lt[k]:6.0f}" for k in types))
    if partial:
        print("incomplete: " + ", ".join(partial))
    return out


def rounds(a):
    """The validation searches of the model, round by round: for every method of --method (a comma list here) the file
    configs/tuning/<model>/<method>.json (--config) lists the rounds in order, each with its set (small: the small validation set,
    whole: the whole one), its stage and its candidates as {tag: options} (a LoFaR recipe is complete; a DPE mask path is relative to
    the data root); a file's "ruler" entry holds more options of the RULER benchmark for its runs.  Every round is run (finished rows are kept, so the command resumes), then ranked together with the earlier rounds
    of its stage and set.  --report-only: the rankings from the results present.  The last stage gives the setting: its whole-set
    first place, or, without a whole-set round, its small-set first place; a method whose settings all score below POINT on the
    small set keeps its default.  A method without a file has no search on the model.  -> {method: tag of its setting}"""
    from lofar import settings
    col = {m: c for c, m in settings.METHODS.items()}
    chosen, lines = {}, []
    for method in a.method.split(","):
        a.method, paper = method, settings.PAPER[a.model][col[method]]
        path = a.config or f"{REPO}/configs/tuning/{a.model}/{method}.json"
        if os.path.exists(path):
            chosen[method], line = search(a, path, paper)
        else:
            chosen[method], line = paper, f"not searched on this model: {paper} (lofar.settings)"
        lines.append(f"  {method:11s} {line}")
    print(f"\n== {a.model}: the settings ==\n" + "\n".join(lines))
    return chosen


def search(a, path, paper):
    """The rounds of one file (rounds).  paper: the tag of lofar.settings.  -> (tag of the setting or None, the line that says so)"""
    cfg = json.load(open(path))
    if (cfg["model"], cfg["method"]) != (a.model, a.method):
        raise SystemExit(f"[rounds] {path} is the file of {cfg['model']} / {cfg['method']}")
    opts = lambda c: {k: f"{DATA}/{v}" if k == "dpe_dims" else v for k, v in c.items()}      # noqa: E731
    group = lambda r, upto: [t for q in cfg["rounds"][:upto] if (q["stage"], q["set"]) == (r["stage"], r["set"]) for t in q["candidates"]]  # noqa: E731
    if not a.report_only:
        for r in cfg["rounds"]:
            for t, c in r["candidates"].items():
                got = method_tag(spec(a.model, opts(c), a.method))
                if got != t:
                    raise SystemExit(f"[rounds] {r['name']}: {json.dumps(c)} gives the tag {got}, the file names it {t}")

    rows = {}                                  # (set, tag) -> the report row of a setting whose rows cover the set

    def ranking(r, upto, title):
        tags = group(r, upto)
        a.samples = MINI if r["set"] == "small" else ""
        todo = {t for t in tags if (r["set"], t) not in rows}
        if todo:
            rows.update({(r["set"], x[1]): x for x in report(a, quiet=True, only=todo)})
        out = sorted((rows[r["set"], t] for t in dict.fromkeys(tags) if (r["set"], t) in rows), key=lambda x: x[:2], reverse=True)
        w = max(len(t) for t in tags)
        print(f"\n== {a.model} / {a.method}: {title} ==")
        print(f"    {'tag':{w}s} {'score':>7s} {'RULER':>6s} {'LME':>6s}")
        for sc, t, ru, lm, _, _ in out:
            print(f"  {'*' if t in r['candidates'] else ' '} {t:{w}s} {sc:7.3f} {ru:6.1f} {lm:6.1f}")
        missing = [t for t in dict.fromkeys(tags) if t not in {x[1] for x in out}]
        if missing:
            print("  incomplete: " + ", ".join(missing))
        return out, missing

    n = len(cfg["rounds"])
    for i, r in enumerate(cfg["rounds"]):
        if not a.report_only:
            a.samples, a.grid, a.grid_file = MINI if r["set"] == "small" else "", json.dumps([opts(c) for c in r["candidates"].values()]), ""
            a.ruler_opts = json.dumps(cfg.get("ruler", {}))
            sys.stdout.flush()
            run(a)
        out, missing = ranking(r, i + 1, f"round {i + 1} of {n}, {r['name']} ({r['set']} set; * = this round)")
        if r.get("note"):
            print(f"  note: {r['note']}")
        if missing and not a.report_only:
            raise SystemExit(f"[rounds] {r['name']}: {len(missing)} settings without complete rows; run the command again to resume")
        if out and r["set"] == "small":
            print(f"  within {POINT:g} point of the best: " + ", ".join(t for sc, t, *_ in out if out[0][0] - sc < POINT))
    last = cfg["rounds"][-1]["stage"]
    final = [q for q in cfg["rounds"] if q["stage"] == last and q["set"] == "whole"] or [q for q in cfg["rounds"] if q["stage"] == last]
    r = dict(final[-1], candidates={})
    out, missing = ranking(r, n, f"the setting ({r['set']} set, stage '{last}')")
    if missing or not out:
        tag, line = None, f"no decision: incomplete rows (lofar.settings: {paper})"
    elif r["set"] == "small" and out[0][0] < POINT:
        tag, line = paper, f"every setting scores below {POINT:g} point on the small set: the method keeps its default setting (lofar.settings: {paper})"
    else:
        if r["set"] == "small" and len(out) > 1 and out[0][0] - out[1][0] < POINT:
            print(f"  {out[1][1]} is within {POINT:g} point of the first place: the whole set has to decide (no whole-set round in the file)")
        tag, line = out[0][1], f"first place: {out[0][1]}" + (" = lofar.settings" if out[0][1] == paper else f" != lofar.settings ({paper})")
    print("  " + line)
    return tag, line


def full(a):
    """The suite's benchmarks for one LoFaR recipe given as options (the model needs no entry in RECIPES): every job of the model's DCA
    column, run as LoFaR.  With --method M (a baseline), every job of M's column with the options --grid (a JSON object of
    methods/options.py keys), results under their own tag; the 4-needle beyond 140k stops at the first length with 0%.  --grid: the recipe as JSON, or 'best' with --grid-file: the best recipe of that file in the report."""
    from lofar.eval.suite import matrix
    if a.grid == "best":
        cand = {method_tag(spec(a.model, c)): c for c in json.load(open(a.grid_file))}
        ranked = [t for t in (x[1] for x in report(a, quiet=True)) if t in cand]   # the root may hold recipes of other grids
        if not ranked:
            raise SystemExit(f"[full] no recipe of {a.grid_file} has complete rows in the report of {a.root}")
        best = ranked[0]
        r = cand[best]
        print(f"[full] best of the report: {best} = {json.dumps(r)}", flush=True)
    else:
        r = json.loads(a.grid)
    want = a.only.split(",")
    jobs = []
    if a.method not in ("lofar", "plain"):     # a baseline with tuned options: every job of its own column, the long 4-needle after the short
        for j in matrix(a.model, with_lofar=False):
            pre, name = j.label.split("/", 1)
            if name == a.method and pre in want:
                after = (pre[:-len("_long")] + "/" + name,) if pre.endswith("_long") else ()
                jobs.append(Job(j.label, a.method, j.bench, j.bench_opts, options=r, run_opts=j.run_opts, gpus=j.gpus, after=after))
        print("[full] jobs: " + ", ".join(j.label for j in jobs), flush=True)
        run_suite(a.model, a.gpus.split(","), jobs, a.full_root, a.arena_gb)
        return
    for j in matrix(a.model, with_lofar=False):           # LoFaR, or (--method plain) the unmodified model inside its window:
        if not j.label.endswith("/dca"):                    # the jobs of the DCA column with the same benchmark options
            continue
        lab = j.label[:-4] + "/" + a.method
        if lab.split("/")[0] in want:
            jobs.append(Job(lab, a.method, j.bench, j.bench_opts, options=dict(recipe=r) if a.method == "lofar" else r, run_opts=j.run_opts,
                            gpus=j.gpus))
    print("[full] jobs: " + ", ".join(j.label for j in jobs), flush=True)
    run_suite(a.model, a.gpus.split(","), jobs, a.full_root, a.arena_gb)


def teach(a):
    """One recipe, teacher-forced: perplexity along a book stream, then passkey at the given lengths (three depths each)."""
    from lofar.eval import teacher
    from lofar.eval.benchmarks import passkey as pk
    sp = spec(a.model, json.loads(a.grid), a.method)        # --method plain --grid '{}': the unmodified model
    teacher.nll(sp, a.T, root=a.root)
    loaded = teacher.load(sp, a.T + 8192)
    for L in [int(x) for x in a.lengths.split(",") if x]:
        ok, tot = 0, 0
        for D in pk.depths(L):
            r = teacher.passkey(sp, L, D, a.pk_n, root=a.root, g_loaded=loaded)
            ok += sum(s["ok"] for s in r["samples"])
            tot += len(r["samples"])
        print(f"[pk] L={L}: {ok}/{tot}", flush=True)


# The geometries (recent field L_c, first slow band cf) that `geometry` compares for each model by perplexity with the pin alone:
# a centre and its four neighbours (cf one band either way, L_c one step either way), every L_c below half the period of its
# fastest slow band.  Perplexity over 16 held-out PG-19 books (pp.HELDOUT16), the first 128k tokens of each; the report puts the
# lowest mean over the whole window first.
GEOMETRY = {
    "qwen3-8b": [(8192, 38), (8192, 37), (8192, 39), (4096, 38), (10240, 38)],
    "llama3-8b-instruct": [(1536, 33), (1536, 32), (1536, 34), (1024, 33), (2048, 33)],
    "olmo2-7b-instruct": [(768, 32), (768, 33), (768, 34), (512, 32), (1024, 32)],
    "qwen3-235b-a22b": [(8192, 38), (8192, 37), (8192, 39), (4096, 38), (10240, 38)],   # the RoPE of Qwen3-8B (theta 1e6, 32k): same candidates
    "qwen3-30b-a3b": [(8192, 38), (8192, 37), (8192, 39), (4096, 38), (10240, 38)],
}
PIN_ONLY = dict(logn_c=0.0, pivot_delta=0.0, sink_delta=None, sink_ref="sink", sink_ref_k=5.0, row_adapt=None, pivot_ref="same",
                pivot_sel=None)   # every calibration of RECIPES off: the slow bands pinned at L_c, the fast bands dropped, nothing else
# The calibration the geometries are compared under.  "pin": none.  "pivot1": the sink pivot with c = 1 and delta = 0, i.e.
# lambda = ln m / ln L, the LogN ratio, no tuned parameter.
GEOMETRY_CALIB = {"pin": PIN_ONLY, "pivot1": dict(PIN_ONLY, logn_c=1.0)}
GEOMETRY_T, GEOMETRY_STREAMS = 131072, 16


def geometry_recipe(L_c, cf, calib="pin"):
    return dict(GEOMETRY_CALIB[calib], L_c=L_c, cf=cf)


def geometry_jobs(model, grid=None, calib="pin"):
    from lofar.eval.benchmarks import perplexity as pp
    jobs = []
    for L_c, cf in grid or GEOMETRY[model]:
        r = geometry_recipe(L_c, cf, calib)
        jobs.append(Job(f"{method_tag(spec(model, r))}/geometry", "lofar", "nll", dict(T=GEOMETRY_T, streams=GEOMETRY_STREAMS, books=pp.HELDOUT16),
                        options=dict(recipe=r)))
    return jobs


def geometry_report(model, root, grid=None, quiet=False, calib="pin"):
    """(L_c, cf, tag, perplexity over the whole window, 0-32k, 64-128k, windows found) per geometry, the best (lowest whole) first."""
    import math
    import torch
    from lofar.eval.benchmarks import perplexity as pp
    out = []
    for L_c, cf in grid or GEOMETRY[model]:
        tag = method_tag(spec(model, geometry_recipe(L_c, cf, calib)))
        xs = [torch.load(f, weights_only=False, map_location="cpu")["nll"].double()
              for f in (pp.result_path(pp.out_dir(model, root), model, GEOMETRY_T, tag, s) for s in range(GEOMETRY_STREAMS)) if os.path.exists(f)]
        if not xs:
            out.append((L_c, cf, tag, None, None, None, 0))
            continue
        x = torch.stack(xs)
        ppl = lambda a, b: math.exp(float(x[:, a:b].mean()))
        out.append((L_c, cf, tag, ppl(0, x.shape[1]), ppl(0, 32768), ppl(65536, x.shape[1]), len(xs)))
    out.sort(key=lambda r: (r[3] is None, r[3] or 0.0))
    if not quiet:
        cur = RECIPES_GEOMETRY(model)
        print(f"{model}: calibration {calib}, {GEOMETRY_STREAMS} held-out PG-19 books x {GEOMETRY_T // 1024}k (perplexity, lowest whole window first)")
        print(f"  {'L_c':>6s} {'cf':>3s} {'whole':>8s} {'0-32k':>8s} {'64-128k':>8s} {'books':>5s}")
        for L_c, cf, tag, w, s, l, n in out:
            f = lambda v: f"{v:8.2f}" if v is not None else "       -"
            print(f"  {L_c:6d} {cf:3d} {f(w)} {f(s)} {f(l)} {n:5d}" + ("   <- RECIPES" if (L_c, cf) == cur else ""))
    return out


def RECIPES_GEOMETRY(model):
    from lofar.methods.lofar import RECIPES
    r = RECIPES.get(model, {})
    return r.get("L_c"), r.get("cf")


def geometry_one_process(model, root, grid=None, gpus=None, calib="pin"):
    """Every geometry in one process: the weights are loaded once (a model whose loading takes hours, e.g. Qwen3-235B), then each
    geometry gets its own method and generator on the same engine.  Same result files as the per-geometry jobs."""
    import time
    import torch
    from lofar.eval import teacher
    from lofar.eval.benchmarks import perplexity as pp
    grid = grid or GEOMETRY[model]
    if gpus:
        from lofar.eval.runner import visible
        os.environ["CUDA_VISIBLE_DEVICES"] = visible(",".join(gpus))
    out = pp.out_dir(model, root)
    os.makedirs(out, exist_ok=True)
    first = spec(model, geometry_recipe(*grid[0], calib))
    if gpus and len(gpus) > 1:
        first["devices"] = [f"cuda:{i}" for i in range(len(gpus))]
    t0 = time.time()
    eng, _, tok, _ = teacher.load(first, GEOMETRY_T)
    print(f"[geometry] {model}: weights loaded in {time.time() - t0:.0f}s", flush=True)
    for L_c, cf in grid:
        sp = spec(model, geometry_recipe(L_c, cf, calib))
        tag = method_tag(sp)
        paths = {s: pp.result_path(out, model, GEOMETRY_T, tag, s) for s in range(GEOMETRY_STREAMS)}
        todo = [s for s, p in paths.items() if not os.path.exists(p)]
        if not todo:
            continue
        method = teacher.build_method("lofar", eng, teacher.resolve("lofar", eng, sp["options"]))
        g = teacher.Generator(eng, method, tok, (), cq=32768)
        for s in todo:
            t1 = time.time()
            x = g.forward(pp.stream_ids(tok, GEOMETRY_T, s, books=pp.HELDOUT16), nll=True)
            torch.save({"nll": x.cpu(), "T": GEOMETRY_T, "stream": s}, paths[s] + ".tmp")
            os.replace(paths[s] + ".tmp", paths[s])
            print(f"[geometry] {tag} stream {s} ({time.time() - t1:.0f}s)", flush=True)
        del g, method
        torch.cuda.empty_cache()


def geometry(a):
    """The geometry search of one model (GEOMETRY): perplexity with the pin alone on the held-out books, then the report."""
    grid = [tuple(x) for x in json.loads(a.grid)] if a.grid else None
    if a.one_process:
        geometry_one_process(a.model, a.root, grid, a.gpus.split(","), a.calib)
    elif not a.report_only:
        run_suite(a.model, a.gpus.split(","), geometry_jobs(a.model, grid, a.calib), a.root, a.arena_gb)
    geometry_report(a.model, a.root, grid, calib=a.calib)


def run(a):
    """The RULER and LME job of every recipe of the grid, on the small set (--samples) or the whole validation set."""
    from lofar.engine.capacity import gpu_bytes, gpus_needed
    from lofar.eval.run import method_of
    from lofar.model.registry import arch
    rows_r, rows_l = load_samples(a.samples) if a.samples else ([], [])
    ids_r, ids_l = [rid(x) for x in rows_r], [x["id"] for x in rows_l]
    k0 = gpus_needed(method_of(dict(model=a.model, method="plain")), arch(a.model), 8192, gpu_bytes()) or 0
    g = max(1, k0) if k0 else 0              # a model larger than one GPU: every job takes the group its weights need, as in the suite
    jobs = []
    for r in (json.loads(a.grid) if a.grid else json.load(open(a.grid_file))):
        sp = spec(a.model, r, a.method)
        t = method_tag(sp)
        o = sp["options"]
        jobs.append(Job(f"{t}/ruler", a.method, "ruler", dict(length=LENGTH, data=a.ruler_data, n=a.ruler_n, **json.loads(a.ruler_opts)), options=o,
                        run_opts=dict(ids=ids_r) if ids_r else {}, gpus=g))
        jobs.append(Job(f"{t}/lme", a.method, "lme", dict(data=a.lme_data), options=o, run_opts=dict(ids=ids_l) if ids_l else {},
                        gpus=g))
    if a.benches:                            # e.g. "lme": one benchmark of the grid in this process, the other one elsewhere
        jobs = [j for j in jobs if j.bench in a.benches.split(",")]
    os.makedirs(a.root, exist_ok=True)
    run_suite(a.model, a.gpus.split(","), jobs, a.root, a.arena_gb)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "report", "teach", "full", "mini", "geometry", "rounds"])
    p.add_argument("--model", required=True)
    p.add_argument("--method", default="lofar", help="run: the method of the grid; a baseline's grid entries are its options (methods/options.py); rounds: a comma list")
    p.add_argument("--root", default="", help="results of this tuning; default $LOFAR_OUT/tune/<model>")
    p.add_argument("--samples", default="", help="the small validation set (data/tuning/val_mini.json); default: the whole set")
    p.add_argument("--grid", default="")
    p.add_argument("--grid-file", default="")
    p.add_argument("--gpus", default="0")
    p.add_argument("--arena-gb", type=float, default=None)
    p.add_argument("--ruler-data", default="", help="default: the model's validation RULER, $LOFAR_DATA/ruler/<family>/val")
    p.add_argument("--ruler-n", type=int, default=50, help="samples per task of the validation RULER")
    p.add_argument("--ruler-opts", default="{}", help='run: more options of the RULER benchmark as JSON, e.g. \'{"chat": true}\'')
    p.add_argument("--benches", default="", help="run: only these of ruler,lme (split one grid over two processes / GPUs)")
    p.add_argument("--lme-data", default="", help="default: the synthetic set, $LOFAR_DATA/tuning/lme_syn_v1.json")
    p.add_argument("--T", type=int, default=131072, help="teach: perplexity stream length")
    p.add_argument("--lengths", default="16384,32768,65536,131072", help="teach: passkey lengths")
    p.add_argument("--pk-n", type=int, default=2)
    p.add_argument("--only", default="lbv1,lbv2,ib,niah4,niah4_hint", help="full: comma list of job label prefixes, in the suite's order")
    p.add_argument("--full-root", default=OUTPUTS)
    p.add_argument("--ruler-per-task", type=int, default=15, help="mini: RULER samples per task")
    p.add_argument("--lme-frac", type=float, default=0.3, help="mini: share of the LME items")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--report-only", action="store_true", help="geometry, rounds: only the report of the results present")
    p.add_argument("--config", default="", help="rounds: the file of the rounds; default configs/tuning/<model>/<method>.json")
    p.add_argument("--calib", default="pin", choices=["pin", "pivot1"], help="geometry: the calibration the geometries are compared under")
    p.add_argument("--one-process", action="store_true", help="geometry: load the weights once for every geometry (all --gpus as one spread model)")
    a = p.parse_args()
    a.root = a.root or (f"{OUTPUTS}/tune/geometry" if a.cmd == "geometry" else f"{OUTPUTS}/tune/{a.model}")
    a.ruler_data = a.ruler_data or data_dir(a.model, "val")
    a.lme_data = a.lme_data or LME_SYN
    {"run": run, "report": report, "teach": teach, "full": full, "mini": mini, "geometry": geometry, "rounds": rounds}[a.cmd](a)
