"""A suite is the full matrix for one model as data: jobs with dependencies, run on whatever GPU is free, resumable from the results
files.  Adding a model means naming it, and an interrupted suite is started again as is.

    python -m lofar.cli suite --model M --gpus 0,1,2
"""
import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time

from lofar.engine.capacity import gpu_bytes, gpus_needed
from lofar.eval.run import method_of
from lofar.methods.options import CALIBRATED
from lofar.model.registry import arch, entry
from lofar.model.spec import snapshot


@dataclasses.dataclass
class Job:
    label: str
    method: str
    bench: str
    bench_opts: dict = dataclasses.field(default_factory=dict)
    yarn: float = 0.0
    options: dict = dataclasses.field(default_factory=dict)
    after: tuple = ()                      # labels that must finish first (native before the methods that reuse it)
    batch: int = 128
    run_opts: dict = dataclasses.field(default_factory=dict)   # length filter of the run: min_tokens, max_tokens
    gpus: int = 1                          # GPUs the job takes together; 0: every GPU of the suite (prompts that need a spread model)


NATIVE_CUT = {4096: 3500, 8192: 7500, 16384: 15500, 32768: 31500, 65536: 64000, 131072: 120000,   # LongBench's official model2maxlen for a
              262144: 250000}   # model's context window; 65536: Olmo Hybrid's released model; 262144 (not official): Qwen3-4B-Instruct-2507, native jobs not run
BASELINES = ("selfextend", "dpe", "rerope", "dca", "ntk", "jetlong")
LENGTH_FREE = ("rerope", "dca", "jetlong")              # baselines that can claim anything past the calibrated length
SHORT = ("mmlu", "gsm8k", "math500", "humaneval", "mmlu_pro")


def has_chat_template(model):
    root = snapshot(entry(model).repo)
    return os.path.exists(f"{root}/chat_template.jinja") or "chat_template" in json.load(open(f"{root}/tokenizer_config.json"))


def matrix(model, with_lofar=True):
    """The paper's evaluation for one model, in this order: short tasks, LME, RULER, LongBench, InfiniteBench, 4-needle.  A model of
    the paper runs every method at its setting of the paper (lofar/settings.py), any other model at the methods' defaults."""
    from lofar import settings
    from lofar.methods.lofar import RECIPES
    a = arch(model)
    yarn = 131072.0 / entry(model).train
    plain_rope = a.rope_type == "default"             # a model with scaled frequencies of its own takes neither YaRN nor NTK
    methods = ([("yarn", dict(method="plain", yarn=yarn))] if plain_rope and yarn > 1 else []) + [(m, dict(method=m)) for m in BASELINES if plain_rope or m != "ntk"]
    if with_lofar and model in RECIPES:
        methods.append(("lofar", dict(method="lofar")))
    if model in settings.PAPER:
        column = {m: c for c, m in settings.METHODS.items() if c != "yarn"}
        paper = {name: settings.spec(model, "yarn" if name == "yarn" else column[name]) for name, _ in methods}
        methods = [(name, dict(method=s["method"], yarn=s["yarn"], options=s["options"])) for name, s in paper.items()]
    cut = NATIVE_CUT[entry(model).train]
    per_gpu = gpu_bytes()
    jobs = []

    def gpus_at_128k(kw):
        """GPUs one prompt of the calibrated length takes with this method; 0: all there are."""
        return gpus_needed(method_of(dict(model=model, **kw)), a, CALIBRATED + 2048, per_gpu) or 0

    wide = {name: gpus_at_128k(kw) for name, kw in methods}

    def add(bench, opts=None, native=True, native_opts=None, label=None, run_opts=None, long=False):
        label = label or bench
        native_label = None
        if native:
            native_label = f"{label}/native"
            jobs.append(Job(native_label, "plain", bench, native_opts if native_opts is not None else (opts or {})))
        for name, kw in methods:
            jobs.append(Job(f"{label}/{name}", bench=bench, bench_opts=opts or {}, after=(native_label,) if native_label else (), run_opts=run_opts or {},
                            gpus=wide[name] if long else 1, **kw))

    for name, kw in methods:                  # perplexity along 1M tokens, then the passkey length sweep
        jobs.append(Job(f"nll/{name}", bench="nll", bench_opts=dict(T=1048576), **kw))
    jobs.append(Job("nll/native", "plain", "nll", dict(T=1048576)))
    for name, kw in methods:
        jobs.append(Job(f"sweep/{name}", bench="sweep", **kw))
    from lofar.eval.benchmarks.perplexity import XLONG30
    for T, label in ((2097152, "nll2m"), (4194304, "nll4m")):     # longer streams: the length-free baselines, and LoFaR at 4M
        for name, kw in methods:
            if name in LENGTH_FREE or (name == "lofar" and T == 4194304):
                jobs.append(Job(f"{label}/{name}", bench="nll", bench_opts=dict(T=T, books=XLONG30), **kw))
    for t in SHORT:
        add(t)
    add("lme", native=False, long=True)
    add("ruler", dict(length=131072), native=False, long=True)
    add("lbv1", native_opts=dict(trunc=cut), long=True)
    add("lbv2", dict(trunc=120000), native_opts=dict(trunc=cut), long=True)
    add("ib", dict(trunc=127000, per_task=100), native=False, long=True)
    add("niah4", native=False, run_opts=dict(max_tokens=140000), long=True)
    add("niah4", dict(hint=True), native=False, label="niah4_hint", run_opts=dict(max_tokens=140000), long=True)
    for name, kw in methods:                  # beyond the calibrated length: spread over the GPUs when a prompt asks for it
        jobs.append(Job(f"niah4_long/{name}", bench="niah4", run_opts=dict(min_tokens=140000), gpus=0, **kw))
        jobs.append(Job(f"niah4_hint_long/{name}", bench="niah4", bench_opts=dict(hint=True), run_opts=dict(min_tokens=140000), gpus=0, **kw))
    if not has_chat_template(model):          # a base model takes the teacher-forced tasks and the benchmarks with a plain prompt
        jobs = [j for j in jobs if j.bench in ("nll", "sweep", "ruler", "lbv1")]
    k0 = gpus_needed(method_of(dict(model=model, method="plain")), a, 8192, per_gpu) or 0     # GPUs the weights alone need
    for j in jobs:                            # a model larger than one GPU: every job takes a group of k0 at least
        if j.gpus:
            j.gpus = max(j.gpus, k0) if k0 else 0
    return jobs


def _job(gpu, model, job, root, batch, arena_gb):
    from lofar.eval.run import run
    spec = dict(model=model, method=job.method, yarn=job.yarn, options=job.options, batch=job.batch, arena_gb=arena_gb)
    if job.bench in ("nll", "sweep", "passkey"):       # teacher-forced: one process, on one GPU or on the group a large model needs
        from lofar.eval.runner import visible
        os.environ["CUDA_VISIBLE_DEVICES"] = visible(",".join(map(str, gpu)))
        if len(gpu) > 1:
            spec["devices"] = [f"cuda:{i}" for i in range(len(gpu))]
        from lofar.eval import teacher
        if job.bench == "nll":
            teacher.nll(spec, root=root, **job.bench_opts)
        elif job.bench == "passkey":                   # given lengths (bench_opts lengths, n per depth), three depths each, no stop rule
            from lofar.eval.benchmarks import passkey as pk
            lengths, n = job.bench_opts["lengths"], job.bench_opts.get("n", 3)
            loaded = teacher.load(spec, max(lengths) + 8192)
            for L in lengths:
                r = [teacher.passkey(spec, L, D, n, root=root, g_loaded=loaded) for D in pk.depths(L)]
                print(f"[passkey] {job.label} L={L}: {sum(s['ok'] for x in r for s in x['samples'])}/{sum(len(x['samples']) for x in r)}", flush=True)
        else:
            teacher.sweep(spec, root=root)
    elif job.bench == "niah4" and "min_tokens" in job.run_opts and job.method != "lofar":
        niah_stop_at_zero(spec, job.bench_opts, job.run_opts["min_tokens"], [str(g) for g in gpu], root)
    else:
        run(spec, job.bench, job.bench_opts, [str(g) for g in gpu], root, **job.run_opts)


def niah_stop_at_zero(spec, bench_opts, min_tokens, gpus, root):
    """A baseline's 4-needle lengths from min_tokens up, one at a time from short to long, none after a length where it passed no item
    (a baseline at 0 is not run at longer lengths).  The length just below min_tokens comes from the job of the shorter lengths,
    which runs first."""
    import numpy as np
    from lofar.eval import benchmarks
    from lofar.eval.run import method_tag, run
    b = benchmarks.make("niah4", model=spec["model"], **bench_opts)
    tag = method_tag(spec)
    shorter = [L for L in b.lens if L < min_tokens]
    prev = max(shorter) if shorter else None
    nostop = os.environ.get("LOFAR_N4_NOSTOP") == "1"     # run every length, also after a length at 0
    only = {int(x) for x in os.environ.get("LOFAR_N4_ONLY", "").split(",") if x}   # these lengths only (one machine per length)
    for L in sorted(L for L in b.lens if L >= min_tokens and (not only or L in only)):
        if prev is not None and not nostop:
            got = [r["correct"] for r in b.read_rows(root, spec["model"], tag) if r.get("T") == prev]
            if got and float(np.mean(got)) == 0.0:
                print(f"[niah4] {spec['model']} / {tag}: 0% at {prev}, longer lengths not run", flush=True)
                return
        run(spec, "niah4", bench_opts, gpus, root, min_tokens=L, max_tokens=L + 100)
        prev = L


def run_suite(model, gpus, jobs=None, root=None, arena_gb=None, log_dir=None):
    """Greedy: a free GPU takes the first job whose dependencies are done.  A failed job is reported and its dependants are skipped."""
    from lofar.eval.run import ROOT
    root = root or ROOT
    jobs = jobs if jobs is not None else matrix(model)
    known = {j.label for j in jobs}                    # --only may leave a dependency out: it then counts as met, a method runs without native rows to reuse
    ctx = mp.get_context("spawn")
    free = list(gpus)
    running = {}
    done, failed = set(), set()
    pending = list(jobs)
    t0 = time.time()
    while pending or running:
        started = False
        for j in list(pending):
            if not free:
                break
            after = [d for d in j.after if d in known]
            if any(d in failed for d in after):
                failed.add(j.label)
                pending.remove(j)
                print(f"[suite] skip {j.label}: dependency failed", flush=True)
                continue
            if all(d in done for d in after):
                need = min(j.gpus or len(gpus), len(gpus))
                if need > len(free):                   # a wide job waits for its GPUs; what comes after it waits too, or it would never get them
                    break
                g, free = free[:need], free[need:]
                p = ctx.Process(target=_job, args=(g, model, j, root, j.batch, arena_gb), name=j.label)
                p.start()
                running[p] = (g, j)
                pending.remove(j)
                started = True
                print(f"[suite] {time.time() - t0:7.0f}s start {j.label} on GPU {','.join(map(str, g))}", flush=True)
        for p in list(running):
            if not p.is_alive():
                p.join()
                g, j = running.pop(p)
                free.extend(g)
                (done if p.exitcode == 0 else failed).add(j.label)
                print(f"[suite] {time.time() - t0:7.0f}s {'done' if p.exitcode == 0 else f'FAILED rc={p.exitcode}'} {j.label}", flush=True)
        if not started:
            time.sleep(1)
    print(f"[suite] {model}: {len(done)} done, {len(failed)} failed in {time.time() - t0:.0f}s", flush=True)
    return done, failed
