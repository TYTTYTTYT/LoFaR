"""GPU workers: one process per GPU group, each with its own engine.  A group is one GPU, or the k GPUs a model needs for its weights,
its layers spread over them; with 8 GPUs and k = 4 two groups run side by side.  Short prompts are split among
the groups once (the continuous batch needs them together); long prompts come from a shared queue, longest first, so that a free group
takes the next one.  Prompts that do not fit one group run last, in one process with the model spread over the GPUs they need."""
import json
import multiprocessing as mp
import os
import queue as Q
import sys
import time

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
_BASE = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x]


def visible(gpu):
    """GPU indices ("1", "0,1") as the CUDA_VISIBLE_DEVICES of a child process.  Under a scheduler's assignment (the inherited list
    holds GPU UUIDs or MIG ids, as under SGE) an index is a position in that list: 0 is the first GPU of the assignment, not the node's
    GPU 0; an index outside it raises.  Unset, or a list of node ids: the ids as they are."""
    idx = [x for x in str(gpu).split(",") if x != ""]
    if not _BASE or all(x.isdigit() for x in _BASE):         # unset, or node ids: the ids as they are
        return str(gpu)
    bad = [i for i in idx if not i.isdigit() or int(i) >= len(_BASE)]
    if bad:
        raise ValueError(f"GPU {bad} outside the {len(_BASE)} GPUs this process was given ({','.join(_BASE)})")
    return ",".join(_BASE[int(i)] for i in idx)


def worker(gpu, spec, short, long_q, out_q):
    os.environ["CUDA_VISIBLE_DEVICES"] = visible(gpu)        # "1,2": the model spread over these GPUs
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if DEV not in sys.path:
        sys.path.insert(0, DEV)
    from transformers import AutoTokenizer

    from lofar.engine.engine import Engine
    from lofar.engine.generate import Generator, sampler, strings_stop
    from lofar.eval.benchmarks.common import eos_ids
    from lofar.methods import build as build_method
    from lofar.methods.options import resolve
    import torch
    eng = Engine(spec["model"], arena_gb=spec.get("arena_gb"), yarn=spec.get("yarn", 0.0), devices=[f"cuda:{i}" for i in range(torch.cuda.device_count())],
                 heap_gb=spec["heap_gb"])
    method = build_method(spec["method"], eng, resolve(spec["method"], eng, spec.get("options", {})))
    tok = AutoTokenizer.from_pretrained(__import__('lofar.model.spec', fromlist=['snapshot']).snapshot(eng.entry.repo))
    g = Generator(eng, method, tok, eos_ids(tok), batch=spec.get("batch", 128), cq=spec.get("cq", 32768))
    if short["choice"]:
        for r, z in g.logits(short["choice"]):
            out_q.put(("logits", r["id"], z.numpy(), dict(prompt_len=len(r["ids"]), n_gen=0)))
    if short["gen"]:
        for r, out, info in g.generate(short["gen"]):
            out_q.put(("tokens", r["id"], out, info))
    while True:
        r = long_q.get()
        if r is None:
            break
        s = sampler(r["sampling"], eng.last.device) if r.get("sampling") else None
        out, info = g.generate_one(r["ids"], r["max_new"], stop_fn=r.get("stop_text") or strings_stop(r.get("stop")), sample=s, eos=r.get("eos"), ban_first=r.get("ban_first"))
        out_q.put(("tokens", r["id"], out, info))
    out_q.put(("done", gpu, None, None))


def group_size(spec, gpus, rows):
    """GPUs one engine of this model needs for prompts of `rows` rows: 1 when the weights fit one GPU."""
    from lofar.engine.capacity import gpu_bytes, gpus_needed
    from lofar.eval.run import method_of
    from lofar.model.registry import arch
    arena = int(spec["arena_gb"] * 2**30) if spec.get("arena_gb") else None
    k = gpus_needed(method_of(spec), arch(spec["model"]), rows, gpu_bytes(), limit=len(gpus), arena=arena)
    if k is None:
        raise RuntimeError(f"{spec['model']} does not fit GPUs {','.join(map(str, gpus))} even for {rows}-row prompts")
    return k


def wide_rows(spec, reqs, gpus, k0=1):
    """(requests that need more GPUs than a group of k0 holds, with the number they need; requests no GPU count holds)."""
    from lofar.engine.capacity import gpu_bytes, gpus_needed
    from lofar.eval.run import method_of
    from lofar.model.registry import arch
    a, m, per = arch(spec["model"]), method_of(spec), gpu_bytes()
    arena = int(spec["arena_gb"] * 2**30) if spec.get("arena_gb") else None
    wide, refused = [], []
    for r in reqs:
        n = gpus_needed(m, a, len(r["ids"]) + r["max_new"], per, limit=len(gpus), arena=arena)
        if n is None:
            refused.append(r)
        elif n > k0:
            wide.append((r, n))
    return wide, refused


def run(spec, gpus, reqs, on_result, short_rows=8192):
    """reqs: {id, ids, max_new, stop, ...}; on_result(kind, id, payload, info) in this process."""
    from lofar.engine.capacity import heap_gb
    spec = {**spec, "heap_gb": heap_gb(max((len(r["ids"]) + r["max_new"] for r in reqs), default=0))}
    ctx = mp.get_context("spawn")
    out_q, long_q = ctx.Queue(maxsize=4096), ctx.Queue()
    for r in reqs:
        if len(r["ids"]) + r["max_new"] <= short_rows:    # short prompts are compared as lists when prefixes are grouped
            r["ids"] = r["ids"].tolist() if hasattr(r["ids"], "tolist") else r["ids"]
    choice = sorted((r for r in reqs if r["max_new"] == 0), key=lambda r: list(r["ids"]))
    gen = [r for r in reqs if 0 < r["max_new"] and len(r["ids"]) + r["max_new"] <= short_rows and not r.get("single")]
    long = sorted((r for r in reqs if r["max_new"] > 0 and (len(r["ids"]) + r["max_new"] > short_rows or r.get("single"))), key=lambda r: -len(r["ids"]))
    k0 = group_size(spec, gpus, short_rows)
    groups = [",".join(map(str, gpus[i:i + k0])) for i in range(0, len(gpus) - k0 + 1, k0)]
    if k0 > 1:
        print(f"[run] {spec['model']} needs {k0} GPUs: {len(groups)} group(s) {' '.join(groups)}" +
              (f", GPU {','.join(map(str, gpus[len(groups) * k0:]))} left out" if len(gpus) % k0 else ""), flush=True)
    wide, refused = wide_rows(spec, long, gpus, k0) if long else ([], [])
    if refused:
        print(f"[run] {len(refused)} prompts need more memory than GPUs {','.join(map(str, gpus))} hold, longest {max(len(r['ids']) for r in refused)} tokens; left to do", flush=True)
    skip = {r["id"] for r in refused} | {r["id"] for r, _ in wide}
    queued = [r for r in long if r["id"] not in skip]
    for r in queued:
        long_q.put(r)

    def serve(ps, alive):
        try:
            while alive:
                try:
                    kind, i, payload, info = out_q.get(timeout=60)
                except Q.Empty:
                    dead = [p for p in ps if p.exitcode not in (None, 0)]
                    if dead:                              # results already delivered are safe; a rerun resumes from the file
                        raise RuntimeError(f"GPU worker died with exit code {dead[0].exitcode}")
                    continue
                if kind == "done":
                    alive -= 1
                else:
                    on_result(kind, i, payload, info)
        except BaseException:                             # nobody will read the workers' results any more, and nothing may hold this process at exit
            for p in ps:
                p.terminate()
            long_q.cancel_join_thread()
            raise
        for p in ps:
            p.join()

    gen.sort(key=lambda r: list(r["ids"]))
    n = len(groups)
    if choice or gen or queued:
        for _ in groups:                              # one end mark per worker, put only when the workers start: a mark nobody takes
            long_q.put(None)                          # would end the spread worker below at once (a resumed run with only wide prompts)
        ps = []
        for i, g in enumerate(groups):
            short = {"choice": choice[i::n], "gen": gen[i::n]}
            p = ctx.Process(target=worker, args=(g, spec, short, long_q, out_q))
            p.start()
            ps.append(p)
        serve(ps, n)
    if wide:
        k = max(c for _, c in wide)
        wgroups = [",".join(map(str, gpus[i:i + k])) for i in range(0, len(gpus) - k + 1, k)]   # one spread worker per group of k GPUs
        print(f"[run] {len(wide)} prompts spread over {k} GPUs, {len(wgroups)} group(s) {' '.join(wgroups)}", flush=True)
        for r, _ in sorted(wide, key=lambda x: -len(x[0]["ids"])):
            long_q.put(r)
        for _ in wgroups:
            long_q.put(None)
        ps = [ctx.Process(target=worker, args=(g, spec, {"choice": [], "gen": []}, long_q, out_q)) for g in wgroups]
        for p in ps:
            p.start()
        serve(ps, len(ps))
    long_q.cancel_join_thread()                       # every worker has ended: what is left in the queue must not hold this process at exit
    if refused:                                       # what fits is done and stored; the run must not look complete
        raise RuntimeError(f"{len(refused)} prompts do not fit GPUs {','.join(map(str, gpus))}, longest {max(len(r['ids']) for r in refused)} tokens")
