"""Decode of one sequence at batch 1 against its memory roofline.

A decode step at long context is bound by what it must read: every weight once (matrix-vector products) and, per layer, the keys
and values the attention needs.  For the plain cache (method ntk: the same kernels as unmodified RoPE) and for LoFaR this script
  1. counts the bytes a step has to read (weights; keys and values per field) and the multiply-adds, from the shapes in use;
  2. runs a real prefill of T tokens and a generation (bench/method_cost.py's protocol) and measures the step: ms per token as
     generated, the captured graph alone, and the GPU time of every kernel of the step (eager run under the profiler);
  3. measures what this GPU can read per second (a plain reduction over a large tensor), and
  4. prints, per group of kernels, bytes, the time those bytes need at that rate, the time measured, and the gap.
Stores hold real keys and values (attention kernels are a few percent slower on real data than on an empty store).

  CUDA_VISIBLE_DEVICES=N python bench/decode_roofline.py --model qwen3-8b [--out FILE.json]
  --methods ntk,lofar   --T 131072   --recipe '{...}' (default: the model's settings of lofar.settings)

Output: <results root>/cost/<model>_roofline.json (analysis/experiment_numbers.py reads the bytes and the time of a step from it)."""
import argparse, json, os, re, sys, time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lofar import settings
from lofar.engine.capacity import heap_gb
from lofar.engine.engine import Engine
from lofar.engine.generate import Generator
from lofar.eval.benchmarks import perplexity as pp
from lofar.methods import build
from lofar.methods.options import resolve
from lofar.model.spec import snapshot
from lofar.paths import OUTPUTS

GROUPS = [("attention main", r"FlashAttnFwdSm90|FlashAttnFwdSm80"), ("attention combine (split-KV)", r"FlashAttnFwdCombine"),
          ("attention count", r"prepare_varlen|prepare_scheduler"),
          ("matrix-vector products", r"nvjet|gemm|gemv|splitKreduce|cublas|gemv_kernel"),
          ("qkv (norm, rotation, store)", r"qkv_kernel"), ("sink pass + merge", r"sink_merge_kernel|merge_kernel|merge_parts_kernel|merge_chunks_kernel|near_parts_kernel"),
          ("residual / norm / gate", r"combine_kernel|gate_kernel|norm_kernel")]


def group_of(name):
    for g, rx in GROUPS:
        if re.search(rx, name):
            return g
    return "other (PyTorch kernels)"


from gpu_alone import Sampler, wait_alone


def bandwidth(dev, gb=8.0):
    """Bytes per second this GPU reads in a plain reduction (best of three operations and five runs each): the rate a kernel that only
    streams memory can reach."""
    n = int(gb * 2**30)
    x = torch.empty(n // 2, device=dev, dtype=torch.int16).random_(-9, 9)
    best = {}
    ops = {"sum int16": lambda: x.sum(), "max int16": lambda: x.max(), "sum bf16 view": lambda: x.view(torch.bfloat16).sum(dtype=torch.float32)}
    for name, f in ops.items():
        f(); torch.cuda.synchronize()
        t = []
        for _ in range(5):
            torch.cuda.synchronize(); t0 = time.perf_counter(); f(); torch.cuda.synchronize(); t.append(time.perf_counter() - t0)
        best[name] = n / min(t)
    del x
    return best


def weights_bytes(eng):
    """Bytes of every matrix a decode step multiplies with (the embedding row aside)."""
    a = eng.a
    per_layer = ((a.H + 2 * a.Hk) * a.d * a.D + a.D * a.H * a.d + 3 * a.D * a.M) * 2
    return dict(per_layer=per_layer, head=a.vocab * a.D * 2, total=per_layer * a.layers + a.vocab * a.D * 2)


def attention_bytes(a, m, T, pinned):
    """Bytes of keys and values one decode step at row T reads, per layer, by field.  flops: multiply-adds of the scores and of the
    weighted sum of values, per layer, over all query heads."""
    kv = lambda n, dk: (n * a.Hk * dk * 2, n * a.Hk * a.d * 2)
    out = {}
    if not pinned:
        out["all keys"] = dict(n=T, kdim=a.d, k=kv(T, a.d)[0], v=kv(T, a.d)[1])
    else:
        from lofar.methods.lofar import FAR_DIM
        L, ns = m.L, m.ns
        nf = max(0, T - L - ns)
        kd = a.d if getattr(m, "far_full", False) or getattr(m, "far_wide", False) else FAR_DIM
        out["far"] = dict(n=nf, kdim=kd, k=kv(nf, kd)[0], v=kv(nf, kd)[1])
        out["near"] = dict(n=min(T, L + 1), kdim=a.d, k=kv(L + 1, a.d)[0], v=kv(L + 1, a.d)[1])
        out["sink"] = dict(n=ns, kdim=a.d, k=kv(ns, a.d)[0], v=kv(ns, a.d)[1])
    for f in out.values():
        f["bytes"] = f["k"] + f["v"]
        f["flops"] = 2 * f["n"] * a.H * (f["kdim"] + a.d)
    return out


def kernels(fn, n=20):
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    tot = lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
    gpu = lambda e: "CUDA" in str(getattr(e, "device_type", "")).upper()          # the kernels themselves, not the operators that launch them
    ev = sorted([e for e in prof.key_averages() if tot(e) > 0 and gpu(e)], key=tot, reverse=True)
    return [dict(name=e.key, ms=tot(e) / n / 1e3, calls=e.count / n) for e in ev]


def graph_timeline(graphs, n=20):
    """The captured step as it replays: every kernel's time inside the graph, the busy time of the GPU and the wall time of a step
    (first kernel start to last kernel end), from the profiler's kernel records.  idle = wall - busy: the GPU waiting between kernels."""
    for g in graphs:
        g.replay()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            for g in graphs:
                g.replay()
            torch.cuda.synchronize()
    ev = [e for e in prof.events() if "CUDA" in str(getattr(e, "device_type", "")).upper() and e.time_range.end > e.time_range.start
          and not e.name.startswith("Mem")]
    ev.sort(key=lambda e: e.time_range.start)
    if not ev:
        return None
    by = {}
    for e in ev:
        d = by.setdefault(e.name, [0.0, 0]); d[0] += (e.time_range.end - e.time_range.start) / 1e3; d[1] += 1
    busy = sum(v[0] for v in by.values()) / n
    # wall per step: split the records into n runs of equal count
    per = len(ev) // n
    walls = [(ev[(i + 1) * per - 1].time_range.end - ev[i * per].time_range.start) / 1e3 for i in range(n)] if per * n == len(ev) else []
    return dict(busy_ms=busy, wall_ms=float(np.median(walls)) if walls else None, kernels_per_step=len(ev) / n,
                kernels=sorted([dict(name=k, ms=v[0] / n, calls=v[1] / n) for k, v in by.items()], key=lambda x: -x["ms"]))


def one(eng, tok, ids, method, options, T, new):
    m = build(method, eng, resolve(method, eng, options))
    g = Generator(eng, m, tok, (), cq=32768)
    runs = []
    for _ in range(3):
        torch.cuda.synchronize()
        _, info = g.generate_one(ids, new, eos=())
        torch.cuda.synchronize()
        runs.append(dict(prefill_s=info["prefill_s"], decode_ms=info["decode_s"] / (info["n_gen"] - 1) * 1e3))
    dec = next(iter(g.dec.values()))
    pinned = hasattr(dec, "Kn")
    graphs = list(dec.graphs.values())[-1]
    with torch.no_grad():
        rep = []
        with Sampler() as smp:                                  # the GPU's clock and power while the step replays
            for _ in range(8):
                torch.cuda.synchronize(); t = time.perf_counter()
                for _ in range(100):
                    for gr in graphs:
                        gr.replay()
                torch.cuda.synchronize(); rep.append((time.perf_counter() - t) / 100 * 1e3)
        if pinned:
            mode = list(dec.graphs)[-1]
            fn = lambda: [dec._run(seg, mode) for seg in dec.seg]
        else:
            active = next(iter(dec.graphs))
            fn = lambda: [sg.run(dec, active) for sg in dec.seg]
        ks = kernels(fn)
        tl = graph_timeline(graphs)
    res = dict(method=method, tag=m.tag(), pinned=pinned, fused=bool(getattr(dec, "fused", False)), runs=runs,
               decode_ms=float(np.median([r["decode_ms"] for r in runs[1:]])), prefill_s=float(np.median([r["prefill_s"] for r in runs[1:]])),
               replay_ms=min(rep), gpu=smp.summary(), kernels=ks, graph=tl, attention=attention_bytes(eng.a, m, T, pinned))
    del g, dec
    eng.arena.release(0)
    return res


def report(res, W, bw, layers):
    by = {}
    for k in res["kernels"]:
        g = group_of(k["name"])
        by.setdefault(g, [0.0, 0.0])
        by[g][0] += k["ms"]; by[g][1] += k["calls"]
    att = sum(f["bytes"] for f in res["attention"].values()) * layers
    need = {"matrix-vector products": W["total"], "attention main": att}
    tot_ms = sum(v[0] for v in by.values())
    print(f"\n== {res['method']} {res['tag']}{' (fused decode)' if res['fused'] else ''}: {res['decode_ms']:.3f} ms per token as generated, graph alone "
          f"{res['replay_ms']:.3f} ms, kernels (eager) {tot_ms:.3f} ms")
    print(f"   {'group':34s} {'calls':>6s} {'measured ms':>12s} {'bytes read':>11s} {'ms at bandwidth':>16s} {'gap ms':>8s} {'rate TB/s':>10s}")
    floor = 0.0
    for g, (ms, calls) in sorted(by.items(), key=lambda x: -x[1][0]):
        b = need.get(g)
        if b:
            lo = b / bw * 1e3; floor += lo
            print(f"   {g:34s} {calls:6.0f} {ms:12.3f} {b / 2**30:9.2f} GB {lo:16.3f} {ms - lo:8.3f} {b / (ms / 1e3) / 1e12:10.2f}")
        else:
            print(f"   {g:34s} {calls:6.0f} {ms:12.3f} {'-':>11s} {'-':>16s} {ms:8.3f}")
    print(f"   roofline of the step (bytes at {bw / 1e12:.2f} TB/s): {floor:.3f} ms; measured {res['decode_ms']:.3f} ms = {res['decode_ms'] / floor:.2f}x the roofline")
    gp = res.get("gpu")
    if gp:
        print(f"   GPU while the step replays: clock {gp['clock_mhz']:.0f} MHz, power {gp['power_w']:.0f} W, power-cap throttle in {gp['power_cap_share'] * 100:.0f}% of {gp['samples']} samples")
    tl = res.get("graph")
    if tl:
        gby = {}
        for k in tl["kernels"]:
            gby[group_of(k["name"])] = gby.get(group_of(k["name"]), 0.0) + k["ms"]
        print(f"   inside the graph: {tl['kernels_per_step']:.0f} kernels per step, busy {tl['busy_ms']:.3f} ms, wall {tl['wall_ms'] if tl['wall_ms'] is None else round(tl['wall_ms'], 3)} ms"
              + (f", idle between kernels {tl['wall_ms'] - tl['busy_ms']:.3f} ms" if tl["wall_ms"] else "") + "; by group: "
              + ", ".join(f"{g} {v:.3f}" for g, v in sorted(gby.items(), key=lambda x: -x[1])))
    for name, f in res["attention"].items():
        print(f"      per layer, {name:9s}: {f['n']:7d} keys, key width {f['kdim']:3d}: keys {f['k'] / 2**20:7.1f} MB + values {f['v'] / 2**20:7.1f} MB, "
              f"{f['flops'] / 1e9:.2f} G multiply-adds")
    return dict(groups={g: dict(ms=v[0], calls=v[1]) for g, v in by.items()}, roofline_ms=floor, attention_gb=att / 2**30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b"); ap.add_argument("--T", type=int, default=131072); ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--methods", default="ntk,lofar"); ap.add_argument("--recipe", default="")
    ap.add_argument("--out", default="", help="default: <results root>/cost/<model>_roofline.json")
    ap.add_argument("--names", type=int, default=0, help="print the N largest kernels by name (to check the grouping)")
    a = ap.parse_args()
    wait_alone()
    bws = bandwidth(torch.device("cuda:0"))             # before the engine takes the GPU's memory for its arena
    bw = max(bws.values())
    torch.cuda.empty_cache()
    eng = Engine(a.model, heap_gb=heap_gb(a.T + a.new))
    tok = AutoTokenizer.from_pretrained(snapshot(eng.entry.repo))
    ids = pp.stream_ids(tok, a.T, 0, n_books=1, books=pp.HELDOUT16)
    W = weights_bytes(eng)
    print(f"{a.model} on {torch.cuda.get_device_name()}: T {a.T}, {eng.a.layers} layers, {eng.a.H} query heads, {eng.a.Hk} key heads, head width {eng.a.d}")
    print("read rate of a plain reduction: " + ", ".join(f"{k} {v / 1e12:.2f} TB/s" for k, v in bws.items()) + f" -> {bw / 1e12:.2f} TB/s")
    print(f"weights a step reads: {W['total'] / 2**30:.2f} GB ({W['per_layer'] / 2**20:.0f} MB per layer, head {W['head'] / 2**20:.0f} MB)")
    out = dict(model=a.model, T=a.T, gpu=torch.cuda.get_device_name(), bandwidth=bws, weights=W, fused_env=os.environ.get("LOFAR_FUSED_DECODE", "0"), runs=[])
    column = {m: c for c, m in settings.METHODS.items()}
    for method in a.methods.split(","):
        paper = a.model in settings.PAPER and method in column              # a model of the paper: the method at its setting there
        opts = dict(recipe=json.loads(a.recipe)) if (a.recipe and method == "lofar") else settings.spec(a.model, column[method])["options"] if paper else {}
        r = one(eng, tok, ids, method, opts, a.T, a.new)
        r["summary"] = report(r, W, bw, eng.a.layers)
        if a.names:
            for k in r["kernels"][:a.names]:
                print(f"      {k['ms']:8.4f} ms {k['calls']:6.1f} calls  [{group_of(k['name'])}]  {k['name'][:150]}")
        out["runs"].append(r)
    path = a.out or f"{OUTPUTS}/cost/{a.model}_roofline.json"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
