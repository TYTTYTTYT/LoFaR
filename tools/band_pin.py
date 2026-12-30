"""The far low-frequency planes at another distance (the slow-band-position table): LoFaR with the low-frequency planes of the far content
keys
  reference   at the distance L_c
  random      each far key at its own random distance in [L_c, half the period of the first low-frequency plane): no fold-back
  half        at L_c / 2, inside the recent field
  query       at 0, the query's own position
  ahead       at -L_c, ahead of the query
The sinks stay at L_c in every condition.  Teacher-forced: perplexity over the 16 held-out PG-19 books x 128k tokens (pg19_heldout16)
and passkey at 128k and 256k.  The recipes of the five conditions are the "slowpos" entries of configs/ablation/<model>.json
(qwen3-8b, llama3-8b-instruct).

    python tools/band_pin.py check   --model qwen3-8b [--gpus 0]   # far_lag = L_c and far_rand = L_c + 1 must equal the reference bit for bit
    python tools/band_pin.py run     --model qwen3-8b [--gpus 0]   # the five conditions, 16 windows each, then the report
    python tools/band_pin.py passkey --model qwen3-8b [--gpus 0]   # the five conditions, passkey at 128k and 256k, 3 depths x 3 keys (seed 1)
    python tools/band_pin.py report  --model qwen3-8b              # the report of the stored windows, no GPU

Results: --root (default $LOFAR_OUT/tune/band_pin), files as eval/benchmarks/perplexity.py and passkey.py lay them out; `check` writes to
<root>_check and exits with 1 when it fails.  Table: analysis/ablation_tables.py."""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lofar.paths import OUTPUTS, REPO  # noqa: E402

T, STREAMS = 131072, 16
PK_LENGTHS, PK_N, PK_SEED = (131072, 262144), 3, 1


def conditions(model):
    """{condition: (tag, run spec)} of the model's "slowpos" entries, the reference first."""
    cfg = json.load(open(f"{REPO}/configs/ablation/{model}.json"))["slowpos"]
    return {k: (v["tag"], dict(model=model, method=v["method"], options=dict(recipe=v["options"]))) for k, v in cfg.items()}


def nll_file(model, tag, s, root):
    from lofar.eval.benchmarks import perplexity as pp
    return pp.result_path(pp.out_dir(model, root), model, T, tag, s)


def run(model, conds, streams, root, devices):
    """One engine for every condition (a second engine in the same process would size its arena with the first one's still
    allocated): each condition gets its own method and generator."""
    import time
    import torch
    from lofar.eval import teacher
    from lofar.eval.benchmarks import perplexity as pp
    eng = tok = None
    os.makedirs(pp.out_dir(model, root), exist_ok=True)
    for name, (tag, sp) in conds.items():
        todo = [s for s in range(streams) if not os.path.exists(nll_file(model, tag, s, root))]
        if not todo:
            continue
        if eng is None:
            eng, _, tok, _ = teacher.load(dict(sp, **devices), T)
        g = teacher.Generator(eng, teacher.build_method(sp["method"], eng, teacher.resolve(sp["method"], eng, sp["options"])), tok, (), cq=32768)
        for s in todo:
            t0 = time.time()
            x = g.forward(pp.stream_ids(tok, T, s, books=pp.HELDOUT16), nll=True)
            torch.save({"nll": x.cpu(), "T": T, "stream": s}, nll_file(model, tag, s, root) + ".tmp")
            os.replace(nll_file(model, tag, s, root) + ".tmp", nll_file(model, tag, s, root))
            print(f"[band] {name} stream {s} ({time.time() - t0:.0f}s)", flush=True)
        del g
        torch.cuda.empty_cache()


def passkey(model, conds, root, devices):
    import torch
    from lofar.eval import teacher
    from lofar.eval.benchmarks import passkey as pk
    eng = tok = None
    rows = {}
    for name, (tag, sp) in conds.items():
        if eng is None:
            eng, _, tok, _ = teacher.load(dict(sp, **devices), max(PK_LENGTHS) + 8192)
        method = teacher.build_method(sp["method"], eng, teacher.resolve(sp["method"], eng, sp["options"]))
        loaded = (eng, method, tok, teacher.Generator(eng, method, tok, (), cq=32768))
        for L in PK_LENGTHS:
            ok = tot = 0
            nll = []
            for D in pk.depths(L):
                r = teacher.passkey(sp, L, D, PK_N, seed=PK_SEED, root=root, g_loaded=loaded)
                ok += sum(x["ok"] for x in r["samples"])
                tot += len(r["samples"])
                nll += [x["nll"] for x in r["samples"]]
            rows[(name, L)] = (ok, tot, sum(nll) / len(nll))
            print(f"[pk] {name} L={L}: {ok}/{tot}, answer NLL {rows[(name, L)][2]:.2f}", flush=True)
        del loaded, method
        torch.cuda.empty_cache()
    print(f"{model}, far low-frequency planes: passkey (3 depths x {PK_N} keys, seed {PK_SEED})")
    print(f"  {'condition':10s} " + " ".join(f"{L // 1024:>4d}k ok   ans-NLL" for L in PK_LENGTHS))
    for name in conds:
        print(f"  {name:10s} " + " ".join(f"{rows[(name, L)][0]:4d}/{rows[(name, L)][1]:<3d} {rows[(name, L)][2]:8.2f}" for L in PK_LENGTHS))


def report(model, conds, root):
    """Perplexity of every condition over the whole windows, their first 32k and their second half, and per book against the reference."""
    import torch
    ref = None
    print(f"{model}, far low-frequency planes: perplexity over {STREAMS} held-out books x {T // 1024}k")
    print(f"  {'condition':10s} {'whole':>8s} {'0-32k':>8s} {'64-128k':>8s}   per book vs reference")
    for name, (tag, _) in conds.items():
        x = torch.stack([torch.load(nll_file(model, tag, s, root), weights_only=False, map_location="cpu")["nll"].double() for s in range(STREAMS)])
        ppl = lambda a, b: math.exp(float(x[:, a:b].mean()))   # noqa: E731
        book = x.mean(1).exp()
        if ref is None:
            ref = book
            cmp = ""
        else:
            d = 100 * (book / ref - 1)
            cmp = f"{float(d.mean()):+.2f}% (worse on {int((d > 0).sum())}/{STREAMS})"
        print(f"  {name:10s} {ppl(0, x.shape[1]):8.2f} {ppl(0, 32768):8.2f} {ppl(65536, x.shape[1]):8.2f}   {cmp}")


def check(model, conds, root, devices):
    """One window with the reference, with far_lag = L_c and far_rand = L_c + 1 (both the reference again: identical values expected)
    and with far_lag = 0 (other values expected).  -> True when all three hold."""
    import torch
    from lofar.eval.run import method_tag
    ref = conds["reference"][1]
    L = ref["options"]["recipe"]["L_c"]
    cc = {"reference": {}, f"lag{L}": {"far_lag": L}, f"rand{L + 1}": {"far_rand": L + 1}, "lag0": {"far_lag": 0}}
    cc = {k: dict(ref, options=dict(recipe=dict(ref["options"]["recipe"], **extra))) for k, extra in cc.items()}
    cc = {k: (method_tag(sp), sp) for k, sp in cc.items()}
    run(model, cc, 1, root, devices)
    x0 = torch.load(nll_file(model, cc["reference"][0], 0, root), weights_only=False)["nll"]
    ok = True
    for name, (tag, _) in list(cc.items())[1:]:
        x = torch.load(nll_file(model, tag, 0, root), weights_only=False)["nll"]
        same = torch.equal(x, x0)
        ok &= same != (name == "lag0")
        print(f"[check] {name}: " + ("identical" if same else f"differs (mean nll {float(x.double().mean()):.4f} vs {float(x0.double().mean()):.4f})"),
              flush=True)
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "run", "passkey", "report"])
    p.add_argument("--model", required=True, help="a model with slowpos entries in configs/ablation")
    p.add_argument("--gpus", default="0", help="one GPU, or several for a model spread over them")
    p.add_argument("--root", default=f"{OUTPUTS}/tune/band_pin")
    a = p.parse_args()
    conds = conditions(a.model)
    if a.cmd == "report":
        report(a.model, conds, a.root)
        sys.exit(0)
    from lofar.eval.run import method_tag
    from lofar.eval.runner import visible
    gpus = a.gpus.split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible(a.gpus)
    devices = dict(devices=[f"cuda:{i}" for i in range(len(gpus))]) if len(gpus) > 1 else {}
    for name, (tag, sp) in conds.items():                  # the stored tags name the result files: they must be the tags of the recipes
        assert method_tag(sp) == tag, (name, method_tag(sp), tag)
    if a.cmd == "check":
        sys.exit(0 if check(a.model, conds, a.root + "_check", devices) else 1)
    if a.cmd == "passkey":
        passkey(a.model, conds, a.root, devices)
    else:
        run(a.model, conds, STREAMS, a.root, devices)
        report(a.model, conds, a.root)
