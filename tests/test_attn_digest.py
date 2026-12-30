"""FlashAttention-3 outputs against recorded digests, bit for bit: every way the engine calls attn() (causal prefill, sliding window,
per-slot key counts with and without the decoder's split setting, the far pass with head dim 64 and the sink-scale modifier, keys per
query head with v_head_div, split-KV over many keys, MHA).  A kernel change that must not change results (a refactor, a rebuild from
another source, a new compiler) passes this; one that does change them prints how far each output moved.
  PYTHONPATH=. python tests/test_attn_digest.py            # compare with tests/golden/attn.json
  PYTHONPATH=. python tests/test_attn_digest.py --write    # record the current library's outputs
The digests hold for one GPU model and one torch version (both recorded): the split heuristic reads the number of SMs."""
import argparse, hashlib, json, os, sys

import torch

from lofar.kernels import attn

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "attn.json")
BF, dev = torch.bfloat16, "cuda"


def rnd(*shape, scale=1.0, dtype=BF):
    return (torch.randn(*shape, device=dev, dtype=torch.float32) * scale).to(dtype)


def cases():
    """name -> a function returning (o, lse); inputs are drawn from a fixed seed per case."""
    d = 128
    s = d ** -0.5
    qk = 3 / d ** 0.5                                          # logits of a few units, as in the models

    def prefill(H, Hk, Sq, Sk, causal, window=None):
        def f():
            return attn(rnd(1, Sq, H, d, scale=qk), rnd(1, Sk, Hk, d, scale=qk), rnd(1, Sk, Hk, d), s, causal, window)
        return f

    def decode(B, H, Hk, rows, lo, hi, **kw):
        def f():
            q, K, V = rnd(B, 1, H, d, scale=qk), rnd(B, rows, Hk, d, scale=qk), rnd(B, rows, Hk, d)
            used = torch.randint(lo, hi, (B,), device=dev, dtype=torch.int32)
            return attn(q, K, V, s, seqused_k=used, **kw)
        return f

    def far(c, n, H, Hk, sink, causal=False):
        def f():
            q, K, V = rnd(1, c, H, 64, scale=qk), rnd(1, n, Hk, 64, scale=qk), rnd(1, n, Hk, d)
            sk = None
            if sink:
                b = rnd(1, H, c, scale=0.5, dtype=torch.float32) / s
                dl = (torch.rand(1, H, c, device=dev) * 3.0) / s
                sk = (b.contiguous(), dl.contiguous(), 0.5 / s)
            used = torch.tensor([n - 7], device=dev, dtype=torch.int32)
            return attn(q, K, V, s, causal, seqused_k=used, sink=sk)
        return f

    def per_head(Sq, Sk, H, Hk, causal):
        def f():
            q, K, V = rnd(1, Sq, H, d, scale=qk), rnd(1, Sk, H, d, scale=qk), rnd(1, Sk, Hk, d)
            return attn(q, K, V, s, causal, v_head_div=H // Hk)
        return f

    return {
        "prefill causal GQA 4096": prefill(32, 8, 4096, 4096, True),
        "prefill causal chunk 1024 of 6144 keys": prefill(32, 8, 1024, 6144, True),
        "prefill non-causal 777 x 3001": prefill(32, 8, 777, 3001, False),
        "prefill window (1024, 0)": prefill(32, 8, 4096, 4096, True, (1024, 0)),
        "prefill causal MHA 2048": prefill(32, 32, 2048, 2048, True),
        "prefill causal GQA 40/8 (14B)": prefill(40, 8, 2048, 2048, True),
        "decode B=1 auto splits": decode(1, 32, 8, 65536, 30000, 65536),
        "decode B=8 auto splits": decode(8, 32, 8, 16384, 100, 16384),
        "decode B=44 splits=1 pack": decode(44, 32, 8, 4096, 1, 4096, splits=1, pack=True),
        "decode B=16 MHA splits=1": decode(16, 32, 32, 4096, 1, 4096, splits=1),
        "decode B=1 split-KV 1M keys": decode(1, 32, 8, 1 << 20, (1 << 20) - 5, 1 << 20),
        "far d64/dv128 plain": far(512, 32768, 32, 8, False),
        "far d64/dv128 sink-scale": far(512, 32768, 32, 8, True),
        "far d64/dv128 sink-scale decode row": far(1, 262144, 32, 8, True),
        "v_head_div 4 causal": per_head(2048, 2048, 32, 8, True),
        "v_head_div 4 non-causal 500 x 2600": per_head(500, 2600, 32, 8, False),
    }


def digest(o, lse):
    h = hashlib.sha256()
    h.update(o.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    h.update(lse.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return dict(sha256=h.hexdigest(), o_abs_sum=o.float().abs().sum().item(), lse_sum=lse.float().sum().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="record the current outputs as the reference")
    args = ap.parse_args()
    env = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    got = {}
    for name, f in cases().items():
        torch.manual_seed(0)
        o, lse = f()
        torch.cuda.synchronize()
        got[name] = digest(o, lse)
    if args.write:
        os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
        with open(GOLDEN, "w") as fh:
            json.dump(dict(env=env, cases=got), fh, indent=1)
        print(f"wrote {len(got)} digests to {GOLDEN} ({env['gpu']}, torch {env['torch']})")
        return
    ref = json.load(open(GOLDEN))
    if ref["env"] != env:
        print(f"note: recorded on {ref['env']}, running on {env}; digests may differ for that reason alone")
    bad = 0
    for name, g in got.items():
        r = ref["cases"].get(name)
        if r is None:
            print(f"  new   {name}")
            continue
        if g["sha256"] == r["sha256"]:
            print(f"  same  {name}")
            continue
        bad += 1
        do = abs(g["o_abs_sum"] - r["o_abs_sum"]) / max(abs(r["o_abs_sum"]), 1e-30)
        dl = abs(g["lse_sum"] - r["lse_sum"]) / max(abs(r["lse_sum"]), 1e-30)
        print(f"  DIFF  {name}: relative change of sum|o| {do:.2e}, of sum(lse) {dl:.2e}")
    print(f"{len(got) - bad} of {len(got)} bit-identical")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
