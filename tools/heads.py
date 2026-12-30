"""Head analysis (lofar/heads, docs/HEADS.md): streaming and retrieval heads (DuoAttention), how far each head looks, the passkey needle.
Results in $LOFAR_OUT/heads/<model>/.
    CUDA_VISIBLE_DEVICES=0 python tools/heads.py duo --model qwen3-8b                                      # DuoAttention -> duo/
    CUDA_VISIBLE_DEVICES=0 python tools/heads.py duo --model qwen3-8b --per_query --tag duoq     # a gate per query head -> duoq/
    CUDA_VISIBLE_DEVICES=0 python tools/heads.py mass --model qwen3-8b                    # attention mass per region -> mass.json
    CUDA_VISIBLE_DEVICES=0 python tools/heads.py needle --model qwen3-8b   # passkey with and without its needle -> needle.npz / .json
    python tools/heads.py needle --model qwen3-8b --report        # retrieval heads, where their mass goes -> needle_report.json
    CUDA_VISIBLE_DEVICES=0 python tools/heads.py sinkhist --model qwen3-8b   # sink mass per query, not its mean -> sink_hist.npz / .json
    python tools/heads.py sinkhist --model qwen3-8b --report     # switch or constant, where the mass goes -> sink_hist_report.json
    python tools/heads.py release --model llama3.1-8b-instruct      # trained DuoAttention gates against the official release"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def cmd_duo(a):
    from lofar.heads import duo
    over = {k: v for k, v in dict(num_steps=a.steps, context_length_max=a.ctx_max, streaming=a.streaming).items() if v is not None}
    if a.per_query:
        over["per_query"] = True
    if a.ctx_max is None and a.released_ctx:
        over["context_length_max"] = duo.RELEASED_CONTEXT_MAX[a.model]
    out = duo.out_dir(a.model, tag=a.tag)
    g = duo.train(a.model, out, **over)
    print(f"[duo] {out}: gates mean {g.mean():.3f}, {(duo.sparsify(g) == 0).sum()} streaming heads of {g.size} at sparsity 0.5")


def cmd_mass(a):
    from lofar.heads import mass
    print(mass.run(a.model, T=a.T, books=a.books))


def cmd_needle(a):
    from lofar.heads import needle
    if not a.report:
        print(needle.run(a.model, T=a.T, n=a.n))
    print(needle.report(a.model, thr=a.thr))


def cmd_sinkhist(a):
    from lofar.heads import mass
    if not a.report:
        print(mass.run_hist(a.model, T=a.T, books=a.books))
    print(mass.report_hist(a.model, thr=a.thr))


def cmd_release(a):
    from lofar.heads import duo
    print(json.dumps(duo.check_release(a.model, duo_tag=a.tag), indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("duo", help="DuoAttention gate training (official protocol, lofar/heads/duo.py)")
    s.add_argument("--model", required=True)
    s.add_argument("--tag", default="duo", help="output folder under heads/<model>/")
    s.add_argument("--steps", type=int, default=None, help="official: 2000")
    s.add_argument("--ctx_max", type=int, default=None, help="official 32k runs: 32000")
    s.add_argument("--released_ctx", action="store_true", help="the context range of the official release of this model")
    s.add_argument("--streaming", choices=["block", "token"], default=None, help="official training default: block")
    s.add_argument("--per_query", action="store_true", help="one gate per query head (analysis; the official gate is per key-value head)")
    s.set_defaults(fn=cmd_duo)
    s = sub.add_parser("mass", help="attention mass within distances, sinks and streaming masks, per head")
    s.add_argument("--model", required=True)
    s.add_argument("--T", type=int, default=32768)
    s.add_argument("--books", type=int, default=16)
    s.set_defaults(fn=cmd_mass)
    s = sub.add_parser("needle", help="passkey with and without its needle: per-head mass on needle, sinks, question, filler")
    s.add_argument("--model", required=True)
    s.add_argument("--T", type=int, default=32768)
    s.add_argument("--n", type=int, default=10, help="keys per depth")
    s.add_argument("--report", action="store_true", help="analysis only (needle.npz exists)")
    s.add_argument("--thr", type=float, default=0.1, help="needle mass above which a head counts as a retrieval head")
    s.set_defaults(fn=cmd_needle)
    s = sub.add_parser("sinkhist", help="the sink mass of every query: histogram per head, destinations, the largest non-sink key")
    s.add_argument("--model", required=True)
    s.add_argument("--T", type=int, default=32768)
    s.add_argument("--books", type=int, default=16)
    s.add_argument("--report", action="store_true", help="analysis only (sink_hist.npz exists)")
    s.add_argument("--thr", type=float, default=0.1, help="needle mass above which a head counts as a passkey retrieval head")
    s.set_defaults(fn=cmd_sinkhist)
    s = sub.add_parser("release", help="the gates of --tag against DuoAttention's released pattern of the same model")
    s.add_argument("--model", required=True)
    s.add_argument("--tag", default="duo")
    s.set_defaults(fn=cmd_release)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
