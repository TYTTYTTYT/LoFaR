"""Numbers of the experiments text and of its appendix that no table holds, one labelled line each, followed in brackets by the
files read for it (paths under the results root; CPU only).

    python analysis/experiment_numbers.py [--vt KEPT DROPPED C05 C2]

Read under the results root:
  cost/<model>_T131072.json       cost of every method for one prompt of 128k (bench/method_cost.py): LoFaR against plain attention,
                                  which is the YaRN row (YaRN changes the rotary frequencies only)
  cost/<model>_roofline.json      a decode step against its memory roofline (bench/decode_roofline.py): bytes read and time
  the perplexity streams of LoFaR and ReRoPE: 1M tokens (positions 64k to 128k) and 4M tokens (positions 2M to 4M)
  lme_llama38binstruct/<tag>/results.jsonl      LongMemEval answers of the eight methods on Llama-3-8B: the share of the answers to
                                  the answerable questions that open by saying that the conversation does not hold the information
  ruler/long_llama38binstruct/131072/<tag>/vt.jsonl      variable tracking of RULER at 128k on Llama-3-8B for LoFaR at its setting
                                  and for four uncalibrated or differently calibrated runs at L_c 1536, first low-frequency plane 33,
                                  given by their tags with --vt: far high- and mid-frequency bands kept, dropped, and dropped
                                  with the calibration at c = 0.5 and at c = 2 (all four written by tools/far_bands.py)
A result that is absent is reported as "not found: <path>" and the lines that need it are left out."""
import argparse, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import paper_data as P  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

COST_MODELS = ("llama3-8b-instruct", "qwen3-8b", "olmo2-7b-instruct")
PPL_MODELS = ("llama3-8b-instruct", "qwen3-8b", "qwen3-235b-a22b", "olmo2-7b-instruct")
LLAMA = "llama3-8b-instruct"
VT = ("lc1536f33fflognpx0", "lc1536f33fs0lognpx0", "lc1536f33fs0lognpx0.5", "lc1536f33fs0lognpx2")      # kept, dropped, c = 0.5, c = 2
# An answer counts as a refusal when this pattern matches in its first 400 characters.
REFUSAL = re.compile(r"(i apologi[sz]e|i'm sorry|i am sorry|sorry, but|don't have (any |the |enough )?(information|record|access|context)"
                     r"|do not have (any |the |enough )?(information|record|access|context)|no (mention|information|record|indication)"
                     r"|not (mentioned|specified|provided|stated|discussed)|didn't mention|did not mention|haven't (mentioned|shared|told)"
                     r"|have not (mentioned|shared|told)|unable to (find|determine)|cannot (find|determine)|can't (find|determine)|couldn't find"
                     r"|could not find|there is no|there's no|isn't any|no question)", re.I)
COST = [("kv_gb", "keys and values", "GB"), ("prefill_s", "prefill", "s"), ("decode_ms", "decode per token", "ms")]


class Missing(Exception):
    """A result that is not there."""


def need(path):
    if not os.path.exists(path):
        raise Missing(path)
    return path


def src(*paths):
    return "   [" + ", ".join(os.path.relpath(p, OUTPUTS) for p in paths) + "]"


def cost(model, saved):
    """LoFaR against plain attention, and the fastest baseline; the shares saved are collected in `saved`."""
    cfg, f = P.BY[model], need(f"{OUTPUTS}/cost/{model}_T131072.json")
    c = json.load(open(f))
    for tag in (cfg["lofar"], cfg["yarn"]):
        if tag not in c:
            raise Missing(f"{f}: {tag}")
    ours, plain = c[cfg["lofar"]], c[cfg["yarn"]]
    for q, name, unit in COST:
        saved.setdefault(q, []).append(100 * (1 - ours[q] / plain[q]))
        print(f"{cfg['disp']}, one prompt of 128k: {name} of LoFaR {ours[q]:.2f} {unit} against {plain[q]:.2f} {unit} for plain attention ({saved[q][-1]:.0f}% less)" + src(f))
    base = [(c[cfg[k]], lab) for k, lab in P.ROWS if k not in ("lofar", "yarn") and cfg[k] in c]
    if base:
        (pre, a), (dec, b) = min(base, key=lambda x: x[0]["prefill_s"]), min(base, key=lambda x: x[0]["decode_ms"])
        print(f"{cfg['disp']}, one prompt of 128k: fastest other baseline: prefill {pre['prefill_s']:.2f} s ({a}), decode per token {dec['decode_ms']:.2f} ms ({b}); "
              f"plain attention {plain['prefill_s']:.2f} s, {plain['decode_ms']:.2f} ms" + src(f))


def cost_range(saved):
    if saved:
        print(f"LoFaR against plain attention over {len(saved['kv_gb'])} model{'s' * (len(saved['kv_gb']) != 1)}: " + ", ".join(f"{name} {min(saved[q]):.0f}% to {max(saved[q]):.0f}% less" for q, name, _ in COST))


def roofline(model, ratios):
    """Bytes a decode step reads (every weight once, and the keys and values of every layer) and the time it takes: LoFaR / plain."""
    f = need(f"{OUTPUTS}/cost/{model}_roofline.json")
    d = json.load(open(f))
    run = {r["pinned"]: r for r in d["runs"]}                 # pinned: LoFaR's cache; otherwise the plain cache
    if set(run) != {True, False}:
        raise Missing(f"{f}: a plain and a LoFaR run")
    W = d["weights"]["total"] / 2**30
    kv = {k: r["summary"]["attention_gb"] for k, r in run.items()}
    ratios.append(((W + kv[True]) / (W + kv[False]), run[True]["decode_ms"] / run[False]["decode_ms"]))
    print(f"{P.BY[model]['disp']}: a decode step of LoFaR reads {ratios[-1][0]:.3f} times the bytes of plain attention (weights {W:.2f} GiB, keys and values {kv[True]:.2f} against "
          f"{kv[False]:.2f} GiB) and takes {ratios[-1][1]:.3f} times as long ({run[True]['decode_ms']:.2f} against {run[False]['decode_ms']:.2f} ms)" + src(f))


def roofline_range(ratios):
    if ratios:
        b, t = zip(*ratios)
        print(f"decode step of LoFaR against plain attention over {len(ratios)} model{'s' * (len(ratios) != 1)}: {min(b):.2f} to {max(b):.2f} times the bytes, {min(t):.2f} to {max(t):.2f} times as long")


def stream_ppl(model, key, a, b, T):
    f = need(P.stream(model, P.BY[model][key], T))
    return P.pp.perplexity(P.pp.read_nll(f), a, b), f


def ppl_native_range(model):
    v, f = stream_ppl(model, "lofar", 65536, 131072, 1048576)
    print(f"{P.BY[model]['disp']}: perplexity of LoFaR between 64k and 128k: {v:.1f}" + src(f))


def ppl_4m(model, key, name):
    v, f = stream_ppl(model, key, 2097152, 4194304, 4194304)
    print(f"{P.BY[model]['disp']}: perplexity of {name} between 2M and 4M: {v:.1f}" + src(f))


def refusals(model, key, name):
    f = need(P.run_dir("lme", model, P.BY[model][key]) + "/results.jsonl")
    rows = {}
    for line in open(f):
        try:
            x = json.loads(line); rows[x["question_id"]] = x
        except ValueError:
            pass
    ans = [x for x in rows.values() if not x["question_id"].endswith("_abs")]      # the answerable questions
    n = sum(bool(REFUSAL.search(x["prediction"][:400])) for x in ans)
    print(f"{P.BY[model]['disp']}, {name}: answers to the {len(ans)} answerable LongMemEval questions that say the conversation does not hold the information: {100 * n / len(ans):.1f}%" + src(f))


def vt(tag, what):
    """RULER variable tracking at 128k on Llama-3-8B: the first 50 items, as in the tables."""
    f = need(P.run_dir("ruler", LLAMA, tag) + "/vt.jsonl")
    rr = {}
    for line in open(f):
        x = json.loads(line); rr[x["index"]] = x["score"]
    if len(rr) < 50:
        raise Missing(f"{f}: 50 items ({len(rr)} there)")
    print(f"{P.BY[LLAMA]['disp']}, RULER variable tracking at 128k, {what} ({tag}): {100 * np.mean([rr[i] for i in sorted(rr)[:50]]):.1f}" + src(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vt", nargs=4, default=VT, metavar=("KEPT", "DROPPED", "C05", "C2"),
                   help="tags of the four runs of the variable-tracking comparison on llama3-8b-instruct; default " + " ".join(VT))
    a = p.parse_args()
    saved, ratios = {}, []
    names = dict(P.ROWS)
    steps = [(cost, m, saved) for m in COST_MODELS] + [(cost_range, saved)] + [(roofline, m, ratios) for m in COST_MODELS] + [(roofline_range, ratios)]
    steps += [(ppl_native_range, m) for m in PPL_MODELS] + [(ppl_4m, m, k, n) for m in PPL_MODELS for k, n in (("lofar", "LoFaR"), ("rerope", "ReRoPE"))]
    steps += [(refusals, LLAMA, k, names[k]) for k, _ in P.ROWS]
    steps += [(vt, t, w) for t, w in zip(a.vt, ("far high- and mid-frequency bands kept, no calibration", "these bands dropped, no calibration",
                                                "bands dropped, sink pivot with c = 0.5", "bands dropped, sink pivot with c = 2"))]
    steps += [(vt, P.BY[LLAMA]["lofar"], "LoFaR at its setting")]
    print(f"results root: {OUTPUTS}")
    said = set()
    for f, *args in steps:
        try:
            f(*args)
        except Missing as e:
            if str(e) not in said:
                print(f"not found: {e}")
            said.add(str(e))
