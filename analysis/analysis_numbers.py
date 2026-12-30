"""Numbers of the analysis text that no table holds, one labelled line each, from stored results (CPU only).

    python analysis/analysis_numbers.py [--far MODEL KEPT DROPPED ...]

Read under the results root:
  heads/<model>/duoq                        DuoAttention gates per query head (tools/heads.py duo --per_query --tag duoq)
  heads/qwen3-8b/sink_hist.npz              attention on the first 128 tokens in ordinary text (tools/heads.py sinkhist)
  stream_static/scramble_<model>.json       bands scrambled in sets of heads (tools/stream_static.py scramble)
  stream_static/needle_fine_<model>.npz     passkey attention with and without the needle (tools/needle_fine.py)
  the runs of analysis_tables_extra.BAND_DROP on Qwen3-4B-Instruct-2507 (tools/band_drop.py)
  --far: per model two pinned runs, the far high- and mid-frequency bands kept and dropped, given by their tags: the perplexity stream
         of 1M tokens and RULER at 128k of each (tools/far_bands.py; the default tags are the ones it writes)
Retrieval heads are the half of the heads with the larger gates, streaming heads the other half.
A result that is absent is reported as "not found: <path>" and the lines that need it are left out."""
import argparse, json, math, os, re, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE, os.path.join(os.path.dirname(HERE), "tools", "static_attn")]
import analysis_tables_extra as X  # noqa: E402
from lofar.eval.benchmarks.common import model_suffix, rope_dir  # noqa: E402
from lofar.heads import duo  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

SS = f"{OUTPUTS}/stream_static"
NAMES = {"llama3-8b-instruct": "Llama-3-8B", "qwen3-8b": "Qwen3-8B", "qwen3-4b": "Qwen3-4B", "qwen3-4b-instruct": "Qwen3-4B-Instruct-2507"}
# model, tag of the pinned run that keeps the far high- and mid-frequency bands, tag of the run that drops them
FAR = [("llama3-8b-instruct", "lc1536f33fflognpx0", "lc1536f33fs0lognpx0"), ("qwen3-8b", "lc8192f38fflognpx0", "lc8192f38fs0lognpx0")]
SINKS = ("first", "instruction", "sink_rest")               # the regions of tools/needle_fine.py inside the first 128 tokens


class Missing(Exception):
    """A result file that is not there."""


def need(path):
    if not os.path.exists(path):
        raise Missing(path)
    return path


def gates(model):
    return duo.load(need(f"{OUTPUTS}/heads/{model}/duoq/full_attention_heads.tsv"))


def retrieval(model):
    return duo.sparsify(gates(model), 0.5).astype(bool)


def head_sets(model, frac=None):
    """The streaming and retrieval sets of tools/static_attn: in every layer equally many heads from the two ends of the gates; with frac,
    that share of all heads on each side."""
    from static_attn import head_sets as sets
    gates(model)
    return sets(model, frac)


def balanced_sets(model):
    print(f"{NAMES[model]}: heads on each side when every layer gives equally many streaming and retrieval heads: {int(head_sets(model)['streaming'].sum())}")


def tenth_sets(model):
    g, s = gates(model), head_sets(model, 0.1)
    print(f"{NAMES[model]}: the tenth of all heads with the lowest / the highest gates, spread over the layers as the sets above: "
          f"{int(s['streaming'].sum())} / {int(s['retrieval'].sum())} heads, mean gate {g[s['streaming']].mean():.3f} / {g[s['retrieval']].mean():.3f}")


def gate_zero(model):
    z = gates(model) <= 0
    print(f"{NAMES[model]}: heads whose gate is zero: {int(z.sum())}, share of them in the first twelve layers: {100 * z[:12].sum() / z.sum():.1f}%")


def scramble_windows(model):
    d = json.load(open(need(f"{SS}/scramble_{model}.json")))
    s, r = (np.array(d[f"fast | layer-balanced {side}"]["nll"]) for side in ("streaming", "retrieval"))      # per window
    print(f"{NAMES[model]}: windows on which scrambling the high-frequency bands costs more in the streaming heads than in the retrieval heads: "
          f"{int((s > r).sum())} of {len(s)}")


def sink_experiment(model):
    name, z = NAMES[model], np.load(need(f"{SS}/needle_fine_{model}.npz"))
    ix = {str(r): i for i, r in enumerate(z["regions"])}
    far = [i for i, d in enumerate(z["depths"]) if d > 4096]
    m = z["mass"][:, far].mean((1, 2)).astype(np.float64)    # (with the needle / without it, region, layer, head): mean over depths and keys
    g, ret = gates(model), retrieval(model)
    nd, sink = m[0, ix["needle"]], sum(m[:, ix[r]] for r in SINKS)
    freed = nd - m[1, ix["needle"]]                          # the attention a head takes off the needle's positions once it is gone
    moved = lambda x, sel: 100 * float((x[1] - x[0])[sel].sum() / freed[sel].sum())      # share of it that a region gains, in a set of heads
    print(f"{name}: share of all attention on the needle that comes from retrieval heads: {100 * nd[ret].sum() / nd.sum():.1f}%")
    big = nd > 0.5
    print(f"{name}: heads with more than half of their attention on the needle: {int(big.sum())}, of which retrieval heads: {int((big & ret).sum())}")
    print(f"{name}: mean attention on the needle of a streaming head / of a retrieval head: {100 * nd[~ret].mean():.1f}% / {100 * nd[ret].mean():.1f}%")
    print(f"{name}: freed needle attention that moves to the first 128 tokens, all retrieval heads: {moved(sink, ret):.1f}%")
    mid = ret.copy(); mid[:6] = mid[18:] = False
    print(f"{name}: the same for the retrieval heads of layers 7 to 18: {moved(sink, mid):.1f}%, to the first token alone: {moved(m[:, ix['first']], mid):.1f}%")
    l, h = np.unravel_index(np.minimum(nd, sink[1]).argmax(), nd.shape)
    print(f"{name}: the head that switches most completely (layer {l + 1}, head {h + 1}): {100 * nd[l, h]:.1f}% of its attention on the needle, "
          f"{100 * sink[1][l, h]:.1f}% on the first 128 tokens without it")
    one = g >= 1
    print(f"{name}: heads whose gate is one: {int(one.sum())}; freed needle attention that moves to the first 128 tokens: {moved(sink, one):.1f}%")
    top = np.zeros_like(one); top.flat[np.argsort(-np.where(one, nd, -1), axis=None)[:12]] = True
    print(f"{name}: the same for the twelve of them with the most attention on the needle: {moved(sink, top):.1f}%")


def sink_heads(model):
    z = np.load(need(f"{OUTPUTS}/heads/{model}/sink_hist.npz"))
    dom = z["sum"] / z["count"].sum(-1) > 0.5                # a head's mean attention on the first 128 tokens over the queries
    print(f"{NAMES[model]}: heads with more than half of their attention on the first 128 tokens in ordinary text: {int(dom.sum())}, "
          f"of which retrieval heads: {int((dom & retrieval(model)).sum())}")


def value_prefix(pred, gold):
    """A key-value answer cut off inside its value: the value characters after " is", "ok" when the gold value starts with them, "wrong"
    when it does not, "short" with fewer than 5 of them."""
    v = re.match(r"[0-9a-f-]*", pred.partition(" is")[2].lstrip(" :*`\"'\n")).group(0)
    return "short" if len(v) < 5 else "ok" if gold.startswith(v) else "wrong"


def band_drop():
    name, benches = NAMES[X.BAND_DROP_MODEL], ("LongMemEval", "RULER", "LongBench v1", "LongBench v2", "InfiniteBench")
    labels = ("unmodified", "far high-frequency bands removed", "far high- and mid-frequency bands removed")
    res = [X.band_drop_scores(tag) for _, tag in X.BAND_DROP]
    for (five, t), lab in zip(res[1:], labels[1:]):
        if None not in res[0][0] + five:
            d = [b - a for a, b in zip(res[0][0], five)]
            k = int(np.argmax(np.abs(d)))
            print(f"{name}, {lab}: largest change of the five benchmark scores: {abs(d[k]):.1f} points ({benches[k]}); "
                  f"scores rising / falling: {sum(x > 0 for x in d)} / {sum(x < 0 for x in d)}")
        if res[0][1] is not None and t is not None:
            lost = [round((res[0][1][k] - t[k]) * 50 / 100) for k in ("niah_multikey_2", "niah_multikey_3")]
            print(f"{name}, {lab}: items lost of 50 on the multi-key needles of level 2 / level 3: {lost[0]} / {lost[1]}")
    for (_, tag), lab in zip(X.BAND_DROP, labels):
        kv = [x for x in X.rows(X.band_drop_dirs(tag)["ib"]).values() if x["task"] == "kv_retrieval"]
        c = [sum(value_prefix(x["pred"], x["answer"][0]) == s for x in kv) for s in ("ok", "wrong", "short")]
        if kv:
            print(f"{name}, {lab}: key-value retrieval answers of {len(kv)} whose value starts as the gold value / differently / "
                  f"with fewer than 5 characters: {c[0]} / {c[1]} / {c[2]}")


def far_perplexity(model, kept, dropped):
    def ppl(tag):                                            # over positions 512k to 1M of the stream of 1M tokens
        f = f"{rope_dir(OUTPUTS, model)}/{model}_stream_T1048576_{tag}_s0_nll.pt"
        if not X.full(os.path.exists(f), 1, f):
            return None
        return math.exp(float(torch.load(f, map_location="cpu", weights_only=True)["nll"][524288:1048576].double().mean()))
    a, b = ppl(kept), ppl(dropped)
    if a is not None and b is not None:
        print(f"{NAMES.get(model, model)}, far high- and mid-frequency bands kept -> dropped ({kept} -> {dropped}): "
              f"perplexity between 512k and 1M tokens {a:.1f} -> {b:.1f}")


def far_ruler(model, kept, dropped):
    a, b = (X.ruler(f"{OUTPUTS}/ruler/long{model_suffix(model)}/131072/{tag}") for tag in (kept, dropped))
    if a is not None and b is not None:
        print(f"{NAMES.get(model, model)}, far high- and mid-frequency bands kept -> dropped ({kept} -> {dropped}): RULER at 128k {a:.1f} -> {b:.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--far", nargs=3, action="append", metavar=("MODEL", "KEPT", "DROPPED"),
                   help=f"a model and the tags of its two pinned runs; may be repeated; default {' / '.join(' '.join(x) for x in FAR)}")
    a = p.parse_args()
    three = ("llama3-8b-instruct", "qwen3-8b", "qwen3-4b")
    steps = [(balanced_sets, m) for m in three] + [(tenth_sets, m) for m in three[:2]] + [(gate_zero, "qwen3-8b")]
    steps += [(scramble_windows, m) for m in three] + [(sink_experiment, m) for m in three[1:]] + [(sink_heads, "qwen3-8b"), (band_drop,)]
    steps += [(f, *x) for x in (a.far or FAR) for f in (far_perplexity, far_ruler)]
    said = set()
    for f, *args in steps:
        try:
            f(*args)
        except Missing as e:
            if str(e) not in said:
                print(f"not found: {e}")
            said.add(str(e))
