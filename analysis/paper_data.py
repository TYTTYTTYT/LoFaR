"""Result readers shared by the table and figure generators of the main results (paper_tables.py, fig_paper.py, fig_pareto.py,
experiment_numbers.py).  Settings: one method tag per model and column, from lofar.settings.  Folders: the engine's own names
under the results root lofar.paths.OUTPUTS, so the readers find what `python -m lofar.cli suite`, tools/short_cells.py,
tools/lme_rejudge.py, `python -m lofar.eval.helmet` and tools/helmet_table.py write (<m>: the model's folder suffix, with _raw for
a base model's benchmarks):

  LongMemEval           lme<m>/<tag>/metrics_official.json                     (tools/lme_rejudge.py --paper)
  RULER 128k            ruler/long<m>/131072/<tag>/<task>.jsonl
  LongBench v1 / v2     bench/lbv1<m>/<tag>/, bench/lbv2<m>/<tag>_tr120000/
  InfiniteBench         bench/ib<m>/<tag>_tr127000/
  4 needles             bench/niah4<m>[_hint]/<tag>/
  short tasks           std/<model>/<tag>/<task>.jsonl
  perplexity, passkey   <rope folder>/long/<model>_stream_T1048576_<tag>_s0_nll.pt, <model>_<tag>_L<L>_D<D>.json
  HELMET                helmet/<model>_table.json, for a model of HELMET_SUBSET helmet/<model>_first<N>_table.json
                        (tools/helmet_table.py <results root>/helmet[_first<N>]/<model> --json <that file>)

A reader returns None for a result that is absent or incomplete and says so once ("not found: <path>", "incomplete: <path>").
4 needles: every row of a run folder counts; a run of the suite holds 20 items per length (tools/niah_topup.py adds more)."""
import collections, functools, glob, json, math, os, sys
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lofar import settings  # noqa: E402
from lofar.eval import benchmarks  # noqa: E402
from lofar.eval.benchmarks import passkey as pk, perplexity as pp  # noqa: E402
from lofar.model.registry import entry  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

DISPLAY = {"olmo2-7b-instruct": "OLMo-2-7B", "llama3-8b-instruct": "Llama-3-8B", "gemma2-9b-it": "Gemma-2-9B", "jet-nemotron-4b": "Jet-Nemotron-4B",
           "qwen3-8b": "Qwen3-8B", "qwen3-235b-a22b": "Qwen3-235B-A22B"}
# methods that leave an input inside the training window unchanged: without a short-task run of their own they show the unmodified model's score
SAME = {"qwen3-8b": ("ntk", "rerope"), "llama3-8b-instruct": ("ntk", "dca")}
# 4 needles: the length from which the baselines of a model are not run, their cache does not fit (shown as not run, not as failed)
NORUN = {"qwen3-235b-a22b": {"n4": 1048576, "n4h": 1048576}}
REFERENCE = ("llama3.1-8b-instruct", "plain")           # the reference row: Llama-3.1-8B-Instruct, native 128k window, unmodified
# benchmark name -> (registry name, options): the long-context jobs of the suite (lofar/eval/suite.py)
BENCH = {"lme": ("lme", {}), "ruler": ("ruler", dict(length=131072)), "lbv1": ("lbv1", {}), "lbv2": ("lbv2", dict(trunc=120000)),
         "ib": ("ib", dict(trunc=127000, per_task=100)), "niah4": ("niah4", {}), "niah4_hint": ("niah4", dict(hint=True))}
STD = ["mmlu", "mmlu_pro", "gsm8k", "math500", "humaneval"]
NSTD = {"mmlu": 14042, "mmlu_pro": 1400, "gsm8k": 1319, "math500": 500, "humaneval": 164}       # items of a complete short-task run
PK_N = 9                                                # samples of a complete passkey cell: 3 keys at each of 3 depths
# Models whose HELMET is a partial run (lofar/eval/helmet.py --first N: the first N test items of every dataset), marked with an
# asterisk in the tables.
HELMET_SUBSET = {"qwen3-235b-a22b": 40}


def config(model):
    """A model of the paper: display name, training window, the tag of every column, the factors of YaRN and NTK."""
    t = settings.PAPER[model]
    return dict(model=model, disp=DISPLAY[model], L0=entry(model).train, **t, yf=t["yarn"][len("yarn"):], nf=t["ntk"][len("ntk"):],
                same=SAME.get(model, ()), norun=NORUN.get(model, {}))


MODELS = tuple(config(m) for m in settings.MODELS)      # the order of the tables: shortest window first, the two Qwen3 last
BY = {c["model"]: c for c in MODELS}
MODELS_SHORT = tuple(c for c in MODELS if not entry(c["model"]).raw)        # the short tasks need a chat model
ROWS = [(c, settings.NAMES[c] + (" (ours)" if c == "lofar" else "")) for c in settings.COLUMNS]
_SAID = set()


def full(got, want, path, say=True):
    """True when `path` holds its whole set; otherwise says once (unless say is False) that it is absent or how much of it is there."""
    if got < want and say and path not in _SAID:
        _SAID.add(path)
        print(f"not found: {path}" if not got else f"incomplete: {path} ({got} of {want})")
    return got >= want


@functools.lru_cache(None)
def _bench(name, model):
    reg, opts = BENCH.get(name, (name, {}))
    return benchmarks.make(reg, model=model, **opts)


def run_dir(name, model, tag):
    """The folder of a run of a BENCH benchmark, as the engine names it."""
    b = _bench(name, model)
    return b.run_dir(OUTPUTS, model, tag) if name == "lme" else b.results_path(OUTPUTS, model, tag) if name == "ruler" else b.out_dir(OUTPUTS, model, tag)


def rows(name, model, tag):
    """The rows of a run under bench/, one per item."""
    return _bench(name, model).read_rows(OUTPUTS, model, tag)


def ruler_tasks(model, tag):
    """RULER at 128k by task in percent, the first 50 items of each of the 13 tasks."""
    d = run_dir("ruler", model, tag)
    sc = {}
    for f in sorted(glob.glob(d + "/*.jsonl")):
        rr = {}
        for l in open(f):
            x = json.loads(l); rr[x["index"]] = x["score"]
        if not full(len(rr), 50, f):
            return None
        sc[os.path.basename(f)[:-6]] = 100 * np.mean([rr[i] for i in sorted(rr)[:50]])
    return sc if full(len(sc), 13, d) else None


def ruler(model, tag):
    s = ruler_tasks(model, tag)
    return None if s is None else float(np.mean(list(s.values())))


@functools.lru_cache(None)
def _lme(model, tag):
    f = run_dir("lme", model, tag) + "/metrics_official.json"
    if not os.path.exists(f):
        return full(0, 500, f) or None
    m = json.load(open(f))
    return m if full(m["overall"]["n"], 500, f) else None


def lme(model, tag, key="overall"):
    """LongMemEval accuracy in percent under the official per-type judge prompts; key: overall, a question type or abstention."""
    m = _lme(model, tag)
    return None if m is None else 100 * m[key]["mean"]


def lbv1(model, tag):
    r = rows("lbv1", model, tag)
    if not full(len(r), 3750, run_dir("lbv1", model, tag)):
        return None
    by = collections.defaultdict(list)
    for x in r:
        by[x["id"].split("/")[0]].append(x.get("score", x["correct"]))
    return 100 * float(np.mean([np.mean(v) for v in by.values()]))


def lbv2(model, tag):
    r = rows("lbv2", model, tag)
    return 100 * float(np.mean([x["correct"] for x in r])) if full(len(r), 503, run_dir("lbv2", model, tag)) else None


def ib_tasks(model, tag):
    """InfiniteBench by task in percent: seven tasks, 100 items each."""
    by = collections.defaultdict(list)
    for x in rows("ib", model, tag):
        by[x["task"]].append(x["correct"])
    if len(by) < 7 or min(len(v) for v in by.values()) < 100:
        full(min(699, sum(min(len(v), 100) for v in by.values())), 700, run_dir("ib", model, tag))
        return None
    return {k: 100 * float(np.mean(v)) for k, v in by.items()}


def ib(model, tag):
    t = ib_tasks(model, tag)
    return None if t is None else float(np.mean(list(t.values())))


def std_tasks(model, tag, say=True):
    """Accuracy in percent on the five short tasks, or None unless every task is complete."""
    out = []
    for t in STD:
        f = benchmarks.make(t, model=model).results_path(OUTPUTS, model, tag)
        rr = {}
        if os.path.exists(f):
            for l in open(f):
                x = json.loads(l); rr[x["id"]] = x
        if not full(len(rr), NSTD[t], f, say):
            return None
        out.append(100 * float(np.mean([x["correct"] for x in rr.values()])))
    return out


def std(model, tag, say=True):
    v = std_tasks(model, tag, say)
    return None if v is None else float(np.mean(v))


def short(cfg, key):
    """(mean of the five short tasks, measured?): the method's own run, or the unmodified model's for the methods in cfg['same']."""
    v = std(cfg["model"], cfg[key], key not in cfg["same"])
    if v is None and key in cfg["same"]:
        return std(cfg["model"], "plain"), False
    return v, True


def stream(model, tag, T=1048576):
    """The file of the per-token NLL of a method along the first PG-19 stream of T tokens."""
    return pp.result_path(pp.out_dir(model), model, T, tag, 0)


@functools.lru_cache(None)
def nll(path):
    return pp.read_nll(path) if full(int(os.path.exists(path)), 1, path) else None


def ppl(model, tag, a=524288, b=1048576, T=1048576):
    """Perplexity over the positions a..b of the stream of T tokens."""
    n = nll(stream(model, tag, T))
    return None if n is None else pp.perplexity(n, a, b)


def niah(model, tag, hint=False):
    """4 needles: {length: (pass rate in percent, items)} over the rows found."""
    by = collections.defaultdict(list)
    name = "niah4_hint" if hint else "niah4"
    for x in rows(name, model, tag):
        by[x["T"]].append(x["correct"])
    full(len(by), 1, run_dir(name, model, tag))
    return {k: (100 * float(np.mean(v)), len(v)) for k, v in by.items()}


def niah_need(T):
    """Items of a 4-needle cell that counts: 20, and 10 beyond 256k."""
    return 20 if T <= 262144 else 10


def passkey(model, tag):
    """{length: (right, samples)} over all depths found."""
    d = pk.summary(pk.out_dir(model), model, tag)
    full(len(d), 1, pk.result_path(pk.out_dir(model), model, tag, "*", "*"))
    return d


def long_row(model, tag):
    """LongMemEval, RULER, LongBench v1 / v2, InfiniteBench at 128k."""
    return [lme(model, tag), ruler(model, tag), lbv1(model, tag), lbv2(model, tag), ib(model, tag)]


def ranks(v, nd=1, low=False):
    """Ranks of a column, 1 = best; values equal at the displayed precision share the best of their places and the next value skips
    them (1, 1, 3); missing values are last."""
    a = np.round(np.asarray([np.nan if x is None else x for x in v], dtype=float), nd)
    return rankdata(np.nan_to_num(a if low else -a, nan=1e30), method="min")


def helmet_file(model):
    """The HELMET table of a model (tools/helmet_table.py --json): the full run, or the partial run of HELMET_SUBSET."""
    n = HELMET_SUBSET.get(model)
    return f"{OUTPUTS}/helmet/{model}_table.json" if n is None else f"{OUTPUTS}/helmet/{model}_first{n}_table.json"


@functools.lru_cache(None)
def helmet_table(model):
    f = helmet_file(model)
    return json.load(open(f)) if full(int(os.path.exists(f)), 1, f) else {}


def helmet(cfg, key):
    """HELMET at 128k: the mean of its seven category scores, or None until every category of the method is in.  The run must be
    the column's setting of the paper."""
    d = helmet_table(cfg["model"]).get(key)
    if not d or d.get("missing") or any(isinstance(v, float) and math.isnan(v) for v in d["categories"].values()):
        return None
    if d["tag"] != cfg[key]:
        raise ValueError(f"HELMET {cfg['model']} {key}: run {d['tag']} is not the paper setting {cfg[key]}")
    return d["categories"]["Avg"]


def helmet_done(cfg):
    """Whether every method of a model has its HELMET score."""
    return all(helmet(cfg, k) is not None for k, _ in ROWS)


def long_table(cfg, keys=None):
    """The long-context table of one model, methods in the order of `keys` (default: ROWS): the values [methods, 7] (LongMemEval,
    RULER, LongBench v1 / v2, InfiniteBench, HELMET, perplexity at 512k-1M; nan = missing), their ranks, and the average rank: the
    mean of the seven ranks.  A column that lacks a method is not ranked (nan) and stays out of the average."""
    keys = keys or [k for k, _ in ROWS]
    m = cfg["model"]
    V = np.array([long_row(m, cfg[k]) + [helmet(cfg, k), ppl(m, cfg[k])] for k in keys], dtype=float)
    Rk = np.stack([ranks(V[:, j], low=j == V.shape[1] - 1) for j in range(V.shape[1])], 1).astype(float)
    Rk[:, np.isnan(V).any(0)] = np.nan
    avg = np.full(len(keys), np.nan) if np.isnan(Rk).all() else np.nanmean(Rk, 1)
    return V, Rk, avg
