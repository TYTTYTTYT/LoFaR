"""Two tables of the analysis appendix, from stored results (CPU only).

  farnative.tex   far bands removed from Qwen3-4B-Instruct-2507 at 128k: LongMemEval, RULER, LongBench v1 / v2 and InfiniteBench of
                  the unmodified model, the far high-frequency bands removed and the far high- and mid-frequency bands removed.
                  Runs: python tools/band_drop.py --model qwen3-4b-instruct --lc 4096 --only lme,ruler,lbv1,lbv2,ib
                  then python tools/lme_rejudge.py <results root>/lme_qwen34binstruct/<tag> for the three tags of BAND_DROP.
  sinklevel.tex   the sink reference against the largest low-frequency score of a far key, per (layer, head), last row of a 128k prompt.
                  Runs: python tools/sink_ref_diag.py --model M --Lc L --cf CF --out <results root>/sinkdiag/M.pt for the rows of SINK.

    python analysis/analysis_tables_extra.py [--out DIR]        DIR: default $LOFAR_TABLES, else <results root>/tables

A result that is absent is reported as "not found: <path>" and its cells are "--"; a table without any result is not written."""
import argparse, collections, glob, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lofar.eval.benchmarks.common import model_suffix  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

BAND_DROP_MODEL = "qwen3-4b-instruct"
# row label, run tag: the tags of a recent field of 4,096 tokens with the first 16 / 32 planes removed from the far keys, low bands at the true distance
BAND_DROP = [("Unmodified", "plain"), ("Far high removed", "lc4096f16ftlognpx0"), ("Far high + mid removed", "lc4096f32ftlognpx0")]
# model, row label, recent field and first pinned plane of the run
SINK = [("llama3-8b-instruct", "Llama-3-8B", 1024, 32), ("qwen3-8b", "Qwen3-8B", 4096, 36), ("olmo2-7b-instruct", "OLMo-2", 768, 32)]


def full(got, want, path):
    """True when `path` holds its whole set; otherwise says that it is absent or how much of it is there."""
    if got < want:
        print(f"not found: {path}" if not got else f"incomplete: {path} ({got} of {want})")
    return got >= want


def rows(d):
    """The rows of a run folder by id (results_*.jsonl; a line cut off by a stopped run is skipped)."""
    r = {}
    for f in glob.glob(f"{d}/results_*.jsonl"):
        for l in open(f):
            try:
                x = json.loads(l); r[x["id"]] = x
            except (ValueError, KeyError):
                pass
    return r


def ruler_tasks(d):
    """RULER scores by task in percent, the first 50 items of each of the 13 tasks."""
    sc = {}
    for f in sorted(glob.glob(f"{d}/*.jsonl")):
        rr = {}
        for l in open(f):
            x = json.loads(l); rr[x["index"]] = x["score"]
        if not full(len(rr), 50, f):
            return None
        sc[os.path.basename(f)[:-6]] = 100 * float(np.mean([rr[i] for i in sorted(rr)[:50]]))
    return sc if full(len(sc), 13, d) else None


def ruler(d):
    t = ruler_tasks(d)
    return None if t is None else float(np.mean(list(t.values())))


def lme(d):
    """LongMemEval accuracy in percent under the official judge prompts, 500 questions."""
    f = f"{d}/metrics_official.json"
    m = json.load(open(f))["overall"] if os.path.exists(f) else {"n": 0}
    return 100 * m["mean"] if full(m["n"], 500, f) else None


def lbv1(d):
    """LongBench v1: the mean of the task means over its 3,750 items."""
    r = rows(d)
    if not full(len(r), 3750, d):
        return None
    by = collections.defaultdict(list)
    for x in r.values():
        by[x["id"].split("/")[0]].append(x.get("score", x["correct"]))
    return 100 * float(np.mean([np.mean(v) for v in by.values()]))


def lbv2(d):
    """LongBench v2: accuracy over its 503 items."""
    r = rows(d)
    return 100 * float(np.mean([x["correct"] for x in r.values()])) if full(len(r), 503, d) else None


def ib(d):
    """InfiniteBench: the mean of the 7 task means, 100 items per task."""
    by = collections.defaultdict(list)
    for x in rows(d).values():
        by[x["task"]].append(x["correct"])
    if not full(sum(min(len(v), 100) for v in by.values()), 700, d):
        return None
    return float(np.mean([100 * np.mean(v) for v in by.values()]))


def band_drop_dirs(tag, model=BAND_DROP_MODEL):
    """The run folders of one condition: LongMemEval, RULER at 128k, LongBench v1, LongBench v2 cut to 120k, InfiniteBench cut to 127k."""
    s = model_suffix(model)
    return dict(lme=f"{OUTPUTS}/lme{s}/{tag}", ruler=f"{OUTPUTS}/ruler/long{s}/131072/{tag}", lbv1=f"{OUTPUTS}/bench/lbv1{s}/{tag}",
                lbv2=f"{OUTPUTS}/bench/lbv2{s}/{tag}_tr120000", ib=f"{OUTPUTS}/bench/ib{s}/{tag}_tr127000")


def band_drop_scores(tag):
    """[LongMemEval, RULER, LongBench v1, LongBench v2, InfiniteBench] of one condition and its RULER task scores; None where absent."""
    d = band_drop_dirs(tag)
    t = ruler_tasks(d["ruler"])
    return [lme(d["lme"]), None if t is None else float(np.mean(list(t.values()))), lbv1(d["lbv1"]), lbv2(d["lbv2"]), ib(d["ib"])], t


def farnative():
    """LaTeX of the band-drop table: one row per condition of BAND_DROP; None when no score was found."""
    num = lambda v: "--" if v is None else f"{v:.1f}"
    lines, found = [r"\begin{tabular}{@{}l ccccc cc@{}}", r"\toprule", r" & LME & RULER & LB v1 & LB v2 & IB & VT & Multi-key 1/2/3 \\", r"\midrule"], False
    for label, tag in BAND_DROP:
        five, t = band_drop_scores(tag)
        found |= any(v is not None for v in five)
        task = ["--", "--"] if t is None else [num(t["vt"]), "/".join(f"{t[f'niah_multikey_{i}']:.0f}" for i in (1, 2, 3))]
        lines.append(f"{label} & " + " & ".join([num(v) for v in five] + task) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n" if found else None


def sinklevel():
    """LaTeX of the sink-level table: per model the median and the quartiles over (layer, head) of the sink reference minus the largest
    far score, and the share of heads whose sink reference is above every far key; None when no file was found."""
    def nats(v):                                             # one decimal with its sign; a value that rounds to zero has none
        s = f"{v:+.1f}"
        return "$0.0$" if s[1:] == "0.0" else f"${s}$"
    lines, found = [r"\begin{tabular}{@{}l rrr c@{}}", r"\toprule", r" & \multicolumn{3}{c}{Sink above the best far key (nats)} & \\ \cmidrule(lr){2-4}",
                    r"Model & Median & Lower quartile & Upper quartile & Sink above every far key \\", r"\midrule"], False
    for model, name, L, cf in SINK:
        f, cells = f"{OUTPUTS}/sinkdiag/{model}.pt", ["--"] * 4
        d = torch.load(f, map_location="cpu", weights_only=True) if full(os.path.exists(f), 1, f) else None
        if d is not None and d["tag"] != f"lc{L}f{cf}fs0lognpx0":      # a run at another geometry or with a calibration is not this table's
            print(f"other setting: {f} ({d['tag']})")
        elif d is not None:
            found, (lo, hi) = True, d["quartiles"]
            cells = [nats(d["median_sink_minus_far_max"]), nats(lo), nats(hi), rf"{100 * d['share_sink_above_all_far']:.0f}\% of heads"]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n" if found else None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.environ.get("LOFAR_TABLES", f"{OUTPUTS}/tables"), help="folder of the .tex files")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, table in (("farnative", farnative), ("sinklevel", sinklevel)):
        tex = table()
        if tex is None:
            print(f"no results: {name}.tex not written")
            continue
        with open(f"{a.out}/{name}.tex", "w") as f:
            f.write(tex)
        print(f"wrote {a.out}/{name}.tex")
