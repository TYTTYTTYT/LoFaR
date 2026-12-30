"""The three ablation tables, from stored results (CPU only).

  ablation.tex   one part of LoFaR changed at a time, Qwen3-8B and Llama-3-8B-Instruct, on the small validation set: the far field
                 keeping its high- and mid-frequency planes (at the true distance, or all planes at L_c as in ReRoPE), the calibration
                 replaced (far field or whole row scaled around zero, each at its best c of 1, 2, 3; none), ReRoPE and ReRoPE without
                 those far planes.
  calib.tex      the three calibrations at c = 1, 2, 3 with offset 0, and no calibration, same models and set.
  slowpos.tex    the far low-frequency planes at another distance: perplexity over 16 held-out PG-19 windows of 128k tokens and passkey
                 accuracy at 128k and 256k (9 prompts each).

The settings are the variants of configs/ablation/<model>.json: "validation" (run by tools/tune.py run on the small validation set, one
folder per tag) and "slowpos" (run by tools/band_pin.py); scripts/reproduce_ablations.sh runs both.  Score = (RULER + LME) / 2 with RULER
the mean of the 13 task means and LME the judged accuracy, as tools/tune.py report.

    python analysis/ablation_tables.py [--only ablation,calib,slowpos] [--out DIR] [--root NAME=DIR[,DIR...]] [--samples FILE]
    python analysis/ablation_tables.py --grid MODEL METHOD [--only ablation,calib]     the variants as a grid of tools/tune.py run
    python analysis/ablation_tables.py --check [MODEL ...]     every variant's options give back its tag (needs the models' config files)

DIR: default $LOFAR_TABLES, else <results root>/tables.  --root: where a model's validation runs are (NAME = the model; default
<results root>/tune/ablation/<model>; several folders: the first that holds every item of a setting is read) and where the runs of
tools/band_pin.py are (NAME = slowpos; default <results root>/tune/band_pin).  A cell without complete results is "--", and what is
missing is printed."""
import argparse, glob, json, math, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lofar.eval import benchmarks  # noqa: E402
from lofar.eval.benchmarks.common import rope_dir  # noqa: E402
from lofar.eval.benchmarks.lme import LME_SYN  # noqa: E402
from lofar.eval.benchmarks.ruler import Ruler  # noqa: E402
from lofar.paths import OUTPUTS, REPO  # noqa: E402

MODELS = [("qwen3-8b", "Qwen3-8B"), ("llama3-8b-instruct", "Llama-3-8B")]
LENGTH = 131072
CS = (1, 2, 3)
# rows of the ablation table: (label, variant); None: a rule; a string: a group title.  A variant without its own entry in the
# configuration stands for the best of <variant>_c1, _c2, _c3 by Score
ABLATION = [(r"\textbf{\ours{} (ours)}", "lofar"), None,
            "Far field keeps the high/mid bands", (r"\quad at their true distances", "far_full"),
            (r"\quad at distance $\Lr$, as in ReRoPE", "far_pin_all"), None,
            "Calibration replaced by", (r"\quad far field scaled around zero", "zero_far"), (r"\quad whole row scaled around zero", "zero_row"),
            (r"\quad no calibration", "none"), None,
            ("ReRoPE (tuned)", "rerope"), (r"\quad far high/mid bands dropped", "rerope_fdrop")]
# groups of the calibration table: (label, variant), one row per c
CALIB = [("Whole row, around zero", "zero_row"), ("Far field, around zero", "zero_far"), ("Far field, around the sink (ours)", "sink")]
BOLD = {"ablation": (0, 1, 2), "calib": (0, 2)}        # the columns (Score, RULER, LME) whose best cell of a model is bold
# rows of the slow-band-position table: (label, variant of "slowpos")
SLOWPOS = [(r"$\Lr$ (reference)", "reference"), (r"random per key, beyond $\Lr$", "random"), (r"$\Lr / 2$ (inside the recent field)", "half"),
           (r"$0$ (the position of the query)", "query"), (r"$-\Lr$ (ahead of the query)", "ahead")]
SLOWPOS_MODELS = [("llama3-8b-instruct", "Llama-3-8B"), ("qwen3-8b", "Qwen3-8B")]
STREAMS, PK_LENGTHS, PK_SAMPLES = 16, (131072, 262144), 9


def config(model):
    return json.load(open(f"{REPO}/configs/ablation/{model}.json"))


def names(variant, cfg):
    """The configuration entries behind a row's variant: itself, or its three strengths."""
    return [variant] if variant in cfg else [f"{variant}_c{c}" for c in CS]


def used(table):
    """The variants a table reads."""
    if table == "ablation":
        return [r[1] for r in ABLATION if isinstance(r, tuple)]
    return ["none"] + [v for _, v in CALIB]


def grid(model, method, tables):
    """The options of a model's validation variants of one method that the tables read, one entry per tag: a --grid of tools/tune.py run."""
    cfg, out = config(model)["validation"], {}
    for t in tables:
        for v in used(t):
            for n in names(v, cfg):
                if cfg[n]["method"] == method:
                    out.setdefault(cfg[n]["tag"], cfg[n]["options"])
    return list(out.values())


def check(models):
    """Every variant of the models: the options must give back the tag.  -> number of failures."""
    from lofar.eval.run import method_tag
    bad = 0
    for model in models:
        cfg = config(model)
        for sec in ("validation", "slowpos"):
            for name, v in cfg[sec].items():
                options = dict(recipe=v["options"]) if v["method"] == "lofar" else v["options"]
                got = method_tag(dict(model=model, method=v["method"], options=options))
                bad += got != v["tag"]
                print(f"{'ok ' if got == v['tag'] else 'BAD'} {model:20s} {sec:10s} {name:13s} {v['tag']:32s}" + ("" if got == v["tag"] else f" -> {got}"))
    return bad


def scores(model, tag, roots, want_r, want_l):
    """(Score, RULER, LME) in percent of one setting on the items of the small validation set, from the first root that holds them all;
    None when no root does."""
    seen = []
    for root in roots:
        cr = {f"{r['task']}/{r['index']}": r["score"] for r in Ruler(model=model, length=LENGTH).read_rows(root, model, tag)}
        judged = benchmarks.make("lme", model=model, data=LME_SYN).read_judged(root, model, tag)
        cl = {r["question_id"]: r["score"] for r in judged if r.get("score") is not None}
        nr, nl = sum(i in cr for i in want_r), sum(i in cl for i in want_l)
        if nr == len(want_r) and nl == len(want_l):
            tasks = sorted({i.split("/")[0] for i in want_r})
            per = [100 * sum(cr[i] for i in want_r if i.startswith(k + "/")) / sum(1 for i in want_r if i.startswith(k + "/")) for k in tasks]
            r, l = sum(per) / len(per), 100 * sum(cl[i] for i in want_l) / len(want_l)   # noqa: E741
            return (r + l) / 2, r, l
        if nr or nl:
            seen.append(f"{root} ({nr} of {len(want_r)} RULER items, {nl} of {len(want_l)} judged LME items)")
    print(f"{'incomplete' if seen else 'not found'}: {model} {tag}" + (": " + "; ".join(seen) if seen else f" under {', '.join(roots)}"))
    return None


class Validation:
    """The scores of the validation variants, read once per (model, variant)."""

    def __init__(self, roots, samples):
        s = json.load(open(samples))
        self.want_r, self.want_l = [f"{x['group']}/{x['id']}" for x in s["ruler"]], [x["id"] for x in s["lme"]]
        self.roots, self.cfg, self.got = roots, {m: config(m)["validation"] for m, _ in MODELS}, {}

    def one(self, model, name):
        if (model, name) not in self.got:
            self.got[model, name] = scores(model, self.cfg[model][name]["tag"], self.roots[model], self.want_r, self.want_l)
        return self.got[model, name]

    def best(self, model, variant):
        """The variant's scores; of a variant with three strengths, those of the strength with the highest Score."""
        got = [s for s in (self.one(model, n) for n in names(variant, self.cfg[model])) if s is not None]
        return max(got) if got else None


def cells(rows, bold):
    """LaTeX cells of the rows of one model ([(Score, RULER, LME) or None, ...]): one decimal, the best of a column of `bold` in bold."""
    txt = [["--"] * 3 if r is None else [f"{v:.1f}" for v in r] for r in rows]
    for k in bold:
        have = [r[k] for r in rows if r is not None]
        top = f"{max(have):.1f}" if have else None
        for t in txt:
            if t[k] == top:
                t[k] = rf"\textbf{{{t[k]}}}"
    return txt


def ablation(V):
    got = [[V.best(m, r[1]) for r in ABLATION if isinstance(r, tuple)] for m, _ in MODELS]
    txt = [cells(g, BOLD["ablation"]) for g in got]
    lines = [r"\begin{tabular}{@{}l ccc ccc@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}}}" for _, n in MODELS) + r" \\ \cmidrule(lr){2-4} \cmidrule(l){5-7}",
             r" & Score & RULER & LME & Score & RULER & LME \\", r"\midrule"]
    i = 0
    for r in ABLATION:
        if r is None:
            lines.append(r"\midrule")
        elif isinstance(r, str):
            lines.append(r"\multicolumn{7}{@{}l}{\emph{" + r + r"}} \\")
        else:
            lines.append(f"{r[0]} & " + " & ".join(c for t in txt for c in t[i]) + r" \\")
            i += 1
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", any(x is not None for g in got for x in g)


def calib(V):
    got = [[V.one(m, k) for k in ["none"] + [f"{v}_c{c}" for _, v in CALIB for c in CS]] for m, _ in MODELS]
    txt = [cells(g, BOLD["calib"]) for g in got]
    row = lambda i: " & ".join(c for t in txt for c in t[i])   # noqa: E731
    lines = [r"\begin{tabular}{@{}l c ccc ccc@{}}", r"\toprule",
             " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}}}" for _, n in MODELS) + r" \\ \cmidrule(lr){3-5} \cmidrule(l){6-8}",
             r"Calibration & $c$ & Score & RULER & LME & Score & RULER & LME \\", r"\midrule", f"None & -- & {row(0)} " + r"\\"]
    for g, (label, _) in enumerate(CALIB):
        lines.append(r"\midrule")
        for j, c in enumerate(CS):
            lines.append(f"{label if j == 0 else ''} & {c} & {row(1 + g * len(CS) + j)} " + r"\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", any(x is not None for g in got for x in g)


def big(x, nd=1):
    """A perplexity: nd decimals below 100, a whole number with a thousands comma above."""
    return f"{x:.{nd}f}" if x < 100 else f"{x:,.0f}".replace(",", "{,}")


def slowpos_cell(root, model, tag):
    """[perplexity over the whole windows, passkey accuracy at each length] of one condition as LaTeX cells."""
    d = rope_dir(root, model)
    files = [f"{d}/{model}_stream_T{LENGTH}_{tag}_s{i}_nll.pt" for i in range(STREAMS)]
    have = [f for f in files if os.path.exists(f)]
    out = ["--"]
    if len(have) == STREAMS:
        v = np.stack([np.asarray(torch.load(f, weights_only=True, map_location="cpu")["nll"], float) for f in files])
        out = [big(math.exp(v.mean()), 2)]
    else:
        print(f"{'incomplete' if have else 'not found'}: {d}/{model}_stream_T{LENGTH}_{tag}_s*_nll.pt ({len(have)} of {STREAMS})")
    pk = {}
    for g in glob.glob(f"{d}/{model}_{tag}_L*_D*.json"):
        j = json.load(open(g))
        pk.setdefault(j["L"], []).extend(x["ok"] for x in j["samples"])
    for L in PK_LENGTHS:
        n = len(pk.get(L, []))
        if n < PK_SAMPLES:
            print(f"{'incomplete' if n else 'not found'}: {d}/{model}_{tag}_L{L}_D*.json ({n} of {PK_SAMPLES} samples)")
        out.append(f"{100 * np.mean(pk[L]):.0f}" if n >= PK_SAMPLES else "--")
    return out


def slowpos(root):
    cfg = {m: config(m)["slowpos"] for m, _ in SLOWPOS_MODELS}
    lines = [r"\begin{tabular}{@{}l rcc rcc@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}}}" for _, n in SLOWPOS_MODELS) + r" \\ \cmidrule(lr){2-4} \cmidrule(l){5-7}",
             r"Distance of far low-frequency bands & PPL & 128k & 256k & PPL & 128k & 256k \\", r"\midrule"]
    found = False
    for label, name in SLOWPOS:
        c = [x for m, _ in SLOWPOS_MODELS for x in slowpos_cell(root, m, cfg[m][name]["tag"])]
        found |= any(x != "--" for x in c)
        lines.append(f"{label} & " + " & ".join(c) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", found


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="ablation,calib,slowpos", help="comma list of the tables")
    p.add_argument("--out", default=os.environ.get("LOFAR_TABLES", f"{OUTPUTS}/tables"), help="folder of the .tex files")
    p.add_argument("--root", action="append", default=[], metavar="NAME=DIR[,DIR...]",
                   help="result folders of a model's validation runs, or of slowpos")
    p.add_argument("--samples", default=f"{REPO}/data/tuning/val_mini.json", help="the small validation set")
    p.add_argument("--grid", nargs=2, metavar=("MODEL", "METHOD"), help="print the variants of --only as a grid of tools/tune.py run")
    p.add_argument("--check", nargs="*", metavar="MODEL", help="check every variant's tag against its options (default: both models)")
    a = p.parse_args()
    only = a.only.split(",")
    if a.check is not None:
        sys.exit(1 if check(a.check or [m for m, _ in MODELS]) else 0)
    if a.grid:
        print(json.dumps(grid(a.grid[0], a.grid[1], [t for t in only if t != "slowpos"])))
        sys.exit(0)
    roots = {m: [f"{OUTPUTS}/tune/ablation/{m}"] for m, _ in MODELS}
    roots["slowpos"] = [f"{OUTPUTS}/tune/band_pin"]
    for r in a.root:
        name, dirs = r.split("=", 1)
        if name not in roots:
            p.error(f"--root {name}: not one of {', '.join(roots)}")
        roots[name] = dirs.split(",")
    V = Validation(roots, a.samples) if "ablation" in only or "calib" in only else None
    os.makedirs(a.out, exist_ok=True)
    for name in only:
        tex, found = {"ablation": lambda: ablation(V), "calib": lambda: calib(V), "slowpos": lambda: slowpos(roots["slowpos"][0])}[name]()
        if not found:
            print(f"no results: {name}.tex not written")
            continue
        with open(f"{a.out}/{name}.tex", "w") as f:
            f.write(tex)
        print(f"wrote {a.out}/{name}.tex")
