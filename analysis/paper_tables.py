"""LaTeX table bodies of the main results and of three head-analysis tables, from the result files (CPU only).

    python analysis/paper_tables.py [--out DIR] [--only NAME[,NAME...]]        DIR: default $LOFAR_TABLES, else <results root>/tables

  long_main        benchmarks at 128k and perplexity at 512k-1M, every score with its rank, and the average rank; two models side by side
  short            mean of the five short tasks: the unmodified model, and each method's difference from it
  short_detail     the five short tasks per model and method
  niah4            4-needle pass rate per length, without / with the hint
  passkey          passkey samples right per length
  ruler, lme, ib   RULER by task group, LongMemEval by question type, InfiniteBench by task
  helmet           HELMET by category
  headbands_full   one band group scrambled in sets of heads          (tools/stream_static.py scramble)
  lagprofile       how much of the nearest keys' scores the distance alone explains, by gate     (tools/stream_static.py stats)
  sinkshift        where the attention on a passkey needle goes when the needle is removed      (tools/needle_fine.py)

Settings and result folders: analysis/paper_data.py.  A result that is absent is reported ("not found: <path>") and its cells are
"--"; a column of long_main that lacks a method is not ranked; a table without any result is not written."""
import argparse, json, math, os, sys
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import paper_data as P  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

T = os.environ.get("LOFAR_TABLES", f"{OUTPUTS}/tables")
ROWS = [r for r in P.ROWS if r[0] != "lofar"] + [r for r in P.ROWS if r[0] == "lofar"]      # LoFaR last in every block
REF_BLOCK = "llama3-8b-instruct"                        # the reference row (P.REFERENCE) stands in the block of this model
REF_NAME = r"\emph{Llama-3.1 native}"


def write(name, lines, found=True):
    if not found:
        print(f"{name}: no results, not written")
        return
    os.makedirs(T, exist_ok=True)
    open(f"{T}/{name}.tex", "w").write("\n".join(lines) + "\n")
    print(name)


def fmt(x, nd=1):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def bold_best(vals, nd=1, low=False):
    v = [x if x is not None and not (isinstance(x, float) and math.isnan(x)) else None for x in vals]
    ok = [x for x in v if x is not None]
    if not ok:
        return ["--"] * len(v)
    best = round(min(ok) if low else max(ok), nd)
    return ["--" if x is None else (rf"\textbf{{{x:.{nd}f}}}" if round(x, nd) == best else f"{x:.{nd}f}") for x in v]


def plain_name(k, lab):
    return {"yarn": "YaRN", "ntk": "NTK-Dynamic", "lofar": r"\textbf{\ours{} (ours)}"}.get(k, lab)


def name_of(cfg, k, lab):
    """Row name with the factor of YaRN and NTK."""
    return {"yarn": rf"YaRN $\times{cfg['yf']}$", "ntk": rf"NTK-Dynamic $\times{cfg['nf']}$"}.get(k, plain_name(k, lab))


def rk(x):
    """A rank in parentheses beside a score (\rk of the paper's preamble)."""
    return r"\rk{" + f"{int(round(x))}" + "}"


def medals(avg, nd=2):
    """The rank cells of the average rank, with a gold, silver or bronze crown for the first three places.  Places as in sport:
    methods equal at the displayed precision share a place and its medal, and the next method takes the place after all of them
    (two first places: no silver, the next one is bronze)."""
    place = rankdata(np.round(np.asarray(avg, dtype=float), nd), method="min")
    m = {1: r"\rkg{", 2: r"\rks{", 3: r"\rkb{"}
    return [m.get(int(p), r"\rk{") + f"{int(p)}" + "}" for p in place]


def short_table():
    """Inside the training window: mean of the five short tasks for the unmodified model, and each method's difference from it
    ("=": the method has no run of its own and leaves such inputs unchanged)."""
    nat = [P.std(c["model"], "plain") for c in P.MODELS_SHORT]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(P.MODELS_SHORT) + r"@{}}", r"\toprule", "Method & " + " & ".join(c["disp"] for c in P.MODELS_SHORT) + r" \\", r"\midrule",
             "Unmodified model & " + " & ".join(fmt(x) for x in nat) + r" \\", r"\midrule"]
    for k, lab in ROWS:
        cells = []
        for c, n in zip(P.MODELS_SHORT, nat):
            v, measured = P.short(c, k)
            if v is None or n is None:
                cells.append("--"); continue
            d = v - n
            cells.append("=" if not measured else "0.0" if abs(d) < 0.05 else (f"+{d:.1f}" if d > 0 else f"$-${-d:.1f}"))
        lines.append(plain_name(k, lab) + " & " + " & ".join(cells) + r" \\")
    write("short", lines + [r"\bottomrule", r"\end{tabular}"], any(x is not None for x in nat))


def short_detail():
    """The five short tasks for every model and method, accuracy in percent (the means are the numbers behind short.tex)."""
    head = {"mmlu": "MMLU", "mmlu_pro": "MMLU-Pro", "gsm8k": "GSM8K", "math500": "MATH-500", "humaneval": "HumanEval"}

    def row(name, v, mark="--"):
        if v is None:
            return name + " & " + " & ".join([mark] * (len(P.STD) + 1)) + r" \\"
        return name + " & " + " & ".join(fmt(x) for x in v) + f" & {fmt(float(np.mean(v)))} " + r"\\"
    lines = [r"\begin{tabular}{@{}l" + "r" * (len(P.STD) + 1) + r"@{}}", r"\toprule",
             "Method & " + " & ".join(head.get(t, t) for t in P.STD) + r" & Mean \\"]
    found = False
    for c in P.MODELS_SHORT:
        lines += [r"\midrule", rf"\multicolumn{{{len(P.STD) + 2}}}{{@{{}}l}}{{\emph{{{c['disp']}}}}} \\"]
        nat = P.std_tasks(c["model"], "plain")
        found = found or nat is not None
        lines.append(row("Unmodified model", nat))
        for k, lab in ROWS:
            v = P.std_tasks(c["model"], c[k], k not in c["same"])
            found = found or v is not None
            lines.append(row(plain_name(k, lab), v, "=" if k in c["same"] and nat is not None else "--"))
    write("short_detail", lines + [r"\bottomrule", r"\end{tabular}"], found)


def long_compact():
    """The main table: two models side by side, every score with its rank beside it, perplexity (from 1,000 on as 1.1k), a vertical
    line, the average rank with its place and crown.  The reference model is one row under the whole table, its scores under the
    right-hand block."""
    nat31 = P.long_row(*P.REFERENCE)
    TS, BS = r"\rule{0pt}{2.4ex}", r"\rule[-0.9ex]{0pt}{0pt}"         # struts: the rules get no space of their own, so that the vertical line is unbroken
    nb = 6                                                              # ranked benchmark columns before PG-19
    cols_name = ("LME", "RULER", "LB v1", "LB v2", "IB", "HELMET", "PG-19")
    found = any(x is not None for x in nat31)

    def ppl_cell(v, best):
        t = f"{v / 1000:.1f}k" if round(v) >= 1000 else (f"{v:.0f}" if v >= 100 else f"{v:.1f}")
        return rf"\textbf{{{t}}}" if round(v, 1) == best else t

    def block(cfg):
        nonlocal found
        V, Rk, avg = P.long_table(cfg, [k for k, _ in ROWS])
        ok = ~np.isnan(V).any(0)
        found = found or not np.isnan(V).all()
        if not ok.all() and not np.isnan(V).all():
            print(f"long_main: {cfg['disp']}: not ranked (a method is missing): " + ", ".join(n for n, o in zip(cols_name, ok) if not o))
        cols = [bold_best(list(V[:, j])) if ok[j] else [fmt(x) for x in V[:, j]] for j in range(nb)]
        pp = V[:, nb]
        best = round(min(pp), 1) if ok[nb] else None
        ppc = ["--" if np.isnan(v) else ppl_cell(v, best) for v in pp]
        av, ra = (bold_best(list(avg), 2, low=True), medals(avg)) if ok.any() else (["--"] * len(avg), [""] * len(avg))
        rc = [["" if np.isnan(x) else rk(x) for x in Rk[:, j]] for j in range(nb + 1)]
        return [" & ".join(f"{cols[j][i]} & {rc[j][i]}" for j in range(nb)) + f" & {ppc[i]} & {rc[nb][i]} & {av[i]} & {ra[i]}" for i in range(len(ROWS))]
    pair = rf"*{{{nb + 1}}}{{r@{{\,}}l}} | r@{{\,}}l"                    # a vertical line sets the average rank apart from the ranked columns
    w = 2 * (nb + 2)                                                    # columns of one model's block
    lines = [r"\setlength{\tabcolsep}{2pt}\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}",   # all local to the box that holds the table
             r"\renewcommand{\rk}[1]{{\textcolor{rankink}{(#1)}}}", r"\renewcommand{\rkc}[2]{{\textcolor{rankink}{(#2)}\hspace{1.2pt}\textcolor{#1}{\faCrown}}}",
             rf"\begin{{tabular}}{{@{{}}l {pair} @{{\quad}} {pair}@{{}}}}", r"\toprule"]

    def head(cfg):                                                      # a model whose HELMET is a partial run gets HELMET$^*$
        names = ("LME", "RULER", "LB v1", "LB v2", "IB") + (("HELMET$^*$" if cfg["model"] in P.HELMET_SUBSET else "HELMET"),)
        return " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{x}}}" for x in names) + r" & \multicolumn{2}{c|}{PG-19} & \multicolumn{2}{c}{Avg.\ rank}"
    for pr in [tuple(P.MODELS[i:i + 2]) for i in range(0, len(P.MODELS), 2)]:
        lines.append(TS + BS + " & " + " & ".join(rf"\multicolumn{{{w}}}{{c}}{{\emph{{{c['disp']}}}, native {c['L0'] // 1024}k context}}" for c in pr) + r" \\")
        lines.append(rf"\cmidrule(lr){{2-{w + 1}}} \cmidrule(l){{{w + 2}-{2 * w + 1}}}")
        lines.append(TS + BS + "Method" + head(pr[0]) + head(pr[1]) + r" \\")
        lines.append(r"\midrule")
        ba, bb = block(pr[0]), block(pr[1])
        for i, (k, lab) in enumerate(ROWS):
            strut = TS if i == 0 else (BS if i == len(ROWS) - 1 else "")
            lines.append(f"{strut}{plain_name(k, lab)} & {ba[i]} & {bb[i]} " + r"\\")
        lines.append(r"\midrule")
    ref = " & ".join(fmt(x) + " &" for x in nat31 + [None]) + r" & -- & \multicolumn{1}{l}{} & -- &"   # no vertical line in the row of the reference model
    lines.append(rf"\multicolumn{{{w + 1}}}{{@{{}}l}}{{" + TS + BS + r"\emph{Llama-3.1-8B, native 128k context} (for reference, not ranked)} & " + ref + r" \\")
    write("long_main", lines + [r"\bottomrule", r"\end{tabular}"], found)


def niah():
    """4-needle pass rate in percent per length, without / with the hint; a cell needs P.niah_need items."""
    QL = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    lines = [r"\begin{tabular}{@{}l cccc cccc@{}}", r"\toprule", r"Method & 8k & 16k & 32k & 64k & 128k & 256k & 512k & 1M \\", r"\midrule"]
    found = False
    for cfg in P.MODELS:
        lines.append(r"\multicolumn{9}{@{}l}{\emph{" + cfg["disp"] + r"}} \\")
        for k, lab in ROWS:
            s, h = P.niah(cfg["model"], cfg[k]), P.niah(cfg["model"], cfg[k], hint=True)
            found = found or bool(s) or bool(h)
            cells = []
            for L in QL:
                need = P.niah_need(L)
                a = f"{s[L][0]:.0f}" if L in s and s[L][1] >= need else "--"
                b = f"{h[L][0]:.0f}" if L in h and h[L][1] >= need else None
                cells.append(a if b is None else f"{a}/{b}")
            lines.append(f"{name_of(cfg, k, lab)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if cfg is not P.MODELS[-1] else r"\bottomrule")
    write("niah4", lines + [r"\end{tabular}"], found)


def passkey():
    """Passkey samples right / run per length.  The sweep's own rule decides the cells: after the first length with fewer than
    half of the samples right, the longer lengths count as not evaluated (--)."""
    Ls = [16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    hdr = ["16k", "32k", "64k", "128k", "256k", "512k", "1M", "2M", "4M"]
    lines = [r"\begin{tabular}{@{}l ccccccccc@{}}", r"\toprule", "Method & " + " & ".join(hdr) + r" \\", r"\midrule"]
    found = False
    for cfg in P.MODELS:
        lines.append(r"\multicolumn{10}{@{}l}{\emph{" + cfg["disp"] + r"}} \\")
        for k, lab in ROWS:
            d = P.passkey(cfg["model"], cfg[k])
            found = found or bool(d)
            cells, stopped = [], False
            for L in Ls:
                if L in d and not stopped:
                    cells.append(f"{d[L][0]}/{d[L][1]}")
                    stopped = 2 * d[L][0] < d[L][1]
                else:
                    cells.append("--")
            lines.append(f"{name_of(cfg, k, lab)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if cfg is not P.MODELS[-1] else r"\bottomrule")
    write("passkey", lines + [r"\end{tabular}"], found)


def big(x, nd=1):
    """Perplexities of the analysis tables: one decimal below 100, whole numbers with a thousands comma above."""
    return "--" if x is None else (f"{x:.{nd}f}" if x < 100 else f"{x:,.0f}".replace(",", "{,}"))


SS = f"{OUTPUTS}/stream_static"
HEAD_MODELS = [("llama3-8b-instruct", "Llama-3-8B"), ("qwen3-8b", "Qwen3-8B"), ("qwen3-4b", "Qwen3-4B")]


def headbands_full():
    """One band group scrambled in a set of heads, every set of tools/stream_static.py scramble, on the three models: perplexity
    on held-out PG-19 windows."""
    arms = [("All heads", "all"), ("Streaming half", "streaming half"), ("Retrieval half", "retrieval half"),
            ("Same number per layer: streaming", "layer-balanced streaming"), ("Same number per layer: retrieval", "layer-balanced retrieval")]
    lines = [r"\begin{tabular}{@{}l r rrr@{}}", r"\toprule", r"Scrambled in & Heads & High & Mid & Low \\"]
    found = False
    for m, lab in HEAD_MODELS:
        f = f"{SS}/scramble_{m}.json"
        if not P.full(int(os.path.exists(f)), 1, f):
            continue
        d = json.load(open(f)); found = True
        lines += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{lab}}}, unmodified: {d['fast | none']['ppl']:.1f}}} \\"]
        for name, key in arms:
            lines.append(f"{name} & {d[f'fast | {key}']['heads']} & " + " & ".join(big(d[f"{b} | {key}"]["ppl"]) for b in ("fast", "mid", "slow")) + r" \\")
    write("headbands_full", lines + [r"\bottomrule", r"\end{tabular}"], found)


def lagprofile():
    """How much of the scores of the 256 nearest keys the distance alone explains, and which bands make that profile, by
    DuoAttention gate (tools/stream_static.py stats, analysis/stream_static.py)."""
    import stream_static as S
    lines = [r"\begin{tabular}{@{}l r rr rrr r@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Explained by distance} & \multicolumn{3}{c}{Share of the profile} & \\ \cmidrule(lr){3-4} \cmidrule(lr){5-7}",
             r"Gate & Heads & Median & Above 50\% & High & Mid & Low & Closed form \\"]
    found = False
    for m, lab in HEAD_MODELS:
        try:
            z, g = S.load(m)
        except FileNotFoundError as e:
            P.full(0, 1, e.filename)
            continue
        s = S.per_head(z); found = True
        med = np.median(g)
        sets = [("0 (streaming)", g <= 1e-6), ("below the median", (g > 1e-6) & (g < med)), ("above the median", (g >= med) & (g < 0.9999)), ("1 (retrieval)", g >= 0.9999)]
        lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{lab}}}}} \\"]
        for name, sel in sets:
            md = lambda x: float(np.median(x[sel]))
            lines.append(f"{name} & {int(sel.sum())} & {100 * md(s['r2']):.0f}\\% & {100 * (s['r2'][sel] > .5).mean():.0f}\\% & {md(s['share'][..., 0]):.2f} & {md(s['share'][..., 1]):.2f} & "
                         f"{md(s['share'][..., 2]):.2f} & {md(s['corr']):.2f} " + r"\\")
    write("lagprofile", lines + [r"\bottomrule", r"\end{tabular}"], found)


def sinkshift():
    """Passkey at 32k on the unmodified Qwen3-8B and Qwen3-4B, with the needle and with the needle's tokens replaced by filler: for
    the retrieval heads of each block of six layers and for all streaming heads, where the attention that was on the needle goes,
    in percent: the first token, the other keys among the first 128, the question, the filler.  Retrieval heads: the half of the
    heads with the larger DuoAttention gates (per query head).  tools/needle_fine.py."""
    from lofar.heads import duo

    def rows(model):
        f, gates = f"{SS}/needle_fine_{model}.npz", f"{OUTPUTS}/heads/{model}/duoq/full_attention_heads.tsv"
        if not (P.full(int(os.path.exists(f)), 1, f) and P.full(int(os.path.exists(gates)), 1, gates)):
            return None
        z = np.load(f)
        reg = [str(x) for x in z["regions"]]
        far = [i for i, d in enumerate(z["depths"]) if d > 4096]
        m = z["mass"][:, far].mean((1, 2))                                     # (needle / none, region, layer, head)
        ix = {r: i for i, r in enumerate(reg)}
        ret = duo.sparsify(duo.load(gates), 0.5).astype(bool)
        gain = lambda names, sel: sum(float((m[1, ix[n]] - m[0, ix[n]])[sel].sum()) for n in names)

        def shares(sel):
            lost = float((m[0, ix["needle"]] - m[1, ix["needle"]])[sel].sum())
            return (int(sel.sum()), *(100 * gain(n, sel) / lost for n in (["first"], ["instruction", "sink_rest"], ["question"], ["recent", "rest"])))
        out = []
        for lo in range(0, m.shape[2], 6):
            sel = np.zeros_like(ret); sel[lo:lo + 6] = ret[lo:lo + 6]
            out.append(shares(sel))
        return out + [shares(ret), shares(~ret)]
    a8, a4 = rows("qwen3-8b"), rows("qwen3-4b")
    lines = [r"\begin{tabular}{@{}l rrrrr rrrrr@{}}", r"\toprule", r" & \multicolumn{5}{c}{Qwen3-8B} & \multicolumn{5}{c}{Qwen3-4B} \\ \cmidrule(lr){2-6} \cmidrule(l){7-11}",
             r"Layers & Heads & First & Sinks & Quest. & Filler & Heads & First & Sinks & Quest. & Filler \\", r"\midrule"]
    f = lambda x: f"{x:.0f}".replace("-", "$-$")
    half = lambda x: " & ".join(["--"] * 5) if x is None else f"{x[0]} & " + " & ".join(f(v) for v in x[1:])
    n = len(a8 or a4 or [])
    for i in range(n):
        if i == n - 2:
            lines.append(r"\midrule")
        lab = "All retrieval" if i == n - 2 else "All streaming" if i == n - 1 else f"{6 * i + 1}--{6 * i + 6}"
        lines.append(f"{lab} & {half(a8 and a8[i])} & {half(a4 and a4[i])}" + r" \\")
    write("sinkshift", lines + [r"\bottomrule", r"\end{tabular}"], n > 0)


def refs_first(lines, start):
    """The reference row of a block (italic) goes right under the model name, so that the block ends with LoFaR."""
    ref = [l for l in lines[start:] if l.startswith(r"\emph{")]
    lines[start:] = ref + [l for l in lines[start:] if not l.startswith(r"\emph{")]


def ruler_detail():
    """RULER at 128k: average, the task groups, and the three multi-key needle tasks."""
    groups = [("NIAH", [f"niah_{x}" for x in ("single_1", "single_2", "single_3", "multikey_1", "multikey_2", "multikey_3", "multivalue", "multiquery")]), ("VT", ["vt"]), ("Agg.", ["cwe", "fwe"]), ("QA", ["qa_1", "qa_2"])]
    lines = [r"\begin{tabular}{@{}l c cccc c@{}}", r"\toprule", r"Method & Avg. & NIAH & VT & Agg. & QA & Multi-key 1/2/3 \\", r"\midrule"]
    found = False

    def row(name, s):
        nonlocal found
        if s is None:
            return f"{name} & " + " & ".join(["--"] * 6) + r" \\"
        found = True
        g = [float(np.mean([s[x] for x in tasks])) for _, tasks in groups]
        return f"{name} & {np.mean(list(s.values())):.1f} & " + " & ".join(f"{x:.1f}" for x in g) + f" & {s['niah_multikey_1']:.0f}/{s['niah_multikey_2']:.0f}/{s['niah_multikey_3']:.0f} " + r"\\"
    for cfg in P.MODELS:
        lines.append(r"\multicolumn{7}{@{}l}{\emph{" + cfg["disp"] + r"}} \\"); blk = len(lines)
        for k, lab in ROWS:
            lines.append(row(name_of(cfg, k, lab), P.ruler_tasks(cfg["model"], cfg[k])))
        if cfg["model"] == REF_BLOCK:
            lines.append(row(REF_NAME, P.ruler_tasks(*P.REFERENCE)))
        refs_first(lines, blk)
        lines.append(r"\midrule" if cfg is not P.MODELS[-1] else r"\bottomrule")
    write("ruler", lines + [r"\end{tabular}"], found)


def lme_detail():
    """LongMemEval under the official judge: all questions and by question type."""
    TY = [("SS-user", "single-session-user"), ("SS-assist.", "single-session-assistant"), ("SS-pref.", "single-session-preference"), ("Multi", "multi-session"), ("Update", "knowledge-update"), ("Temporal", "temporal-reasoning"), ("Abst.", "abstention")]
    lines = [r"\begin{tabular}{@{}l c ccccccc@{}}", r"\toprule", "Method & All & " + " & ".join(t for t, _ in TY) + r" \\", r"\midrule"]
    found = False

    def row(name, model, tag):
        nonlocal found
        found = found or P.lme(model, tag) is not None
        return f"{name} & {fmt(P.lme(model, tag))} & " + " & ".join(fmt(P.lme(model, tag, ty), 0) for _, ty in TY) + r" \\"
    for cfg in P.MODELS:
        lines.append(r"\multicolumn{9}{@{}l}{\emph{" + cfg["disp"] + r"}} \\"); blk = len(lines)
        for k, lab in ROWS:
            lines.append(row(name_of(cfg, k, lab), cfg["model"], cfg[k]))
        if cfg["model"] == REF_BLOCK:
            lines.append(row(REF_NAME, *P.REFERENCE))
        refs_first(lines, blk)
        lines.append(r"\midrule" if cfg is not P.MODELS[-1] else r"\bottomrule")
    write("lme", lines + [r"\end{tabular}"], found)


def helmet_detail():
    """HELMET at 128k per category (the official code, data and metrics, GPT-4o judge for LongQA and Summ), every model whose
    eight methods are all in; Avg = mean of the seven categories (the HELMET column of long_main)."""
    cats = ("Recall", "RAG", "ICL", "Cite", "Re-rank", "LongQA", "Summ", "Avg")
    lines = [r"\begin{tabular}{@{}l ccccccc c@{}}", r"\toprule", "Method & " + " & ".join(c if c != "Avg" else "Avg." for c in cats) + r" \\"]
    done = [c for c in P.MODELS if P.helmet_done(c)]
    for cfg in done:
        d = P.helmet_table(cfg["model"])
        n = P.HELMET_SUBSET.get(cfg["model"])                         # a partial run: asterisk and the number of items
        lines += [r"\midrule", r"\multicolumn{9}{@{}l}{\emph{" + cfg["disp"] + r"}" + (rf"$^*$ (first {n} test items of every dataset)" if n else "") + r"} \\"]
        cols = [bold_best([d[k]["categories"][c] for k, _ in ROWS]) for c in cats]
        for i, (k, lab) in enumerate(ROWS):
            lines.append(name_of(cfg, k, lab) + " & " + " & ".join(cols[j][i] for j in range(len(cats))) + r" \\")
    for cfg in P.MODELS:
        if cfg not in done and P.helmet_table(cfg["model"]):
            print(f"helmet: {cfg['disp']} left out, not every method is in: " + ", ".join(k for k, _ in ROWS if P.helmet(cfg, k) is None))
    write("helmet", lines + [r"\bottomrule", r"\end{tabular}"], bool(done))


def ib_detail():
    """InfiniteBench at 128k by task."""
    IBT = [("En.MC", "longbook_choice_eng"), ("En.QA", "longbook_qa_eng"), ("En.Sum", "longbook_sum_eng"), ("En.Dia", "longdialogue_qa_eng"), ("Debug", "code_debug"), ("Math", "math_find"), ("KV", "kv_retrieval")]
    lines = [r"\begin{tabular}{@{}l ccccccc c@{}}", r"\toprule", "Method & " + " & ".join(t for t, _ in IBT) + r" & Avg. \\", r"\midrule"]
    found = False

    def row(name, v):
        nonlocal found
        found = found or v is not None
        return f"{name} & " + (" & ".join(f"{v[t]:.1f}" for _, t in IBT) + f" & {np.mean(list(v.values())):.1f}" if v else " & ".join(["--"] * 8)) + r" \\"
    for cfg in P.MODELS:
        lines.append(r"\multicolumn{9}{@{}l}{\emph{" + cfg["disp"] + r"}} \\"); blk = len(lines)
        for k, lab in ROWS:
            lines.append(row(name_of(cfg, k, lab), P.ib_tasks(cfg["model"], cfg[k])))
        if cfg["model"] == REF_BLOCK:
            lines.append(row(REF_NAME, P.ib_tasks(*P.REFERENCE)))
        refs_first(lines, blk)
        lines.append(r"\midrule" if cfg is not P.MODELS[-1] else r"\bottomrule")
    write("ib", lines + [r"\end{tabular}"], found)


TABLES = {"short": short_table, "short_detail": short_detail, "long_main": long_compact, "niah4": niah, "passkey": passkey, "ruler": ruler_detail,
          "lme": lme_detail, "ib": ib_detail, "helmet": helmet_detail, "headbands_full": headbands_full, "lagprofile": lagprofile, "sinkshift": sinkshift}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=T, help="folder of the .tex files")
    ap.add_argument("--only", default=",".join(TABLES), help="comma list of table names")
    a = ap.parse_args()
    T = a.out
    failed = []
    for name in a.only.split(","):
        try:
            TABLES[name]()
        except Exception as e:                          # noqa: BLE001  one table that cannot be built must not stop the others
            failed.append(name)
            print(f"{name}: FAILED {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
