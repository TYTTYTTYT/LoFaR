"""The band-intervention tables from the results of tools/static_attn/static_attn.py (<results root>/static_attn/*.json).
  python tools/static_attn/table.py                 the .tex files go to $LOFAR_TABLES (default <results root>/tables)
Perplexity of each condition; passkey accuracy in parentheses where it is below 100%.
  static.tex         panel (a): all heads of four models (Llama-3-8B-Instruct 8k, L_r 1536; Qwen3-8B 32k, L_r 8192; Qwen3.5-9B and
                     Gemma-4-12B 128k, L_r 8192, their attention / global layers only); panel (b): only the streaming or only the
                     retrieval heads of Llama-3 and Qwen3, the 10% most extreme heads (--heads streaming10 / retrieval10).  Each with
                     the band group replaced by its static term ("Static") or removed ("Removed").  The table is inputted bare (it
                     carries its resizeboxes).
  static_all.tex     panel (a) alone;  static_heads.tex: panel (b) alone, recent field, compact;  static_heads_far.tex: panel (b) with
                     a far row (far low bands alone static / removed, tag _farlow);  static_balanced.tex: panel (b) on the
                     layer-balanced halves of the head-band table (--heads streaming / retrieval)
  scramble_win.tex   random phase on one group of bands in one field, all heads, inside the training window (no pin): Llama-3-8B,
                     Qwen3-8B, Jet-Nemotron-4B, Gemma-2-9B;  scramble_win_recent.tex: the same for Qwen3.5-9B and Gemma-4-12B
  ladder_remove.tex  one group of bands of one field removed;  ladder_step2.tex: random phase and static term on the cells whose
                     removal matters;  ladder_full.tex: every group of every field under the three interventions
  bands.tex          random phase and removal at 128k, beyond the training windows, with the far low-frequency bands held at lag L_r
                     (static_attn.py --pin): perplexity and passkey accuracy of Llama-3-8B and Qwen3-8B"""
import glob
import json
import os
import sys

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, R)
from lofar.paths import OUTPUTS  # noqa: E402

OUT = f"{OUTPUTS}/static_attn"
MODELS = [("llama3-8b-instruct", 1536, "Llama-3-8B"), ("qwen3-8b", 8192, "Qwen3-8B")]
HYBRIDS = [("Qwen3.5-9B", 8192, "Qwen3.5-9B"), ("gemma-4-12B", 8192, "Gemma-4-12B")]
# the hybrids of the band tables (engine models, inside their windows); Qwen3.5-9B and Gemma-4-12B: scramble_win_recent.tex
HYBRIDS_MAIN = [("jet-nemotron-4b", 8192, "Jet-Nemotron-4B"), ("gemma2-9b-it", 1536, "Gemma-2-9B")]
ROWS = [("high", "high-frequency bands"), ("mid", "mid-frequency bands"), ("highmid", "high- and mid-frequency bands"),
        ("low", "low-frequency bands"), ("all", "all bands")]


def load(model, L, heads=""):
    res = {}
    pat = f"{OUT}/{model}_L{L}_{heads}.json" if heads else f"{OUT}/{model}_L{L}_*.json"
    for f in sorted(glob.glob(pat)):
        if not heads and ("_streaming" in f or "_retrieval" in f):
            continue
        res.update(json.load(open(f)))
    return res


def fmt(r, k=False):
    """A cell: the perplexity, with the passkey accuracy appended when it is below 100%; -- without a result.  k: perplexities from
    1000 on as 36.4k."""
    if not r or "ppl" not in r:
        return "--"
    p = r["ppl"]
    s = f"{p:.1f}" if p < 100 else (f"{p:.0f}" if p < 1000 else (f"{p / 1000:.1f}k" if k else f"{p:,.0f}".replace(",", "{,}")))
    if r.get("pk", 100) < 99.5:
        s += f"\\pk{{{r['pk']:.0f}}}"
    return s


def panel_all():
    """(a) all heads, four models: Static / Removed per model."""
    cols = [load(m, L) for m, L, _ in MODELS + HYBRIDS]
    names = [n for _, _, n in MODELS + HYBRIDS]
    out = [r"\begin{tabular}{@{}l rr rr rr rr@{}}", r"\toprule",
           r"\multicolumn{9}{@{}l}{\textbf{(a) All heads}} \\[2pt]",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for n in names) + r" \\",
           r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(l){8-9}",
           "Bands & " + " & ".join(["Static", "Removed"] * 4) + r" \\", r"\midrule",
           "No intervention & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{fmt(c.get('none'))}}}" for c in cols) + r" \\",
           r"\midrule", r"\multicolumn{9}{@{}l}{\emph{Recent field}} \\"]
    for g, label in ROWS:
        cells = []
        for c in cols:
            cells += [fmt(c.get(f"near_{g}_static")), fmt(c.get(f"near_{g}_drop"))]
        out.append(rf"\quad {label} & " + " & ".join(cells) + r" \\")
    out += [r"\midrule", r"\multicolumn{9}{@{}l}{\emph{Far field, high- and mid-frequency bands removed}} \\"]
    cells = []
    for c in cols:
        cells += [fmt(c.get("far_static")), fmt(c.get("far_drop"))]
    out += [r"\quad low-frequency bands & " + " & ".join(cells) + r" \\", r"\bottomrule", r"\end{tabular}"]
    return out


def panel_scramble(models=None):
    """One group of bands of one field given a random phase per key, all heads, inside the training window.
    models: the columns (default: the two dense models and the two hybrids of the comparisons)."""
    models = models or MODELS + HYBRIDS_MAIN
    cols = [load(m, L) for m, L, _ in models]
    names = [n for _, _, n in models]
    rows = [("high", "high-frequency bands"), ("mid", "mid-frequency bands"), ("low", "low-frequency bands"),
            ("highmid", "high- and mid-frequency bands")]
    out = [r"\begin{tabular}{@{}l " + "r" * len(models) + "@{}}", r"\toprule",
           "Random phase on & " + " & ".join(names) + r" \\", r"\midrule",
           "No intervention & " + " & ".join(fmt(c.get("none")) for c in cols) + r" \\"]
    for fld, title in (("near", "Recent field"), ("far", "Far field")):
        out += [r"\midrule", rf"\multicolumn{{{len(models) + 1}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for g, label in rows:
            out.append(rf"\quad {label} & " + " & ".join(fmt(c.get(f"{fld}_{g}_scramble")) for c in cols) + r" \\")
    # the far low bands by their static term (all heads; run "far_static": far high and mid removed)
    out += [r"\midrule", rf"\multicolumn{{{len(models) + 1}}}{{@{{}}l}}{{\emph{{Far field, static term instead of a random phase}}}} \\",
            r"\quad low-frequency bands$^\ast$ & " + " & ".join(fmt(c.get("far_static")) for c in cols) + r" \\"]
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def panel_heads(sfx="10", title=r"\textbf{(b) The tenth of the heads most clearly streaming or retrieval}", far=False, base=False, no_low=False,
                compact=False):
    """(b) streaming / retrieval heads only, Llama-3 and Qwen3 (the models with DuoAttention gates): sfx "10" the 10% most extreme heads,
    "" the layer-balanced halves of the head-band table (static_balanced.tex)."""
    cols = [(load(m, L, "streaming" + sfx), load(m, L, "retrieval" + sfx)) for m, L, _ in MODELS]
    if far:                                                  # the far row (tag _farlow): far low bands alone static / removed
        for (st, rt), (m, L, _) in zip(cols, MODELS):
            st.update({k: v for k, v in load(m, L, f"streaming{sfx}_farlow").items() if k.startswith("far_")})
            rt.update({k: v for k, v in load(m, L, f"retrieval{sfx}_farlow").items() if k.startswith("far_")})
    # compact: short model names with the unmodified perplexity in the header, no control row and no "Recent field" row, short band
    # labels
    heads = ([f"{SHORT.get(n, n)} (unmodified: {fmt(load(m, L).get('none'))})" for m, L, n in MODELS] if compact else [n for _, _, n in MODELS])
    out = [r"\begin{tabular}{@{}l rr rr rr rr@{}}", r"\toprule"] + ([rf"\multicolumn{{9}}{{@{{}}l}}{{{title}}} \\[2pt]"] if title else []) + [
           " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{n}}}" for n in heads) + r" \\",
           r"\cmidrule(lr){2-5} \cmidrule(l){6-9}",
           " & " + " & ".join([r"\multicolumn{2}{c}{Streaming}", r"\multicolumn{2}{c}{Retrieval}"] * 2) + r" \\",
           r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(l){8-9}",
           ("Recent bands & " if compact else "Bands & ") + " & ".join(["Static", "Removed"] * 4) + r" \\", r"\midrule"]
    if (base or far) and not compact:                                          # the unmodified model as the first row
        out += ["No intervention & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{fmt(load(m, L).get('none'))}}}" for m, L, _ in MODELS) + r" \\",
                r"\midrule"]
    if not compact:
        out += [r"\multicolumn{9}{@{}l}{\emph{Recent field}} \\"]
    rows = ROWS[:-1] if (base or far) else ROWS          # base / far: without the all-bands row
    if no_low:                                         # without the low-frequency row
        rows = [r for r in rows if r[0] != "low"]
    for g, label in rows:
        cells = []
        for st, rt in cols:
            cells += [fmt(st.get(f"near_{g}_static")), fmt(st.get(f"near_{g}_drop")), fmt(rt.get(f"near_{g}_static")), fmt(rt.get(f"near_{g}_drop"))]
        out.append((f"{SHORTROW[g]} & " if compact else rf"\quad {label} & ") + " & ".join(cells) + r" \\")
    if far:
        out += [r"\midrule", r"\multicolumn{9}{@{}l}{\emph{Far field}} \\"]
        cells = []
        for st, rt in cols:
            cells += [fmt(st.get("far_low_static")), fmt(st.get("far_low_drop")), fmt(rt.get("far_low_static")), fmt(rt.get("far_low_drop"))]
        out.append(r"\quad low-frequency bands & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


# the ladder tables: removal, random phase and static term on four groups (high, mid, low, high + mid) of each field
LADDER = MODELS + HYBRIDS_MAIN
GROUPS4 = [("high", "high-frequency bands"), ("mid", "mid-frequency bands"), ("low", "low-frequency bands"),
           ("highmid", "high- and mid-frequency bands")]
STEP2 = [("near", "high"), ("near", "mid"), ("near", "low"), ("near", "highmid"), ("far", "low")]


def _head(models):
    return [r"\begin{tabular}{@{}l " + "r" * len(models) + "@{}}", r"\toprule", " & " + " & ".join(n for _, _, n in models) + r" \\", r"\midrule"]


SHORT = {"Llama-3-8B": "Llama", "Qwen3-8B": "Qwen", "Jet-Nemotron-4B": "Jet", "Gemma-2-9B": "Gemma"}   # model names of the column-wide tables
SHORTROW = {"high": "high", "mid": "mid", "highmid": "high + mid", "low": "low", "all": "all"}   # row labels of the compact head table


def _wide(models, blocks, first):
    """Header of a table with two blocks of the models side by side."""
    n = len(models)
    out = [r"\begin{tabular}{@{}l " + " ".join(["r" * n] * len(blocks)) + "@{}}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{b}}}" for b in blocks) + r" \\",
           " ".join(rf"\cmidrule({'lr' if i < len(blocks) - 1 else 'l'}){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(blocks))),
           first + " & " + " & ".join([SHORT.get(m, m) for _, _, m in models] * len(blocks)) + r" \\", r"\midrule"]
    return out


def panel_remove(models=None):
    """One group of bands of one field removed (all heads); rows = groups, columns = recent | far x models."""
    models = models or LADDER
    cols = [load(m, L) for m, L, _ in models]
    out = _wide(models, ["Recent field", "Far field"], "Bands removed")
    out += ["none & " + " & ".join(fmt(c.get("none")) for c in cols * 2) + r" \\", r"\midrule"]   # the control row, set off by a rule
    for g, _ in GROUPS4:
        cells = [fmt(c.get(f"{fld}_{g}_drop"), k=True) for fld in ("near", "far") for c in cols]
        out.append(("high + mid" if g == "highmid" else g) + " & " + " & ".join(cells) + r" \\")
    return out + [r"\bottomrule", r"\end{tabular}"]


def panel_step2(models=None):
    """The cells whose removal matters; columns = random phase | static term x models."""
    models = models or LADDER
    cols = [load(m, L) for m, L, _ in models]
    name = {"high": "high", "mid": "mid", "low": "low", "highmid": "high + mid"}
    out = _wide(models, ["Random phase", "Static term"], "Field, bands")
    out += ["No intervention & " + " & ".join(fmt(c.get("none")) for c in cols * 2) + r" \\", r"\midrule"]   # the control row, set off by a rule
    for fld, g in STEP2:
        cells = [fmt(c.get(f"{fld}_{g}_{m}"), k=True) for m in ("scramble", "static") for c in cols]
        out.append(("Recent, " if fld == "near" else "Far, ") + name[g] + " & " + " & ".join(cells) + r" \\")
    return out + [r"\bottomrule", r"\end{tabular}"]


def panel_ladder_full(models=None):
    """Every group of every field under the three interventions (removal, random phase, static term)."""
    models = models or LADDER
    cols = [load(m, L) for m, L, _ in models]
    out = _head(models) + ["No intervention & " + " & ".join(fmt(c.get("none")) for c in cols) + r" \\"]
    for fld, title in (("near", "Recent field"), ("far", "Far field")):
        for g, label in GROUPS4:
            out += [r"\midrule", rf"\multicolumn{{{len(models) + 1}}}{{@{{}}l}}{{\emph{{{title}, {label}}}}} \\"]
            for mode, lab in (("drop", "removed"), ("scramble", "random phase"), ("static", "static term")):
                out.append(rf"\quad {lab} & " + " & ".join(fmt(c.get(f"{fld}_{g}_{mode}")) for c in cols) + r" \\")
    return out + [r"\bottomrule", r"\end{tabular}"]


# the pinned runs (static_attn.py --pin): windows of PIN_T tokens, the far low-frequency bands held at lag L_r
PIN_T = 131072
BANDS = [(None, [("No intervention", "none")]),
         ("Recent field, random phase on", [("high-frequency bands", "near_high_scramble"), ("mid-frequency bands", "near_mid_scramble"),
                                            ("low-frequency bands", "near_low_scramble")]),
         ("Far field, random phase on", [("high-frequency bands", "far_high_scramble"), ("mid-frequency bands", "far_mid_scramble"),
                                         ("low-frequency, one phase per key", "far_low_scramble"),
                                         ("low-frequency, one phase for all keys", "far_low_shared")]),
         ("Far field, bands removed", [("high-frequency bands", "far_high_drop")])]


def load_pin(model, L):
    """Results of the pinned runs of a model, every tag merged."""
    res = {}
    for f in sorted(glob.glob(f"{OUT}/{model}_pin_L{L}_T{PIN_T}*.json")):
        res.update(json.load(open(f)))
    return res


def panel_bands():
    """Random phase and removal beyond the training window (pinned runs): perplexity and passkey accuracy of the two dense models, one
    row per intervention; a cell without a result prints --."""
    cols = [load_pin(m, L) for m, L, _ in MODELS]
    out = [r"\begin{tabular}{@{}l rr rr@{}}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for _, _, n in MODELS) + r" \\ \cmidrule(lr){2-3} \cmidrule(l){4-5}",
           "Intervention & " + " & ".join(["PPL & Passkey"] * len(MODELS)) + r" \\", r"\midrule"]
    for head, rows in BANDS:
        if head:
            out += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{head}}}}} \\"]
        for label, cond in rows:
            cells = []
            for c in cols:
                r = c.get(cond, {})
                cells += [fmt({"ppl": r["ppl"]} if "ppl" in r else None), f"{r['pk']:.0f}" if "pk" in r else "--"]
            out.append((r"\quad " if head else "") + f"{label} & " + " & ".join(cells) + r" \\")
    return out + [r"\bottomrule", r"\end{tabular}"]


def main():
    T = os.environ.get("LOFAR_TABLES", f"{OUTPUTS}/tables"); os.makedirs(T, exist_ok=True)
    body = [r"\resizebox{\textwidth}{!}{%"] + panel_all() + ["}", "", r"\vspace{6pt}", "", r"\resizebox{\textwidth}{!}{%"] + panel_heads() + ["}"]
    open(f"{T}/static.tex", "w").write("\n".join(body) + "\n")
    open(f"{T}/static_balanced.tex", "w").write("\n".join(panel_heads("", None)) + "\n")
    open(f"{T}/scramble_win.tex", "w").write("\n".join(panel_scramble()) + "\n")
    open(f"{T}/scramble_win_recent.tex", "w").write("\n".join(panel_scramble(HYBRIDS)) + "\n")
    # static_heads: the recent field only; static_heads_far (below): with the far row
    open(f"{T}/static_heads.tex", "w").write("\n".join(panel_heads(title=None, base=True, no_low=True, compact=True)) + "\n")
    open(f"{T}/ladder_remove.tex", "w").write("\n".join(panel_remove()) + "\n")
    open(f"{T}/ladder_step2.tex", "w").write("\n".join(panel_step2()) + "\n")
    open(f"{T}/ladder_full.tex", "w").write("\n".join(panel_ladder_full()) + "\n")
    open(f"{T}/static_heads_far.tex", "w").write("\n".join(panel_heads(title=None, far=True)) + "\n")
    open(f"{T}/static_all.tex", "w").write("\n".join([r"\resizebox{\textwidth}{!}{%"] + panel_all() + ["}"]) + "\n")
    open(f"{T}/bands.tex", "w").write("\n".join(panel_bands()) + "\n")
    for n in ("ladder_remove", "ladder_step2", "static_heads"):
        print(open(f"{T}/{n}.tex").read())


if __name__ == "__main__":
    main()
