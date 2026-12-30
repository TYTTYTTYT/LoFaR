"""Accuracy against cost at 128k: each method's average rank (the main table's: six benchmarks at 128k and the perplexity at
512k-1M, ranked among the eight methods with ties at the displayed precision sharing a rank) against its cost, measured with the
same engine on one GPU at batch 1 for one prompt of 131072 tokens (bench/method_cost.py): prefill seconds, decode milliseconds per
token, and the keys and values a method needs for the prompt.  That last one is not what the engine stores for every baseline (it
keeps DPE's keys per query head, ReRoPE's and Self-Extend's in two layouts, to save rotations): each baseline can work from a plain
cache of keys and values rotated on the fly, so its need is the plain cache (the YaRN row's, which is one); LoFaR's is its own
cache (values, the low-frequency key dimensions of the far field, the recent field's ring and the sinks).  The engine's own numbers
are printed.  The step line joins the settings no other setting beats on both axes (the Pareto front: better rank, lower cost).

    python analysis/fig_pareto.py [--out DIR] [--cost-dir DIR] [--only pareto,teaser] [--teaser MODEL]

  pareto    pareto.tex / .pdf / .png: rows = the three costs, columns = Qwen3-8B, Llama-3-8B, OLMo-2-7B
  teaser    pareto_teaser.pdf: one model (default llama3-8b-instruct), the three costs in a row

DIR: default $LOFAR_FIGS, else <results root>/figs; cost files: <results root>/cost/<model>_T131072.json.  Drawn by LaTeX
(pgfplots): needs pdflatex.  A figure whose cost file or ranks are missing is not written."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import fig_style as S  # noqa: E402
import paper_data as P  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

OUT = os.environ.get("LOFAR_FIGS", f"{OUTPUTS}/figs")
TEXT, MUTED, GRID, OURS, OTHER, FRONT = S.TEXT, S.MUTED, S.GRID, S.OURS, S.OTHER, S.FRONT
SHORT = {"lofar": S.OURS_LABEL, "yarn": "YaRN", "ntk": "NTK", "se": "SE", "dpe": "DPE", "jl": "Jet-Long", "rerope": "ReRoPE", "dca": "DCA"}
MEASURES = [("kv_need", "keys and values (GB)"), ("prefill_s", "prefill time (s)"), ("decode_ms", "decode time (ms per token)")]
PANELS = tuple(P.BY[m] for m in ("qwen3-8b", "llama3-8b-instruct", "olmo2-7b-instruct"))


def points(cfg, cost_dir, T):
    """One point per method of a model: its average rank and the measured cost of its setting; None when the cost file or a rank is
    missing.  A method without a measurement is left out."""
    f = os.path.join(cost_dir, f"{cfg['model']}_T{T}.json")
    if not P.full(int(os.path.exists(f)), 1, f):
        return None
    cost = json.load(open(f))
    _, Rk, avg = P.long_table(cfg)
    if np.isnan(avg).any():
        print(f"{cfg['disp']}: no average rank (benchmark results missing)")
        return None
    if np.isnan(Rk).any():
        print(f"{cfg['disp']}: average rank over {int((~np.isnan(Rk).any(0)).sum())} of {Rk.shape[1]} columns (the others lack a method)")
    plain = cost.get(cfg["yarn"], {}).get("kv_gb")
    out = []
    for (k, _), acc in zip(P.ROWS, avg):
        m = cost.get(cfg[k])
        if m is None or plain is None:
            print(f"{cfg['disp']}: no cost measurement of {cfg[k] if m is None else cfg['yarn']} in {f}")
            continue
        out.append(dict(key=k, tag=cfg[k], acc=float(acc), prefill_s=m["prefill_s"], decode_ms=m["decode_ms"], kv_gb=m["kv_gb"], kv_need=m["kv_gb"] if k == "lofar" else plain))
    return out or None


def front(pts, q):
    """Indices of the non-dominated points (lower cost and better, i.e. lower, average rank), by cost."""
    idx = sorted(range(len(pts)), key=lambda i: (pts[i][q], pts[i]["acc"]))
    keep, best = [], 1e9
    for i in idx:
        if pts[i]["acc"] < best:
            keep.append(i)
            best = pts[i]["acc"]
    return keep


# ---- drawn by LaTeX (pgfplots): the paper's own fonts, labels placed in points --------------------------------------------------
W_PT, H_PT = 136.0, 100.0                # the plot area of one panel
FS, LINE = 6.5, 7.4                      # label size (pt) and the least distance between two label baselines
CHAR = 3.05                              # mean advance of a label character at FS (Times), for the room a label needs


def layout(pts, q, native=None):
    """Axis limits and label positions of one panel.  The marks take the left part of the panel so that a label fits right of its
    mark.  A label goes to the first of these places where it touches neither another label nor another mark: right of its mark, right
    and one line lower or higher, left of its mark, right and two lines lower or higher (a thin leader joins a moved label to its mark).
    LoFaR's label sits right of its larger mark and above the front line that leaves it.
    Returns (xmin, xmax, ymin, ymax, [(point, label x offset pt, label y offset pt, anchor)])."""
    xs, ys = [p[q] for p in pts], [p["acc"] for p in pts]
    srt = sorted(xs)
    # A baseline far off the others' scale (DPE's decode: its keys are stored per query head) would squeeze every other mark into a
    # corner: it is drawn at the right edge with its value, and the axis follows the rest.
    off = {i for i in range(len(pts)) if pts[i]["key"] != "lofar" and len(srt) > 2 and xs[i] == srt[-1] and srt[-1] - srt[0] > 3 * (srt[-2] - srt[0])}
    x0, x1 = min(xs), max(x for i, x in enumerate(xs) if i not in off)
    y0, y1 = min(ys), max(ys)
    width = lambda p: len(SHORT[p["key"]]) * (CHAR * 1.12 if p["key"] == "lofar" else CHAR) + (len(f" ({p[q]:.1f})") * CHAR if p.get("off") else 0)
    for i, p in enumerate(pts):
        p["off"] = i in off
    room = max(width(p) + (11 if p["key"] == "lofar" else 6) for p in pts)
    span = (x1 - x0) or x1 * 0.1
    left = 9.0                                                    # pt between the axis and the cheapest mark
    xmin = x0 - span * left / max(W_PT - left - room - 3, 30)
    xmax = x1 + (x1 - xmin) * (room + 3) / (W_PT - room - 3)
    top, bottom = 13.0, (15.0 if native is not None else 9.0)     # pt above the best rank (LoFaR's label) and below the worst (the native line's label)
    unit = (y1 - y0 or 1.0) / (H_PT - top - bottom)
    ymin, ymax = y0 - top * unit, y1 + bottom * unit
    X = lambda v: (v - xmin) / (xmax - xmin) * W_PT
    Y = lambda v: (v - ymin) / (ymax - ymin) * H_PT              # pt below the top edge (rank 1 at the top)
    xs = [xmax - (xmax - xmin) * 5.0 / W_PT if i in off else x for i, x in enumerate(xs)]      # an off-scale mark sits 5 pt inside the right edge
    for i, p in enumerate(pts):
        p["xdraw"] = xs[i]
    marks = [(X(xs[i]), Y(ys[i]), 4.0 if pts[i]["key"] == "lofar" else 2.6, i) for i in range(len(pts))]
    boxes, out = [], []
    if native is not None:                                        # the unmodified model's cost: a dashed line with its label at the bottom;
        boxes.append((X(native) + 1.5, H_PT - 10.5, X(native) + 3 + len("plain RoPE") * CHAR * 0.94, H_PT))   # no label on either
        boxes.append((X(native) - 2.2, 0.0, X(native) + 2.2, H_PT))

    def overlap(b, me):
        """Area (pt^2) a label box shares with the labels placed so far and with the other marks; a box that leaves the panel is refused."""
        if b[0] < 1 or b[2] > W_PT - 1 or b[1] < 1 or b[3] > H_PT - 1:
            return 1e9
        area = lambda a, c: max(0.0, min(a[2], c[2]) - max(a[0], c[0])) * max(0.0, min(a[3], c[3]) - max(a[1], c[1]))
        return sum(area(b, c) for c in boxes) + sum(area(b, (mx - r, my - r, mx + r, my + r)) for mx, my, r, i in marks if i != me)

    for i in sorted(range(len(pts)), key=lambda i: (ys[i], xs[i])):
        p, w = pts[i], width(pts[i])
        px, py = X(xs[i]), Y(ys[i])
        if p["key"] == "lofar":
            cands = [(8.0, -5.2, "west")]
        elif p["off"]:
            cands = [(-4.6, k * LINE * 0.92, "east") for k in (0, 1, -1, 2, -2)]
        else:                                           # right of the mark first, then left, on the mark's line, then one, two, three lines away
            d, ln = 4.6, LINE * 0.92
            cands = [(sx * d, k * ln, anc) for k in (0, 1, -1, 2, -2, 3, -3) for sx, anc in ((1, "west"), (-1, "east"))]
        box = lambda dx, dy, anc: ((px + dx - 1.5, py + dy - 3.9, px + dx + w + 1.5, py + dy + 3.9) if anc == "west"
                                   else (px + dx - w - 1.5, py + dy - 3.9, px + dx + 1.5, py + dy + 3.9))
        cost = [overlap(box(*c), i) for c in cands]
        k = next((n for n, v in enumerate(cost) if v == 0), int(np.argmin(cost))) if p["key"] != "lofar" else 0
        dx, dy, anc = cands[k]
        boxes.append(box(dx, dy, anc))
        out.append((p, dx, dy, anc))
    return xmin, xmax, ymin, ymax, out


def tex_panel(cfg, pts, q, label, first_row, first_col):
    # The unmodified model computes plain attention over all keys: the cost of the "plain" method, measured as the YaRN row (YaRN only
    # changes the rotary frequencies).  Drawn in every panel; in the size panels every baseline sits on it: each of them needs
    # the plain cache of keys and values.
    native = next((p[q] for p in pts if p["key"] == "yarn"), None)
    xmin, xmax, ymin, ymax, labs = layout(pts, q, native)
    step = 1 if ymax - ymin < 5.2 else 2
    ticks = ",".join(str(t) for t in range(1, 9) if ymin <= t <= ymax and (t - 1) % step == 0)
    L = [r"\nextgroupplot[xmin=%.5g, xmax=%.5g, ymin=%.5g, ymax=%.5g, ytick={%s}, xlabel={%s}%s%s]" % (
        xmin, xmax, ymin, ymax, ticks, label, ", ylabel={average rank}" if first_col else "",
        (", title={\\textbf{%s}\\\\[-1pt]{\\color{muted}\\fontsize{6.4}{7}\\selectfont native %dk context}}" % (cfg["disp"], cfg["L0"] // 1024)) if first_row else "")]
    f = front(pts, q)                                              # the front as a staircase across the panel, the beaten region shaded
    v = [(pts[f[0]][q], ymax)]
    for n in f:
        v += [(pts[n][q], v[-1][1]), (pts[n][q], pts[n]["acc"])]
    v.append((xmax, v[-1][1]))
    path = " -- ".join("(axis cs:%.5g,%.5g)" % c for c in v)
    L.append(r"\fill[beaten] %s -- (axis cs:%.5g,%.5g) -- cycle;" % (path, xmax, ymax))
    L.append(r"\draw[frontline] %s;" % path)
    if native is not None:
        L.append(r"\draw[nativeline] (axis cs:%.5g,%.5g) -- (axis cs:%.5g,%.5g);" % (native, ymin, native, ymax))
        L.append(r"\node[anchor=south west, inner sep=0pt, font=\fontsize{6}{7}\selectfont, text=muted] at ([xshift=2.5pt, yshift=2.5pt]axis cs:%.5g,%.5g) {plain RoPE};" % (native, ymax))
    for p, dx, dy, anc in labs:
        ours = p["key"] == "lofar"
        cc = "axis cs:%.5g,%.5g" % (p["xdraw"], p["acc"])
        c = "(" + cc + ")"
        if abs(dy) > 1.5 and not ours:
            L.append(r"\draw[leader] %s -- ([xshift=%.1fpt, yshift=%.1fpt]%s);" % (c, dx - (1.0 if dx > 0 else -1.0), -dy, cc))
        L.append(r"\node[%s] at %s {};" % ("oursmark" if ours else ("offmark" if p["off"] else "basemark"), c))
        L.append(r"\node[lab%s%s] at ([xshift=%.1fpt, yshift=%.1fpt]%s) {%s};" % (", font=\\fontsize{6.5}{7}\\selectfont\\bfseries, ourslab" if ours else "", ", anchor=east" if anc == "east" else "", dx - (1.2 if ours else 0), -dy, cc, SHORT[p["key"]] + (f" ({p[q]:.1f})" if p["off"] else "")))
    return "\n".join(L)


def tex_compact(cfg, pts, q, label, first, last):
    """One small panel of the teaser: average rank against one cost for one model; every method in its colour of
    fig_style.METHOD_COLOR (legend below the panels), no point off the axis, the front and the unmodified model's cost (dashed) as in
    the full figure."""
    native = next((p[q] for p in pts if p["key"] == "yarn"), None)
    xs = [p[q] for p in pts] + ([native] if native else [])
    x0, x1 = min(xs), max(xs)
    span = x1 - x0 or x1 * 0.1
    xmin, xmax = x0 - 0.1 * span, x1 + 0.1 * span
    ys = [p["acc"] for p in pts]
    ymin, ymax = 0.6, max(ys) + 0.5
    L = [r"\nextgroupplot[xmin=%.5g, xmax=%.5g, ymin=%.5g, ymax=%.5g, ytick={1,3,5,7}, title={%s}%s]" % (
        xmin, xmax, ymin, ymax, label, ", ylabel={average rank}" if first else ", yticklabels={}")]
    f = front(pts, q)
    v = [(pts[f[0]][q], ymax)]
    for n in f:
        v += [(pts[n][q], v[-1][1]), (pts[n][q], pts[n]["acc"])]
    v.append((xmax, v[-1][1]))
    path = " -- ".join("(axis cs:%.5g,%.5g)" % c for c in v)
    L.append(r"\fill[beaten] %s -- (axis cs:%.5g,%.5g) -- cycle;" % (path, xmax, ymax))
    L.append(r"\draw[frontline] %s;" % path)
    if native is not None:
        L.append(r"\draw[nativeline] (axis cs:%.5g,%.5g) -- (axis cs:%.5g,%.5g);" % (native, ymin, native, ymax))
    for p in sorted(pts, key=lambda p: p["key"] == "lofar"):          # LoFaR drawn last, on top
        cc = "axis cs:%.5g,%.5g" % (p[q], p["acc"])
        L.append(r"\node[%s, fill=m%s] at (%s) {};" % ("oursmark" if p["key"] == "lofar" else "basemark", p["key"], cc))
    return "\n".join(L)


def hexc(c):
    return c.lstrip("#").upper()


def pdflatex(doc, name, keep_tex=False):
    """Typeset a standalone document to OUT/<name>.pdf (and keep OUT/<name>.tex)."""
    os.makedirs(OUT, exist_ok=True)
    if keep_tex:
        open(f"{OUT}/{name}.tex", "w").write(doc)
    if not shutil.which("pdflatex"):
        print(f"{name}: pdflatex not found, no PDF written" + (f" ({OUT}/{name}.tex holds the drawing)" if keep_tex else ""))
        return False
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/{name}.tex", "w").write(doc)
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=d, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:])
            raise SystemExit("pdflatex failed")
        shutil.copy(f"{d}/{name}.pdf", f"{OUT}/{name}.pdf")
    return True


def show(pts):
    for p in sorted(pts, key=lambda p: p["acc"]):
        print(f"  {SHORT[p['key']]:14s} {p['tag']:46s} rank {p['acc']:5.2f}  prefill {p['prefill_s']:6.2f} s  decode {p['decode_ms']:6.2f} ms  "
              f"keys and values needed {p['kv_need']:6.2f} GB (engine {p['kv_gb']:6.2f})")


def teaser(model, cost_dir, T):
    """The page-1 teaser: one model, the three costs in a row."""
    cfg = P.BY[model]
    pts = points(cfg, cost_dir, T)
    if pts is None:
        print("pareto_teaser: not written")
        return
    labels = {"kv_need": "memory (GB)", "prefill_s": "prefill (s)", "decode_ms": "decode (ms/token)"}
    panels = [tex_compact(cfg, pts, q, labels[q], k == 0, k == len(MEASURES) - 1) for k, (q, _) in enumerate(MEASURES)]
    mcol = "".join(r"\definecolor{m%s}{HTML}{%s}" % (k, hexc(c)) for k, c in S.METHOD_COLOR.items())
    names = dict(P.ROWS, lofar=S.OURS_LABEL)
    order = [k for k, _ in P.ROWS]
    cell = lambda k: (r"\tikz\node[%s, fill=m%s]{};\,%s" % ("oursmark" if k == "lofar" else "basemark", k, (r"\textbf{%s}" % names[k]) if k == "lofar" else names[k]))
    rows = [order[:4], order[4:]]
    legend = r"\\ ".join(" & ".join(cell(k) for k in r) for r in rows)
    doc = r"""\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{times}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{shapes.geometric}
\pgfplotsset{compat=1.17}
\definecolor{ink}{HTML}{%s}\definecolor{muted}{HTML}{%s}\definecolor{gridc}{HTML}{%s}\definecolor{ours}{HTML}{%s}\definecolor{other}{HTML}{%s}\definecolor{frontc}{HTML}{%s}%s
\tikzset{basemark/.style={circle, draw=white, line width=0.3pt, inner sep=0pt, minimum size=3.6pt}, oursmark/.style={circle, draw=white, line width=0.5pt, inner sep=0pt, minimum size=5.2pt}}
\begin{document}
\begin{tikzpicture}[
  basemark/.style={circle, draw=white, line width=0.3pt, inner sep=0pt, minimum size=3.6pt},
  offmark/.style={regular polygon, regular polygon sides=3, shape border rotate=-90, fill=other, draw=white, line width=0.3pt, inner sep=0pt, minimum size=4.0pt},
  oursmark/.style={circle, fill=ours, draw=white, line width=0.5pt, inner sep=0pt, minimum size=5.2pt},
  lab/.style={inner sep=0pt, text=ink},
  nativeline/.style={muted, line width=0.5pt, dash pattern=on 2pt off 1.5pt}, frontline/.style={frontc, line width=0.8pt, line join=miter}, beaten/.style={frontc, fill opacity=0.2}]
\begin{groupplot}[group style={group size=3 by 1, horizontal sep=7pt},
  width=58pt, height=60pt, scale only axis, y dir=reverse, axis x line*=bottom, axis y line*=left, axis line style={muted, line width=0.5pt},
  tick style={muted, line width=0.4pt}, major tick length=1.8pt, tick align=outside, tick label style={font=\fontsize{5.8}{6.5}\selectfont, text=ink},
  label style={font=\fontsize{6.6}{7.5}\selectfont, text=ink}, ylabel style={yshift=-4pt},
  title style={font=\fontsize{6.6}{7.5}\selectfont, text=ink, yshift=-3pt},
  grid=major, grid style={gridc, line width=0.35pt}, clip=false, max space between ticks=22pt,
  scaled x ticks=false, xticklabel style={/pgf/number format/fixed}]
%s
\end{groupplot}
\node[anchor=north, font=\fontsize{6.2}{7.4}\selectfont, text=ink, inner sep=0pt] at ([yshift=-15pt]group c2r1.south) {\begin{tabular}{@{}l@{\hspace{7pt}}l@{\hspace{7pt}}l@{\hspace{7pt}}l@{}}%s\end{tabular}};
\end{tikzpicture}
\end{document}
""" % (hexc(TEXT), hexc(MUTED), hexc(GRID), hexc(OURS), hexc(OTHER), hexc(FRONT), mcol, "\n".join(panels), legend)
    if pdflatex(doc, "pareto_teaser"):
        print(f"== {model}")
        show(pts)
        print(f"{OUT}/pareto_teaser.pdf")


def pareto(cost_dir, T):
    """The full figure: the three costs in rows, the models of PANELS in columns."""
    table = {cfg["model"]: points(cfg, cost_dir, T) for cfg in PANELS}
    if any(v is None for v in table.values()):
        print("pareto: not written")
        return
    panels = []
    for i, (q, label) in enumerate(MEASURES):
        for j, cfg in enumerate(PANELS):
            panels.append(tex_panel(cfg, table[cfg["model"]], q, label, i == 0, j == 0))
    doc = r"""\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{times}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{shapes.geometric}
\pgfplotsset{compat=1.17}
\definecolor{ink}{HTML}{%s}\definecolor{muted}{HTML}{%s}\definecolor{gridc}{HTML}{%s}\definecolor{ours}{HTML}{%s}\definecolor{other}{HTML}{%s}\definecolor{frontc}{HTML}{%s}
\begin{document}
\begin{tikzpicture}[
  basemark/.style={circle, fill=other, draw=white, line width=0.4pt, inner sep=0pt, minimum size=3.4pt},
  offmark/.style={regular polygon, regular polygon sides=3, shape border rotate=-90, fill=other, draw=white, line width=0.3pt, inner sep=0pt, minimum size=4.6pt},
  oursmark/.style={circle, fill=ours, draw=white, line width=0.6pt, inner sep=0pt, minimum size=6.2pt},
  lab/.style={anchor=west, inner sep=0pt, text=ink, font=\fontsize{6.5}{7}\selectfont}, ourslab/.style={fill=white, inner sep=1.2pt},
  leader/.style={gridc!60!other, line width=0.35pt}, nativeline/.style={muted, line width=0.5pt, dash pattern=on 2.2pt off 1.6pt}, frontline/.style={frontc, line width=0.9pt, line join=miter}, beaten/.style={frontc, fill opacity=0.2}]
\begin{groupplot}[group style={group size=3 by %d, horizontal sep=30pt, vertical sep=34pt},
  width=%.1fpt, height=%.1fpt, scale only axis, y dir=reverse, axis x line*=bottom, axis y line*=left, axis line style={muted, line width=0.5pt},
  tick style={muted, line width=0.4pt}, major tick length=2.2pt, tick align=outside, tick label style={font=\fontsize{6.8}{7.5}\selectfont, text=ink},
  label style={font=\fontsize{7.6}{8.5}\selectfont, text=ink}, xlabel style={yshift=2.5pt}, ylabel style={yshift=-3pt},
  grid=major, grid style={gridc, line width=0.4pt}, axis on top=false, clip=false,
  title style={font=\fontsize{8}{9}\selectfont, text=ink, align=left, anchor=south west, at={(rel axis cs:0,1)}, yshift=1pt, inner sep=0pt},
  scaled x ticks=false, xticklabel style={/pgf/number format/fixed}]
%s
\end{groupplot}
\end{tikzpicture}
\end{document}
""" % (hexc(TEXT), hexc(MUTED), hexc(GRID), hexc(OURS), hexc(OTHER), hexc(FRONT), len(MEASURES), W_PT, H_PT, "\n".join(panels))
    if pdflatex(doc, "pareto", keep_tex=True):
        if shutil.which("pdftoppm"):
            subprocess.run(["pdftoppm", "-r", "260", "-png", "-singlefile", f"{OUT}/pareto.pdf", f"{OUT}/pareto"], check=True)
        for m, pts in table.items():
            print(f"== {m}")
            show(pts)
        print(f"{OUT}/pareto.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT, help="folder of the figures")
    ap.add_argument("--cost-dir", default=f"{OUTPUTS}/cost", help="folder of the cost files of bench/method_cost.py")
    ap.add_argument("--T", type=int, default=131072, help="prompt length of the cost measurement")
    ap.add_argument("--only", default="pareto,teaser", help="comma list: pareto, teaser")
    ap.add_argument("--teaser", default="llama3-8b-instruct", help="the model of the teaser")
    a = ap.parse_args()
    OUT = a.out
    for name in a.only.split(","):
        pareto(a.cost_dir, a.T) if name == "pareto" else teaser(a.teaser, a.cost_dir, a.T)
