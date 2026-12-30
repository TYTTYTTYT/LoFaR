"""Figures of the main results, from the result files (CPU only).

    python analysis/fig_paper.py [--out DIR] [--only NAME[,NAME...]]        DIR: default $LOFAR_FIGS, else <results root>/figs

  retrieval_n4   4-needle pass rate per method and length, six models
  passkey        per method the longest length with every passkey sample right, six models
  ppl            perplexity against position along a PG-19 stream of 1M tokens, three models
  retrieval      passkey, 4 needles and 4 needles with the hint per method and length, four models

Each figure is written as <name>.pdf and <name>.png.  Settings and result folders: analysis/paper_data.py.  A cell without a result
is hatched; a figure without any result is not written."""
import argparse, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import paper_data as P  # noqa: E402
import fig_style as S  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

OUT = os.environ.get("LOFAR_FIGS", f"{OUTPUTS}/figs")
TEXT, MUTED = S.TEXT, S.MUTED
COLS = [(k, S.OURS_LABEL if k == "lofar" else lab) for k, lab in P.ROWS]       # LoFaR first, apart from the baselines
N4_MODELS = tuple(P.BY[m] for m in ("qwen3-8b", "qwen3-235b-a22b", "llama3-8b-instruct", "olmo2-7b-instruct", "gemma2-9b-it", "jet-nemotron-4b"))
GRID_MODELS = N4_MODELS[:4]
PPL_MODELS = tuple(P.BY[m] for m in ("qwen3-8b", "llama3-8b-instruct", "olmo2-7b-instruct"))
NOTRUN = "#b9b8b3"                                       # the hatching of a cell without a result


def save(fig, name, found, pdf_dpi="figure", **kw):
    if found:
        os.makedirs(OUT, exist_ok=True)
        fig.savefig(f"{OUT}/{name}.pdf", dpi=pdf_dpi, **kw)
        fig.savefig(f"{OUT}/{name}.png", dpi=220, **kw)
    plt.close(fig)
    print(f"saved {name}" if found else f"{name}: no results, not written")


def _lab(L):
    return f"{L // 1048576}M" if L >= 1048576 else f"{L // 1024}k"


def cell(ax, x, y0, v, cmap, bold, size):
    """One square of a grid: its value in percent on the accuracy colour, or hatched when there is no result."""
    face = "#ffffff" if v is None else cmap(v)
    ax.add_patch(Rectangle((x, y0), 1, 1, facecolor=face, edgecolor="white", linewidth=1.0))
    if v is None:
        ax.add_patch(Rectangle((x + 0.06, y0 + 0.06), 0.88, 0.88, facecolor="none", edgecolor=NOTRUN, hatch="//////", linewidth=0))
    else:
        lum = 0.2126 * face[0] + 0.7152 * face[1] + 0.0722 * face[2]
        ax.text(x + 0.5, y0 + 0.5, f"{100 * v:.0f}", ha="center", va="center", fontsize=size, color=TEXT if lum > 0.55 else "white", fontweight="bold" if bold else "normal")


def grid_cells(cfg, key, kind, lens):
    """{L: fraction, or None (not run)} of one method in the three-test grid.  kind: pk (passkey), n4 (4 needles), n4h (with the
    hint).  A baseline that fails at a length is not run at longer ones (the sweep's stop rule): those cells are 0, except from
    cfg['norun'][kind] on, where the baselines are not run because their cache does not fit."""
    if kind == "pk":                                    # a full cell has P.PK_N samples; at 8k two of the three depths coincide
        got = {L: v[0] / v[1] for L, v in P.passkey(cfg["model"], cfg[key]).items() if v[1] >= P.PK_N or (L in (2 * cfg["L0"], 8192) and v[1] >= 6)}
    else:
        got = {T: v[0] / 100 for T, v in P.niah(cfg["model"], cfg[key], hint=kind == "n4h").items() if v[1] >= P.niah_need(T)}
    out, last = {}, None
    for L in lens:
        if L in got:
            out[L] = got[L]; last = got[L]
        elif key != "lofar" and last is not None and last < 0.5 and L < cfg["norun"].get(kind, 1 << 62):
            out[L] = 0.0
        else:
            out[L] = None
    return out


def retrieval_grid(out="retrieval"):
    """Accuracy per method and length: models in columns, the three tests in rows (passkey, 4 needles, 4 needles with the hint),
    one row of cells per doubling of the length from 8k up, the same rows in every panel of a test.  Colour: one teal hue from light
    (0%) to dark (100%); hatched: not run."""
    S.use()
    cmap = LinearSegmentedColormap.from_list("acc", S.RAMP)
    tasks = [("pk", "NIAH\n(passkey)", 4194304), ("n4", "NIAH\n(4 needles)", 1048576), ("n4h", "NIAH\n(4 needles, hint)", 1048576)]
    plens = [[8192 * 2 ** k for k in range(int(math.log2(top // 8192)) + 1)] for _, _, top in tasks]
    hr = [len(v) for v in plens]                                     # rows per test
    W, H = 6.9, 6.4
    left, right, top_, bottom = 0.075, 0.925, 0.935, 0.12
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(3, len(GRID_MODELS), width_ratios=[len(COLS) + 0.4] * len(GRID_MODELS), height_ratios=hr, wspace=0.50, hspace=0.07, left=left, right=right, top=top_, bottom=bottom)
    GAP = 0.4                                                        # LoFaR's column stands apart from the baselines
    xs = [i + (GAP if i else 0.0) for i in range(len(COLS))]
    found = False
    for r, (kind, tname, top) in enumerate(tasks):
        lens = plens[r]
        for c, cfg in enumerate(GRID_MODELS):
            ax = fig.add_subplot(gs[r, c])
            for i, (key, _) in enumerate(COLS):
                cv = grid_cells(cfg, key, kind, lens)
                found = found or any(v is not None for v in cv.values())
                for k, L in enumerate(lens):
                    cell(ax, xs[i], k - 0.5, cv[L], cmap, i == 0, 4.6)
            ax.set_xlim(0, len(COLS) + GAP); ax.set_ylim(-0.5, hr[r] - 0.5)
            ax.set_yticks(range(len(lens))); ax.set_yticklabels([f"{_lab(L)}  ({L / cfg['L0']:g}×)" for L in lens], fontsize=5.2, color=TEXT)
            ax.set_xticks([x + 0.5 for x in xs])
            if r == len(tasks) - 1:
                ax.set_xticklabels([x[1] for x in COLS], fontsize=5.6, rotation=45, ha="right", rotation_mode="anchor", color=TEXT)
                ax.get_xticklabels()[0].set_fontweight("bold")
            else:
                ax.set_xticklabels([])
            if r == 0:
                ax.text(0, 1.0 + 0.55 / hr[0], cfg["disp"], transform=ax.transAxes, fontsize=7.4, color=TEXT, fontweight="bold", ha="left", va="bottom")
                ax.text(0, 1.0 + 0.12 / hr[0], f"native {cfg['L0'] // 1024}k context", transform=ax.transAxes, fontsize=6.3, color=MUTED, ha="left", va="bottom")
            ax.tick_params(length=0, pad=2)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c == 0:
                ax.set_ylabel(tname, fontsize=9.5, color=TEXT, fontweight="bold", labelpad=4, linespacing=1.15)
    cax = fig.add_axes([0.958, 0.17, 0.013, 0.50]); sw = (0.958, 0.105)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100)), cax=cax, orientation="vertical")
    cb.set_ticks([0, 50, 100]); cb.set_ticklabels(["0%", "50%", "100%"]); cb.ax.tick_params(labelsize=6.2, length=1.5, pad=1.5, colors=TEXT)
    cb.ax.yaxis.set_ticks_position("right"); cb.ax.yaxis.set_label_position("right"); cb.outline.set_visible(False)
    p0 = cax.get_position()
    fig.text(p0.x0 + p0.width / 2, p0.y0 - 0.012, "accuracy", ha="center", va="top", fontsize=7, color=TEXT)    # under the bar, horizontal
    fig.add_artist(Rectangle(sw, 0.013, 0.016, transform=fig.transFigure, facecolor="#ffffff", edgecolor=NOTRUN, hatch="//////", linewidth=0.4))
    fig.text(sw[0], sw[1] - 0.008, "not run", ha="left", va="top", fontsize=6.2, color=TEXT)
    save(fig, out, found, pdf_dpi=220, bbox_inches="tight", pad_inches=0.02)


def ppl_curves(out="ppl"):
    """Perplexity against position on the 1M PG-19 stream: log-spaced bins of the per-token NLL, then exp.  All eight methods, LoFaR
    solid and the baselines dashed; the perplexity axis is cut at 100."""
    S.use()
    edges = np.unique(np.geomspace(8192, 1048576, 22).astype(int))
    labels = dict(COLS)
    series = [(k, labels[k], S.METHOD_COLOR[k]) for k in ("lofar", "rerope", "dca", "jl", "se", "dpe", "yarn", "ntk")]
    DASH = (0, (3.2, 1.6))
    fig, axs = plt.subplots(1, 3, figsize=(3.3, 0.95), sharey=True, gridspec_kw={"wspace": 0.09})
    found = False
    for ax, cfg in zip(axs, PPL_MODELS):
        for key, lab, col in reversed(series):                    # LoFaR is drawn last, on top
            n = P.nll(P.stream(cfg["model"], cfg[key]))
            if n is None:
                continue
            n = n[:1048576]; found = True
            bins = [(a, min(b, len(n))) for a, b in zip(edges[:-1], edges[1:]) if a < len(n) - 1]     # the streams hold 1M - 1 tokens: the last bin is one short
            x = [math.sqrt(a * b) for a, b in bins]
            y = [math.exp(float(n[a:b].mean())) for a, b in bins]
            ours = key == "lofar"
            ax.plot(x, y, color=col, lw=1.0 if ours else 0.8, ls="-" if ours else DASH, label=lab, solid_capstyle="round", dash_capstyle="butt", zorder=4 if ours else 2)
        ax.axvline(131072, color=MUTED, lw=0.5, ls=":", zorder=1)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylim(8, 100); ax.set_xlim(8192, 1048576)
        ax.set_xticks([2**14, 2**16, 2**18, 2**20]); ax.set_xticklabels(["16k", "64k", "256k", "1M"], fontsize=5.8); ax.minorticks_off()
        ax.set_yticks([10, 20, 50, 100]); ax.set_yticklabels(["10", "20", "50", "100"])
        S.clean(ax, "y")
        ax.annotate(cfg["disp"], (0, 1), xycoords="axes fraction", xytext=(0, 8.2), textcoords="offset points", fontsize=6.0, color=TEXT, fontweight="bold", ha="left", va="bottom")
        ax.annotate(f"native {cfg['L0'] // 1024}k context", (0, 1), xycoords="axes fraction", xytext=(0, 1.5), textcoords="offset points", fontsize=5.4, color=MUTED, ha="left", va="bottom")
        if ax is axs[1]:
            ax.set_xlabel("position", color=TEXT, labelpad=1)
    axs[0].set_ylabel("perplexity", color=TEXT)
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=c, lw=1.0 if k == "lofar" else 0.8, ls="-" if k == "lofar" else DASH) for k, _, c in series]
    fig.legend(h, [x[1] for x in series], frameon=False, fontsize=5.9, loc="upper center", ncol=4, handlelength=2.0, columnspacing=0.9, handletextpad=0.4, labelspacing=0.25,
               bbox_to_anchor=(0.52, 1.36))
    save(fig, out, found, bbox_inches="tight", pad_inches=0.01)


def n4_cells(cfg, key, lens):
    """{L: 4-needle pass rate as a fraction, or None}: measured cells only, a cell needs P.niah_need items."""
    d = P.niah(cfg["model"], cfg[key])
    return {L: d[L][0] / 100 if L in d and d[L][1] >= P.niah_need(L) else None for L in lens}


def passkey_full(cfg, key):
    """The longest length up to which a method answers every passkey sample at every tested length (None: it fails at the first one)."""
    d = P.passkey(cfg["model"], cfg[key])
    best = None
    for L in sorted(d):
        ok, n = d[L]
        if n == 0:
            continue
        if ok == n:
            best = L
        else:
            break
    return best


def passkey_bars(out="passkey"):
    """One column wide, 2 x 3 panels, one per model: per method the longest length with every passkey sample right.  The bars start
    at the model's native context; the axis is logarithmic and ends at 4M, the longest length tested."""
    S.use()
    W, H = 3.03, 2.0
    fig, axes = plt.subplots(2, 3, figsize=(W, H))
    fig.subplots_adjust(left=0.075, right=0.997, top=0.905, bottom=0.215, wspace=0.42, hspace=0.42)
    TOP = 4194304
    found = False
    for ax, cfg in zip(axes.flat, N4_MODELS):
        base = math.log2(cfg["L0"])
        for i, (key, _) in enumerate(COLS):
            if not P.passkey(cfg["model"], cfg[key]):               # no run of this method: no bar and no mark
                continue
            found = True
            L = passkey_full(cfg, key)
            ours = key == "lofar"
            h = 0.0 if L is None or L <= cfg["L0"] else math.log2(L) - base
            if h > 0:
                ax.bar(i, h, bottom=base, width=0.6, color=S.OURS if ours else S.OTHER, linewidth=0, zorder=3)
            ax.text(i, base + h + 0.15, "×" if L is None else _lab(L), ha="center", va="bottom", fontsize=3.4, color=S.TEXT if L is not None else S.MUTED,
                    fontweight="bold" if ours else "normal", zorder=4, rotation=0 if L is None else 90)   # vertical: neighbors do not touch
        ticks = [t for t in (4096 * 4 ** k for k in range(6)) if t >= cfg["L0"]]
        ax.set_ylim(base, math.log2(TOP) + 2.3)
        ax.set_yticks([math.log2(t) for t in ticks]); ax.set_yticklabels([_lab(t) for t in ticks], fontsize=3.9, color=S.TEXT)
        ax.set_xlim(-0.6, len(COLS) - 0.4); ax.set_xticks(range(len(COLS)))
        if ax in axes[-1]:
            ax.set_xticklabels([x[1] for x in COLS], fontsize=4.0, rotation=55, ha="right", rotation_mode="anchor", color=S.TEXT)
            ax.get_xticklabels()[0].set_fontweight("bold")
        else:
            ax.set_xticklabels([])
        ax.tick_params(length=0, pad=1.0)
        ax.grid(axis="y", color=S.GRID, linewidth=0.4, zorder=0); ax.set_axisbelow(True)
        for n, sp in ax.spines.items():
            sp.set_visible(n == "bottom"); sp.set_color(S.MUTED); sp.set_linewidth(0.6)
        ax.annotate(cfg["disp"], (0, 1), xycoords="axes fraction", xytext=(0, 7.0), textcoords="offset points", fontsize=4.8, color=S.TEXT, fontweight="bold", ha="left", va="bottom")
        ax.annotate(f"native {cfg['L0'] // 1024}k context", (0, 1), xycoords="axes fraction", xytext=(0, 1.5), textcoords="offset points", fontsize=4.1, color=S.MUTED, ha="left", va="bottom")
    save(fig, out, found)


def retrieval_n4(out="retrieval_n4", lo=32768, top=1048576):
    """4 needles only, lengths from 32k, two text columns wide, three models per row."""
    S.use()
    cmap = LinearSegmentedColormap.from_list("acc", S.RAMP)
    lens = [lo * 2 ** k for k in range(int(math.log2(top // lo)) + 1)]
    n = len(lens)
    W = 6.9
    cell_in = 0.185                                               # inches per row
    NC = 3                                                        # models per row
    NR = -(-len(N4_MODELS) // NC)
    head_in, lab_in, gap_in = 0.31, 0.62, 0.05                   # a row's title above; the method labels only under the bottom row
    H = NR * (cell_in * n + head_in) + (NR - 1) * gap_in + lab_in + 0.03
    fig = plt.figure(figsize=(W, H))
    left, right = 0.092, 0.908
    bottom, top_ = lab_in / H, 1 - head_in / H
    gs = fig.add_gridspec(NR, NC, wspace=0.50, hspace=(head_in + gap_in) / (cell_in * n), left=left, right=right, top=top_, bottom=bottom)
    GAP = 0.4
    xs = [i + (GAP if i else 0.0) for i in range(len(COLS))]
    found = False
    for idx, cfg in enumerate(N4_MODELS):
        r, c = divmod(idx, NC)
        ax = fig.add_subplot(gs[r, c])
        for i, (key, _) in enumerate(COLS):
            cv = n4_cells(cfg, key, lens)
            found = found or any(v is not None for v in cv.values())
            for k, L in enumerate(lens):
                cell(ax, xs[i], k - 0.5, cv[L], cmap, i == 0, 4.6)
        ax.set_xlim(0, len(COLS) + GAP); ax.set_ylim(-0.5, n - 0.5)
        ax.set_yticks(range(n)); ax.set_yticklabels([f"{_lab(L)}  ({L / cfg['L0']:g}×)" for L in lens], fontsize=5.2, color=S.TEXT)
        ax.set_xticks([x + 0.5 for x in xs])
        if idx + NC >= len(N4_MODELS):                            # method labels under the bottom row only
            ax.set_xticklabels([x[1] for x in COLS], fontsize=5.6, rotation=45, ha="right", rotation_mode="anchor", color=S.TEXT)
            ax.get_xticklabels()[0].set_fontweight("bold")
        else:
            ax.set_xticklabels([])
        ax.tick_params(length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0, 1.0 + 0.62 / n, cfg["disp"], transform=ax.transAxes, fontsize=7.4, color=S.TEXT, fontweight="bold", ha="left", va="bottom")
        ax.text(0, 1.0 + 0.14 / n, f"native {cfg['L0'] // 1024}k context", transform=ax.transAxes, fontsize=6.3, color=S.MUTED, ha="left", va="bottom")
    # one row label for the whole figure, inside its left edge
    fig.text(0.012, (bottom + top_) / 2, "NIAH (4 needles)", rotation=90, ha="left", va="center", fontsize=7.5, color=S.TEXT, fontweight="bold")
    cax = fig.add_axes([0.936, bottom + 0.02, 0.013, (cell_in * n - 0.12) / H])   # the labels of the bar end inside the figure
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100)), cax=cax, orientation="vertical")
    cb.set_ticks([0, 50, 100]); cb.set_ticklabels(["0%", "50%", "100%"]); cb.ax.tick_params(labelsize=6.0, length=1.5, pad=1.5, colors=S.TEXT)
    cb.outline.set_visible(False)
    save(fig, out, found)


FIGURES = {"retrieval": retrieval_grid, "retrieval_n4": retrieval_n4, "passkey": passkey_bars, "ppl": ppl_curves}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT, help="folder of the figures")
    ap.add_argument("--only", default=",".join(FIGURES), help="comma list of figure names")
    a = ap.parse_args()
    OUT = a.out
    failed = []
    for name in a.only.split(","):
        try:
            FIGURES[name]()
        except Exception as e:                          # noqa: BLE001  one figure that cannot be drawn must not stop the others
            failed.append(name)
            print(f"{name}: FAILED {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
