"""One style for every figure.  Used by fig_paper.py and fig_pareto.py.

- Type: serif (Times), 8 pt; text in TEXT, secondary text and axes in MUTED, grid lines in GRID.
- LoFaR is always OURS, the aqua of the teal family of the retrieval figures (whose cells run from light to dark teal, RAMP), drawn
  heavier than the baselines and labelled "LoFaR (ours)" in bold.  Baselines: a fixed colour per method wherever lines must be told
  apart (METHOD_COLOR, colour follows the method in every figure), grey (OTHER) with direct labels where every method is a labelled
  point.  See METHOD_COLOR for how the eight line colours are assigned.
- Panels: no top and right spine, light grid behind the marks; a panel's title is the model's name in bold with "native Nk context"
  in MUTED under it."""
import matplotlib

TEXT, MUTED, GRID = "#1a1a19", "#6b6b66", "#e6e5e0"
OURS, OTHER, FRONT = "#1baf7a", "#8d8c86", "#c9c8c2"
RAMP = ["#f4f9f7", "#c3e3d8", "#72bba5", "#2b8c74", "#0c5444"]          # accuracy 0% (light) to 100% (dark)
# Eight lines in one panel (perplexity figure): LoFaR solid and the baselines dashed.  Eight hues cannot all be told apart pairwise,
# so the colours are assigned by where the curves run: the baselines that stay near LoFaR (ReRoPE, DCA, Jet-Long) get the colours
# farthest from the aqua (ink, blue, violet), no two curves that overlap share a confusable pair, and the solid line is the second
# cue for LoFaR.
METHOD_COLOR = {"lofar": OURS, "rerope": "#3d3d3a", "dca": "#2a78d6", "jl": "#6250d6", "se": "#e34948", "dpe": "#c98500", "yarn": "#d55181", "ntk": "#008300"}
OURS_NAME = "LoFaR"
OURS_LABEL = f"{OURS_NAME} (ours)"
RC = {"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
      "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": TEXT,
      "ytick.labelcolor": TEXT, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42}


def use():
    matplotlib.rcParams.update(RC)


def clean(ax, grid="both"):
    """No top and right spine, a light grid behind the marks."""
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
