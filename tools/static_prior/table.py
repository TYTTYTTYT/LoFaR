"""The table of Section 3.4: perplexity of the unmodified models, of the fitted distance profile and of the closed-form one, by
the share of heads replaced.

  python tools/static_prior/table.py           reads $LOFAR_OUT/static_prior/ppl_<model>.json, writes $LOFAR_TABLES/saf_main.tex
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lofar.paths import OUTPUTS  # noqa: E402

MODELS = [("qwen3-8b", "Qwen3-8B"), ("llama3-8b-instruct", "Llama-3-8B")]
ROWS = [("fitted", r"Fitted $\rho$"), ("closed", r"Closed-form $\rho$")]
RATES = (0.01, 0.02, 0.05, 0.1)


def ppl(x):
    """One decimal below 100, whole numbers below 1000, thousands above: the format of the paper's tables."""
    return "--" if x is None else (f"{x:.1f}" if x < 100 else (f"{x:.0f}" if x < 1000 else f"{x / 1000:.1f}k"))


def main():
    root = os.path.join(OUTPUTS, "static_prior")
    d = {}
    for m, _ in MODELS:
        f = os.path.join(root, f"ppl_{m}.json")
        if not os.path.exists(f):
            print(f"missing {f}: run tools/static_prior/static_prior.py ppl --model {m}", file=sys.stderr)
            return 1
        d[m] = json.load(open(f))
    out = [r"\begin{tabular}{@{}l rrrr rrrr@{}}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{n}}}" for _, n in MODELS) + r" \\",
           r"\cmidrule(lr){2-5} \cmidrule(l){6-9}",
           "Heads replaced & " + " & ".join(rf"{r * 100:g}\%" for _ in MODELS for r in RATES) + r" \\", r"\midrule",
           "Unmodified & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{ppl(d[m]['none']['ppl'])}}}" for m, _ in MODELS) + r" \\"]
    for c, lab in ROWS:
        out.append(f"{lab} & " + " & ".join(ppl(d[m].get(f"{c}@{r:g}", {}).get("ppl")) for m, _ in MODELS for r in RATES)
                   + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    tables = os.environ.get("LOFAR_TABLES", os.path.join(OUTPUTS, "tables"))
    os.makedirs(tables, exist_ok=True)
    open(os.path.join(tables, "saf_main.tex"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
