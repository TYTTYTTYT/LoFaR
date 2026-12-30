"""The settings of the paper's test runs: for every model, the method tag of each column of the long-context tables, and the run
spec that gives that tag.  The suite (lofar/eval/suite.py), HELMET (lofar/eval/helmet.py), the 4-needle tool (tools/niah_topup.py),
the cost measurement (bench/method_cost.py) and the table / figure generators (analysis/) all take a model's settings from here.

LoFaR and the tuned baselines (Self-Extend, DPE, Jet-Long, ReRoPE, DCA) hold the first place of the validation search of their model
(docs/TUNING.md); YaRN and NTK are set for the target length of 128k.  LoFaR's entries equal lofar.methods.lofar.RECIPES.

  python -m lofar.settings [--model M]      print every column's tag and options, and check that the options give back the tag
"""
import re

COLUMNS = ("lofar", "yarn", "ntk", "se", "dpe", "jl", "rerope", "dca")
NAMES = dict(lofar="LoFaR", yarn="YaRN", ntk="NTK-Dynamic", se="Self-Extend", dpe="DPE", jl="Jet-Long", rerope="ReRoPE", dca="DCA")
METHODS = dict(lofar="lofar", yarn="plain", ntk="ntk", se="selfextend", dpe="dpe", jl="jetlong", rerope="rerope", dca="dca")   # column -> method
PAPER = {
    "olmo2-7b-instruct": dict(lofar="lc768f32fs0lognpx2pd-2", yarn="yarn32", ntk="ntk32", se="se1024g64", dpe="dpew1024k0s2-8-2-8-32-32-16-4",
                              jl="jl2048", rerope="rerope512ln4096", dca="dca3072l2048mc128k"),
    "llama3-8b-instruct": dict(lofar="lc1024f32fs0lognpx1pd2", yarn="yarn16", ntk="ntk16", se="se1024g32", dpe="dpew1024k48s2-8-2-8-32-32-16-4",
                               jl="jl2048", rerope="rerope2048", dca="dca6144l1024mc128k"),
    "gemma2-9b-it": dict(lofar="lc4096f100fs0lognpx5", yarn="yarn16", ntk="ntk16", se="se1024g32",
                         dpe="dpew1024k0s2-8-2-8-32-32-16-4g0-16-32-48-64-80-96-112-128", jl="jl2048", rerope="rerope4096ln4096",
                         dca="dca6144l256mc128k"),
    "jet-nemotron-4b": dict(lofar="lc8192f37fs0lognpx3", yarn="yarn4", ntk="ntk4", se="se256g4", dpe="dpew2048k0s1-64-4-8-8-8-16-16", jl="jl1024",
                            rerope="rerope8192ln2048", dca="dca24576l128mc128k"),
    "qwen3-8b": dict(lofar="lc4096f36fs0lognpx2", yarn="yarn4", ntk="ntk4", se="se1024g8", dpe="dpew2048k0s2-64-4-8-8-8-4-16", jl="jl2048",
                     rerope="rerope8192ln8192", dca="dca24576l2048nm"),
    "qwen3-235b-a22b": dict(lofar="lc4096f35fs0lognpx3", yarn="yarn4", ntk="ntk4", se="se1024g8", dpe="dpew2048k0s2-64-4-8-8-8-4-16", jl="jl512",
                            rerope="rerope4096ln16384", dca="dca24576l2048nm"),
}
MODELS = tuple(PAPER)


def spec_of(model, tag):
    """The run spec {model, method, yarn, options} whose method tag is `tag`.  A LoFaR recipe is complete: every option that the tag
    does not show is given at its default, so that nothing of the model's own recipe is merged in."""
    s = dict(model=model, yarn=0.0, options={})
    if m := re.fullmatch(r"lc(\d+)f(\d+)fs0lognpx([\d.]+)(?:pd(-?[\d.]+))?", tag):
        r = dict(L_c=int(m[1]), cf=int(m[2]), logn_c=float(m[3]), pivot_delta=float(m[4] or 0), sink_delta=None, sink_ref="sink", sink_ref_k=5.0,
                 row_adapt=None, pivot_sel=None, pivot_ref="same")
        return {**s, "method": "lofar", "options": dict(recipe=r)}
    if m := re.fullmatch(r"yarn([\d.]+)", tag):
        return {**s, "method": "plain", "yarn": float(m[1])}
    if m := re.fullmatch(r"ntk([\d.]+)", tag):
        return {**s, "method": "ntk", "options": dict(ntk_factor=float(m[1]))}
    if m := re.fullmatch(r"se(\d+)g(\d+)", tag):
        return {**s, "method": "selfextend", "options": dict(sw=int(m[1]), sg=int(m[2]))}
    if m := re.fullmatch(r"jl(\d+)", tag):
        return {**s, "method": "jetlong", "options": dict(sw=int(m[1]))}
    if m := re.fullmatch(r"rerope(\d+)(?:ln(\d+))?", tag):
        return {**s, "method": "rerope", "options": dict(sw=int(m[1]), rerope_logn=int(m[2] or 0))}
    if m := re.fullmatch(r"dca(\d+)l(\d+)(nm)?(?:mc(\d+)k)?", tag):
        o = dict(dca_local=int(m[2]), dca_mscale=0 if m[3] else 1)
        if m[4]:
            o["dca_mscale_cap"] = int(m[4]) * 1024
        return {**s, "method": "dca", "options": o}
    if m := re.fullmatch(r"dpew(\d+)k(\d+)s([\d-]+?)(?:g([\d-]+))?", tag):
        o = dict(sw=int(m[1]), dpe_topk=int(m[2]), dpe_scales=m[3].replace("-", ","))
        if m[4]:
            o["dpe_groups"] = m[4].replace("-", ",")
        return {**s, "method": "dpe", "options": o}
    raise ValueError(f"no rule for tag {tag}")


def spec(model, column):
    """The run spec of a column of the paper's tables for a model."""
    if model not in PAPER or column not in PAPER[model]:
        raise KeyError(f"no paper setting for {model} / {column} (models: {', '.join(PAPER)}; columns: {', '.join(COLUMNS)})")
    return spec_of(model, PAPER[model][column])


def check(models=MODELS, log=print):
    """Every (model, column): the options must give back the tag.  Needs the models' config files, no GPU.  -> number of failures."""
    from lofar.eval.run import method_tag
    bad = 0
    for model in models:
        for col in COLUMNS:
            tag = PAPER[model][col]
            s = spec_of(model, tag)
            try:
                got = method_tag(s)
            except Exception as e:                      # noqa: BLE001
                got = f"ERROR {type(e).__name__}: {e}"
            bad += got != tag
            log(f"{'ok ' if got == tag else 'BAD'} {model:20s} {NAMES[col]:12s} {tag:58s} " + (f"{s['method']} yarn={s['yarn']:g} {s['options']}" if got == tag else f"-> {got}"))
    return bad


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS)
    a = ap.parse_args()
    sys.exit(1 if check([a.model] if a.model else MODELS) else 0)
