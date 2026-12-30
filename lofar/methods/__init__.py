"""Position schemes: pure definitions, no GPU required.  build(name, arch, train, **options) returns a scheme."""
from lofar.methods.schemes import (DCA, DPE, DPE_RELEASED, JetLong, NTKDynamic, Pass, Plain, ReRoPE, Ring, Scheme, SelfExtend, GraphPass,  # noqa: F401
                                     cs_tables)


def build(name, eng, opts):
    """The scheme `name` for an engine, from resolved option values (a namespace with sw, sg, dpe_*, dca_*, ntk_*, rerope_logn)."""
    a = eng.a
    L0 = eng.entry.train
    if a.nope and name != "plain":                # Olmo Hybrid after its long-context stage: no RoPE, nothing for a position scheme to change
        raise ValueError(f"{eng.name}: the attention layers carry no position; only the plain method applies")
    if name == "lofar":
        from lofar.methods.lofar import RECIPES, LoFaR
        m = LoFaR(L0, **{**RECIPES.get(eng.name, {}), **(getattr(opts, "recipe", None) or {})})
        P = a.d // 2
        if not (P - 32 <= m.cf <= P or (m.far_true and 0 < m.cf < 32)):
            raise ValueError(f"{eng.name}: cf {m.cf} outside [{P - 32}, {P}], the 32 slowest of the {P} planes of head dimension {a.d}")
        if a.sliding and eng.yarn:
            raise NotImplementedError(f"{eng.name}: LoFaR's sliding layers use the method's tables; with YaRN they would not keep the raw frequencies")
        return m
    if name == "plain":
        return Plain(L0, eng.scaling, native=not eng.yarn, factor=eng.yarn)
    if name == "rerope":
        return ReRoPE(L0, opts.sw, getattr(opts, "rerope_logn", 0), getattr(opts, "rerope_fdrop", 0))
    if name == "selfextend":
        return SelfExtend(L0, opts.sw, opts.sg)
    if name == "dpe":
        return DPE(L0, opts.sw, [int(x) for x in str(opts.dpe_scales).split(",")], [int(x) for x in str(opts.dpe_groups).split(",")],
                   int(opts.dpe_topk), opts.dpe_dims, a.layers, a.H, a.Hk, a.d)
    if name == "dca":
        return DCA(L0, opts.dca_local, bool(int(opts.dca_mscale)), int(getattr(opts, "dca_mscale_cap", 0) or 0))
    if name == "ntk":
        if a.rope_type != "default":
            raise ValueError(f"{eng.name}: NTK recomputes the frequencies from the base and would drop the model's {a.rope_type} scaling")
        return NTKDynamic(L0, opts.ntk_factor, a.theta, a.d, static=getattr(opts, "ntk_static", False))
    if name == "jetlong":
        return JetLong(L0, opts.sw)
    raise ValueError(name)
