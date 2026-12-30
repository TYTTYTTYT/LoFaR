"""LoFaR: exact RoPE in the near field (lag <= L_c); the far field keeps its slow planes only, pinned at lag L_c, the first n_sink
keys keep their fast planes at the true lag.  Far logits are sharpened around a per-row reference (pivot), optionally with the
count-model correction of bulk heads (Llama recipe).  Far rows are scored in a 64-dim compact layout.  The passes depend on values
computed on the way (reference, gate), so this method has its own runtime, lofar.engine.pin."""
import os

import torch

from lofar.methods.schemes import Scheme, cs_tables

FAR_DIM = 64


class LoFaR(Scheme):
    name, stored = "lofar", "ks"
    runtime = "pin"

    def __init__(self, L0, L_c, cf, logn_c, n_sink=128, pivot_ref="same", sink_ref="sink", sink_ref_k=5.0, sink_delta=None, sink_tau=0.5,
                 row_adapt=None, pivot_sel=None, neff_thr=100.0, n_ref=None, pivot_delta=0.0, delta_cap=None, far_lag=None, far_rand=None,
                 far_seed=0, logn_scope="far", sink_bias=None, sink_bias_heads=None, far_full=False, far_true=False, far_pin_all=False, static_heads=None):
        super().__init__(L0)
        assert 32 <= cf <= 64 or 96 <= cf <= 128 or (far_true and 0 < cf < 32), \
            f"the far keys hold planes from {cf} on in {FAR_DIM} elements: at most 32 planes, of the 64 planes of head dimension 128 or the 128 of head dimension 256 (Gemma 2: cf >= 96) (fewer dropped planes: far_true only)"
        self.L, self.cf, self.c, self.ns = L_c, cf, logn_c, n_sink
        self.pivot_ref, self.sink_ref, self.sink_ref_k = pivot_ref, sink_ref, sink_ref_k
        self.sink_delta, self.sink_tau, self.row_adapt = sink_delta, sink_tau, row_adapt
        self.pivot_sel, self.neff_thr = pivot_sel, neff_thr
        self.pivot_delta = pivot_delta       # nats: the pivot center sits this far below the reference, which lifts the far pass by (lam - 1) delta
        self.delta_cap = delta_cap           # rows: past this length the lift stays at its value there (delta shrinks as lam grows)
        self.n_ref = n_ref or (L0 - L_c)
        self.far_n0 = L0 - L_c
        # Analysis of the band division of labor, prefill only: the far content keys' slow bands at another lag
        # (far_lag: 0 = the query's own position, negative = ahead of it), or each far key at its own random lag in [L_c, far_rand)
        # (fixed per position, seed far_seed).  The sinks stay at L_c, so the calibration's reference is unchanged.
        self.far_lag, self.far_rand, self.far_seed = far_lag, far_rand, far_seed
        # Ablation of the calibration: logn_scope "all" scales every logit of the row by lambda (the recent field and the
        # sinks too: plain LogN, with pivot_ref "zero"); pivot_ref "zero" centres the far pass's scaling at 0 instead of the sink level.
        assert logn_scope in ("far", "all") and pivot_ref in ("same", "sink", "zero")
        self.logn_scope = logn_scope
        # Intervention of the head analysis: the sink pass of the query heads listed in the JSON file sink_bias_heads
        # ([[layer, head], ...]) gets sink_bias nats more mass in the merge with the recent and the far pass, i.e. every sink logit of
        # those heads + sink_bias; the calibration's reference (the sink level) is not touched.  None / 0: off.
        # Ablation: the far field keeps every band, i.e. its fast and mid bands at the true distance and its slow
        # bands at L_c, as the sinks do; the far pass then scores full-width keys.  The pivot calibration alone (no far statistics).
        self.far_full = bool(far_full)
        assert not self.far_full or (row_adapt is None and sink_ref != "auto" and sink_delta is None and far_lag is None and far_rand is None), \
            "far_full: the pivot calibration only"
        # Variant for a model whose own window covers the prompt (Llama-3.1 at 128k): nothing is pinned.  The far
        # field keeps its slow planes at the TRUE distance and drops the others, and the sinks are plain keys at the true distance:
        # the model's own RoPE with the fast and mid planes of the far content keys removed.  The pivot calibration alone.
        self.far_true = bool(far_true)
        # far_true with cf below 32 (only the high-frequency planes dropped, the mid ones kept): more than 32 planes do not
        # fit the compact far store, so the far pass reads full-width keys at their true positions with the dropped planes of its
        # query set to zero.
        self.far_wide = self.far_true and cf < 32
        assert not self.far_true or (not self.far_full and row_adapt is None and sink_ref != "auto" and sink_delta is None and far_lag is None
                                     and far_rand is None), "far_true: the pivot calibration only, and not with far_full"
        # Ablation (ReRoPE vs LoFaR): the far field keeps every band, ALL of them at the distance L_c (the fast and mid
        # bands too), i.e. ReRoPE's far field with LoFaR's sinks and calibration: full-width far keys stored un-rotated, a full-width far
        # query rotated to L_c on every plane.  The pivot calibration alone.
        self.far_pin_all = bool(far_pin_all)
        assert not self.far_pin_all or (not self.far_full and not self.far_true and row_adapt is None and sink_ref != "auto" and sink_delta is None
                                        and far_lag is None and far_rand is None), "far_pin_all: the pivot calibration only, not with far_full / far_true"
        # Design probe (needs DuoAttention gates and query / key means, so not a training-free method): in the heads of
        # the file static_heads (a torch file: per layer the selected query heads and the query / key means),
        # the recent field scores its fast and mid planes (j < cf) with the static term of the means, a bias of the distance alone.
        self.static_heads = static_heads
        self.sink_bias = float(sink_bias) if sink_bias else None
        self.sink_bias_heads = sink_bias_heads if self.sink_bias else None
        assert not self.sink_bias or sink_bias_heads, "sink_bias needs sink_bias_heads (a JSON file of [layer, head] pairs)"

    def tag(self):
        t = f"lc{self.L}f{self.cf}{'ff' if self.far_full else 'ft' if self.far_true else 'fp' if self.far_pin_all else 'fs0'}lognpx{self.c:g}"
        if self.sink_delta is not None:
            t += f"ss{self.sink_delta:g}"
        if self.sink_ref == "auto":
            t += f"rfa{self.sink_ref_k:g}"
        if self.row_adapt is not None:
            t += f"ra{self.row_adapt:g}"
        if self.pivot_sel == "neff":
            t += f"pn{self.neff_thr:g}"
        if self.pivot_ref == "sink":
            t += "ps"
        if self.pivot_ref == "zero":
            t += "pz"
        if self.logn_scope == "all":
            t += "la"
        if self.pivot_delta:
            t += f"pd{self.pivot_delta:g}"
            if self.delta_cap:
                t += f"c{self.delta_cap // 1024}k"
        if self.ns != 128:
            t += f"ns{self.ns}"
        if self.sink_tau != 0.5:
            t += f"tau{self.sink_tau:g}"
        if self.sink_ref != "auto" and self.sink_ref_k != 5.0:
            t += f"k{self.sink_ref_k:g}"
        if self.n_ref != self.far_n0:
            t += f"nr{self.n_ref:g}"
        if self.far_lag is not None:
            t += f"fl{self.far_lag:g}"
        if self.far_rand is not None:
            t += f"fr{self.far_rand:g}" + (f"s{self.far_seed}" if self.far_seed else "")
        if self.sink_bias:
            t += f"sb{self.sink_bias:g}" + os.path.splitext(os.path.basename(self.sink_bias_heads))[0]
        if self.static_heads:
            t += os.path.splitext(os.path.basename(self.static_heads))[0]
        return t

    def tables(self, Tp, Ta, inv):
        t = super().tables(Tp, Ta, inv)
        t["pin"] = cs_tables(float(self.L), inv)
        if self.far_lag is not None:                  # the far pass's query at far_lag instead of L_c
            t["pin_far"] = cs_tables(float(self.far_lag), inv)
        if self.far_rand is not None:                 # key n rotated by -(r_n - L_c): with the query at L_c it sits at lag r_n
            g = torch.Generator().manual_seed(self.far_seed)
            r = self.L + torch.floor(torch.rand(Ta, generator=g, dtype=torch.float64) * (self.far_rand - self.L))
            t["ks_rot"] = cs_tables(-(r - self.L).float().to(inv.device), inv)
        return t

    def decode_passes(self, m):
        """Key counts per pass at row m: near window, sinks reached by the far field, far content keys."""
        from lofar.methods.schemes import Pass
        L, ns = self.L, self.ns
        out = [Pass.block("near", "std", "std", max(0, m - L), m + 1)]
        sk = m - L
        if sk > 0:
            out.append(Pass.block("sink", "qf", "sink", 0, min(sk, ns)))
        if sk > ns:
            out.append(Pass.block("far", "q64", "ks", ns, sk))
        return out

    def identical_to_base(self, Tp, Ttotal):
        return Ttotal <= self.L + 1


RECIPES = {       # the paper's setting of each model: recent field L_c, first low-frequency plane cf, calibration strength logn_c, offset pivot_delta
    "olmo2-7b-instruct": dict(L_c=768, cf=32, logn_c=2.0, pivot_delta=-2.0),
    "llama3-8b-instruct": dict(L_c=1024, cf=32, logn_c=1.0, pivot_delta=2.0),
    "gemma2-9b-it": dict(L_c=4096, cf=100, logn_c=5.0),
    "jet-nemotron-4b": dict(L_c=8192, cf=37, logn_c=3.0),
    "qwen3-8b": dict(L_c=4096, cf=36, logn_c=2.0),
    "qwen3-235b-a22b": dict(L_c=4096, cf=35, logn_c=3.0),
}
