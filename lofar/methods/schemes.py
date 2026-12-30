"""Position schemes: what each method is, independent of how it is executed.

A scheme is an ordered list of PASSES.  A pass is a key set per query row (a lag band lo <= m - n <= hi, or an absolute key block
[kb, ke)), a q-side rotation table and a k-side key layout; every pass is one attention call and the passes of a row form one
softmax (log-sum-exp merge).  Each method's relative position r_j(m, n[, h]) factorizes on each key set as p_q(m, j, h) -
p_k(n, j, h), so the attention scores are the method's scores exactly.

Tables are {name: (cos, sin)} float32 half tables: (T, P) per position or (P,) for a constant position, P = d / 2 planes.
graph_plan() maps every decode pass to static buffers: a pass whose keys start at row 0 reads the store through a key count, a
pass whose window moves reads a Ring (rows at slot n mod period).  identical_to_base() says when a generation stays inside the
region where the method is the model itself, so that the native result stands for it.
"""
import math
import os

import torch

from lofar.paths import DPE

SCHEMES = ("rerope", "selfextend", "dpe", "dca", "ntk", "jetlong")
DPE_DIMS_DIR = DPE                                # DPE's released masks, downloaded by python -m lofar.data prepare
DPE_DIMS_LLAMA3 = os.path.join(DPE_DIMS_DIR, "llama3-8b-Instruct", "qk_2_norm_selected_dim.pt")
DPE_DIMS_LLAMA31 = os.path.join(DPE_DIMS_DIR, "llama3.1-8b-Instruct", "qk_2_norm_selected_dim.pt")
DPE_SCALES_PAPER = "2,8,2,8,32,32,16,4"          # DPE App. D.1 rank-1 lengths -> floor(131072 / E); yaml: 2,8,2,8,32,32,32,4
DPE_SCALES_LLAMA31 = "2,32,32,2,2,2,2,1"         # dpe_config.yaml "Meta-Llama-3.1-8B-Instruct"
DPE_SCALES_QWEN25 = "2,16,8,8,32,8,2,4"          # dpe_config.yaml "Qwen2.5-7B-Instruct": the stand-in for Qwen3-8B (no released list)
DPE_RELEASED = {"llama3-8b-instruct": (DPE_DIMS_LLAMA3, DPE_SCALES_PAPER),       # models with a released key-dimension mask: (mask, scale list)
                "llama3.1-8b-instruct": (DPE_DIMS_LLAMA31, DPE_SCALES_LLAMA31)}
DPE_GROUPS = "0,8,16,24,32,40,48,56,64"


# ---- tables -----------------------------------------------------------------------------------------------------------
def cs_tables(pos, inv, mult=1.0):
    """cos / sin of positions `pos` ((T,) float32, or a float scalar) on the planes inv (P,): (T, P) or (P,).  Same float32
    arithmetic as the reference tables (pos[:, None] * inv[None])."""
    if not torch.is_tensor(pos):
        f = torch.full((inv.shape[0],), float(pos), device=inv.device) * inv
    elif pos.dim() == 1:
        f = pos[:, None].float() * inv[None]
    else:                                                     # (T, P): a position per plane
        f = pos.float() * inv[None]
    return f.cos() * mult, f.sin() * mult


class Pass:
    """One FA3 call: a key set per row, a q-side table and a k-side key layout.
    kind "band": keys with lo <= m - n <= hi (hi None = unbounded), rows [r0, r1) given at call time;
    kind "block": keys [kb, ke), causal (rows r see keys <= r, bottom-right aligned) or not (every key).
    q: table name ((T, d) rows m or (d,) constant); k: key-layout name; per_head: the layout / q-table are selected per
    query head through the layer's plane mask (DPE far pass)."""
    __slots__ = ("name", "kind", "lo", "hi", "kb", "ke", "causal", "q", "k", "per_head")

    def __init__(self, name, kind, q, k, lo=0, hi=None, kb=0, ke=0, causal=False, per_head=False):
        self.name, self.kind, self.q, self.k, self.per_head = name, kind, q, k, per_head
        self.lo, self.hi, self.kb, self.ke, self.causal = lo, hi, kb, ke, causal

    @classmethod
    def band(cls, name, q, k, lo, hi=None, per_head=False):
        return cls(name, "band", q, k, lo=lo, hi=hi, per_head=per_head)

    @classmethod
    def block(cls, name, q, k, kb, ke, causal=False, per_head=False):
        return cls(name, "block", q, k, kb=kb, ke=ke, causal=causal, per_head=per_head)

    def fa3_range(self, r0, r1):
        """(kb, ke, left, causal) of the FA3 call for rows [r0, r1): keys K[kb:ke], sliding window `left` (-1 = none).
        Band: ke = r1 - lo, kb = max(0, r0 - hi), causal, window hi - lo (row r then sees r - hi <= n <= r - lo); a window
        that covers every key of the slice is dropped (FA3 does the same: bit-identical to the plain causal call)."""
        if self.kind == "band":
            ke = r1 - self.lo
            kb = 0 if self.hi is None else max(0, r0 - self.hi)
            left = -1 if self.hi is None else self.hi - self.lo
            if left >= 0 and left >= (ke - kb) - 1:
                left = -1
            return kb, ke, left, True
        return self.kb, self.ke, -1, self.causal

    def has_key(self, r0, r1, kb, dev):
        """(c, 1) bool, rows with at least one key in the call (band rows with r - lo < kb have none: FA3 gives o = 0,
        lse = -inf / NaN); None = every row."""
        if self.kind == "band":
            return (torch.arange(r0, r1, device=dev) - self.lo >= kb)[:, None]
        return None

    def __repr__(self):
        rng = f"lag {self.lo}..{'inf' if self.hi is None else self.hi}" if self.kind == "band" else f"keys [{self.kb}, {self.ke}){' causal' if self.causal else ''}"
        return f"{self.name}({rng}, q={self.q}, k={self.k}{', per-head' if self.per_head else ''})"


class Ring:
    """Static key block of the decode graph: rows n at slot n mod period, in key layout `layout`.  write: the decode step
    stores its new key here (False: filled from another ring by graph_roll).  fill(T): rows [a, b) that the block needs
    when decoding continues at row T (default: the last `period` rows, a superset of what a key count can reach)."""
    __slots__ = ("name", "period", "layout", "write", "fill")

    def __init__(self, name, period, layout, write=True, fill=None):
        self.name, self.period, self.layout, self.write, self.fill = name, period, layout, write, fill

    def fill_rows(self, T):
        return self.fill(T) if self.fill else (max(0, T - self.period), T)


class GraphPass:
    """A decode pass on static buffers: same name as in decode_passes(), q-side table `q`, and `seg`: a ring name, or
    "store" for the whole-sequence buffer (keys from row 0).  per_head: the far pass of DPE, layout `k` selected per query
    head and kept in its own buffers."""
    __slots__ = ("name", "q", "seg", "per_head", "k")

    def __init__(self, name, q, seg, per_head=False, k=None):
        self.name, self.q, self.seg, self.per_head, self.k = name, q, seg, per_head, k


# ---- schemes ------------------------------------------------------------------------------------------------------------
class Scheme:
    name = ""
    stored = "std"              # key layout kept in the cache
    dynamic = False             # NTK-Dynamic: the std rotation of a decoded row depends on the row (inv'(m + 1))

    def __init__(self, L0):
        self.L0 = L0            # pre-training length

    def tag(self):
        raise NotImplementedError

    def describe(self):
        return self.tag()

    def inv_freq(self, inv, L):
        """Plane frequencies for a prompt of length L (NTK overrides)."""
        return inv

    def tables(self, Tp, Ta, inv):
        """{name: (cos, sin)} for a prompt of Tp tokens and Ta allocated rows (prompt + generation)."""
        return {"std": cs_tables(torch.arange(Ta, device=inv.device, dtype=torch.float32), inv)}

    def buffers(self):
        """Key layouts materialized in the prefill (from the un-rotated keys); must contain `stored`."""
        return ["std"]

    def row_groups(self, q0, q1):
        """[(r0, r1, [Pass])] covering [q0, q1): the row groups that share one pass list."""
        return [(q0, q1, self.prefill_passes(q0, q1))]

    def prefill_passes(self, r0, r1):
        raise NotImplementedError

    def decode_passes(self, m):
        """Passes of the decoded row m (absolute key blocks, every key visible)."""
        raise NotImplementedError

    def per_head(self, li):
        """(H, P) bool plane mask of layer li for per-head passes (True: the pass's table; False: std), or None."""
        return None

    def per_head_passes(self):
        """The per-head passes (their key layouts are built per query-head slot in the prefill)."""
        return []

    def prescale_pos(self, pos):
        """(B,) float32 multiplier of the un-rotated query of the rows at positions pos (ReRoPE log-n), or None; also inside a CUDA graph.
        The qkv kernel applies it after the QK norm and before the rotation."""
        return None

    # ---- static decode and reuse --------------------------------------------------------------------------------------
    def graph_plan(self):
        """([Ring], [GraphPass]) covering decode_passes(): same pass names, keys [kb, ke) reachable as the first ke - kb
        rows of the store (kb = 0) or the rows of the ring."""
        raise NotImplementedError

    def graph_roll(self, m):
        """[(source ring, target ring)] to copy before decoding row m (DCA at a chunk boundary)."""
        return []

    def decode_tables(self, tab, Tp, Ta, inv0):
        """Tables the decode rows read; differs from the prefill tables only for NTK-Dynamic (angle by row)."""
        return tab

    def table_key(self, Tp):
        """Hashable: prompts with equal keys have equal tables and can share a batch."""
        return None

    def identical_to_base(self, Tp, Ttotal):
        """True when a generation with prompt length Tp and Ttotal rows in all has the attention of the model itself on
        every row (position identity of the passes).  Default: never."""
        return False


class Plain(Scheme):
    """The model's own attention as a scheme, one causal pass over every key: the native model and zero-shot YaRN (the
    model's rotary module then holds the YaRN frequencies and attention scaling)."""
    name, stored = "plain", "std"

    def __init__(self, L0, scaling=1.0, native=True, factor=0.0):
        super().__init__(L0)
        self.scaling, self.native, self.factor = float(scaling), native, factor

    def tag(self):
        return "plain" if self.native else f"yarn{self.factor:g}"

    def tables(self, Tp, Ta, inv):
        return {"std": cs_tables(torch.arange(Ta, device=inv.device, dtype=torch.float32), inv, self.scaling)}

    def prefill_passes(self, r0, r1):
        return [Pass.block("all", "std", "std", 0, r1, causal=True)]

    def decode_passes(self, m):
        return [Pass.block("all", "std", "std", 0, m + 1)]

    def graph_plan(self):
        return [], [GraphPass("all", "std", "store")]

    def identical_to_base(self, Tp, Ttotal):
        return self.native


class ReRoPE(Scheme):
    """r(m, n) = m - n for lag < w, else w on every plane [rerope_patch.py].  NEAR = band(0, w-1) std / std;
    FAR = band(w, inf) with q at the constant position w and k un-rotated (position 0).  Optional log-n: the query of
    row m scaled by max(1, ln(m + 1) / ln L0) before the rotations (hard-coded in the official file with L0 = 4096)."""
    name, stored = "rerope", "unrot"

    def __init__(self, L0, w, logn=0, fdrop=0):
        super().__init__(L0)
        if logn and logn <= 1:
            raise ValueError(f"rerope_logn = {logn}: it is the length L of ln(m + 1) / ln L (the official file: 4096), not a switch; 0 turns it off")
        self.w, self.logn = w, logn
        # Ablation (ReRoPE vs LoFaR): the far pass drops the planes j < fdrop (the fast and mid bands; LoFaR's cf):
        # its constant query table "w" is zero there, so those planes add nothing to a far score.  0: the official ReRoPE.
        self.fdrop = int(fdrop or 0)

    def tag(self):
        return f"rerope{self.w}" + (f"ln{self.logn}" if self.logn else "") + (f"fd{self.fdrop}" if self.fdrop else "")

    def describe(self):
        return (f"ReRoPE window {self.w} (lag clipped at {self.w} on every plane), log-n {'off' if not self.logn else f'ln(m+1)/ln {self.logn}'}"
                + (f"; far pass without planes 0..{self.fdrop - 1}" if self.fdrop else ""))

    def tables(self, Tp, Ta, inv):
        t = super().tables(Tp, Ta, inv)
        c, s = cs_tables(self.w, inv)
        if self.fdrop:                                   # the far query is zero on the dropped planes
            c, s = c.clone(), s.clone()
            c[:self.fdrop] = 0.0
            s[:self.fdrop] = 0.0
        t["w"] = (c, s)
        return t

    def buffers(self):
        return ["std", "unrot"]

    def prefill_passes(self, r0, r1):
        return [Pass.band("near", "std", "std", 0, self.w - 1), Pass.band("far", "w", "unrot", self.w)]

    def decode_passes(self, m):
        w = self.w
        p = [Pass.block("near", "std", "std", max(0, m - w + 1), m + 1)]
        if m >= w:
            p.append(Pass.block("far", "w", "unrot", 0, m - w + 1))
        return p

    def prescale_pos(self, pos):
        if not self.logn:
            return None
        return ((pos.float() + 1.0).log() / math.log(self.logn)).clamp(min=1.0)

    def graph_plan(self):
        return [Ring("near", self.w, "std")], [GraphPass("near", "std", "near"), GraphPass("far", "w", "store")]

    def identical_to_base(self, Tp, Ttotal):
        return Ttotal <= self.w and not (self.logn and Ttotal > self.logn)


class SelfExtend(Scheme):
    """r = m - n for lag <= w - 1, else floor(m/G) - floor(n/G) + w - w/G [self_extend_patch/Llama.py].  Stored layout
    K_grp = R(k, floor(n/G)); the near window is re-rotated by n - floor(n/G) at decode.  Offset: the reference's prefill
    (flash l.297 and eager l.134) adds the float w - w/G, its decode path (l.270) the integer w - w//G; they coincide when
    G | w, otherwise the decode uses the integer offset like the reference (table se_qd)."""
    name, stored = "selfextend", "se_k"

    def __init__(self, L0, w, G):
        super().__init__(L0)
        self.w, self.G = w, G
        self.off_p, self.off_d = w - w / G, w - w // G          # prefill / decode offsets of the grouped query position

    def tag(self):
        return f"se{self.w}g{self.G}"

    def describe(self):
        return (f"Self-Extend neighbour window {self.w}, group size {self.G} (grouped relative position floor(m/G) - floor(n/G) + {self.off_p:g}"
                + (f"; decode offset {self.off_d}, the reference's integer form)" if self.off_d != self.off_p else ")"))

    def tables(self, Tp, Ta, inv):
        t = super().tables(Tp, Ta, inv)
        n = torch.arange(Ta, device=inv.device, dtype=torch.float32)
        grp = torch.div(n, self.G, rounding_mode="floor")
        t["se_q"] = cs_tables(grp + self.off_p, inv)
        t["se_qd"] = t["se_q"] if self.off_d == self.off_p else cs_tables(grp + self.off_d, inv)
        t["se_k"] = cs_tables(grp, inv)
        return t

    def buffers(self):
        return ["std", "se_k"]

    def prefill_passes(self, r0, r1):
        return [Pass.band("near", "std", "std", 0, self.w - 1), Pass.band("far", "se_q", "se_k", self.w)]

    def decode_passes(self, m):
        w = self.w
        p = [Pass.block("near", "std", "std", max(0, m - w + 1), m + 1)]
        if m >= w:
            p.append(Pass.block("far", "se_qd", "se_k", 0, m - w + 1))
        return p

    def graph_plan(self):
        return [Ring("near", self.w, "std")], [GraphPass("near", "std", "near"), GraphPass("far", "se_qd", "store")]

    def identical_to_base(self, Tp, Ttotal):
        return Ttotal <= self.w


class JetLong(Scheme):
    """Jet-Long [Tang, Wang, Gu, Han, Cai 2026, arXiv 2607.07740]: r = m - n for lag <= w (the local window keeps exact
    RoPE), else floor(m/G) - floor(n/G) with no offset, G = max(1, ceil(L / L0)) from the CURRENT length L (a fresh prefill
    takes the prompt length).  Here G is fixed by the prompt length for the whole generation: the paper's retained-cache
    decoding differs from this only when the generation crosses a multiple of L0 (its Appendix E finds no measurable
    effect).  Stored layout K_grp = R(k, floor(n/G)); the local window is re-rotated by n - floor(n/G) at decode.  For
    L <= L0, G = 1 and both passes carry the standard rotation: the base model (the near pass alone when L <= w)."""
    name, stored = "jetlong", "jl_k"

    def __init__(self, L0, w):
        super().__init__(L0)
        self.w, self.G = w, 1

    def tag(self):
        return f"jl{self.w}"

    def describe(self):
        return f"Jet-Long local window {self.w} (lag <= {self.w} exact RoPE), remote positions floor(x/G), G = ceil(L/L0) from the prompt length (held during the generation)"

    def tables(self, Tp, Ta, inv):
        self.G = max(1, -(-int(Tp) // self.L0))
        t = super().tables(Tp, Ta, inv)
        n = torch.arange(Ta, device=inv.device, dtype=torch.float32)
        grp = torch.div(n, self.G, rounding_mode="floor")
        t["jl_k"] = cs_tables(grp, inv)
        return t

    def buffers(self):
        return ["std", "jl_k"]

    def prefill_passes(self, r0, r1):
        return [Pass.band("near", "std", "std", 0, self.w), Pass.band("far", "jl_k", "jl_k", self.w + 1)]

    def decode_passes(self, m):
        w = self.w
        p = [Pass.block("near", "std", "std", max(0, m - w), m + 1)]
        if m > w:
            p.append(Pass.block("far", "jl_k", "jl_k", 0, m - w))
        return p

    def graph_plan(self):
        return [Ring("near", self.w + 1, "std")], [GraphPass("near", "std", "near"), GraphPass("far", "jl_k", "store")]

    def table_key(self, Tp):
        return max(1, -(-int(Tp) // self.L0))

    def identical_to_base(self, Tp, Ttotal):
        return Tp <= self.L0 or Ttotal <= self.w + 1              # G = 1 (held during the generation), or no remote key


class DPE(Scheme):
    """r_j(m, n, h) = m - n for lag <= w - 1; else, on the key planes M[l, h, j] of the head, floor(m/s_g) - floor(n/s_g)
    + w - w/s_g with the scale s_g of the plane's group, and the raw lag on the other planes [dpe_for_llama.py].
    Stored layout: the standard rotation (the near pass reads it as is); the far pass needs per-query-head keys (the mask
    differs inside a KV group), realized as slot calls (q heads r, r+rep, ... against keys rotated with their masks) by the
    engine: in the prefill from the un-rotated keys, at decode from the stored keys by the residual rotation
    floor(n/s_g) - n on the masked planes (one rope over the far rows per step; the reference re-rotates its whole
    un-rotated cache from scratch every step).  The reference's prefill offset is the float w - w/s, its decode offset the
    integer w - w//s (dpe_for_llama.py l.329 vs l.285): w must be a multiple of every scale so that they agree."""
    name, stored = "dpe", "std"

    def __init__(self, L0, w, scales, groups, topk, dims_path, nL, H, Hk, d):
        super().__init__(L0)
        self.w, self.scales, self.groups, self.topk, self.dims_path = w, list(scales), list(groups), topk, dims_path
        self.nL, self.H, self.Hk, self.d = nL, H, Hk, d
        assert len(self.scales) == len(self.groups) - 1 and self.groups[0] == 0 and self.groups[-1] == d // 2, (self.scales, self.groups)
        for s in self.scales:
            assert s >= 1 and (w / s) == (w // s), f"w = {w} must be a multiple of every scale (reference prefill w - w/s vs decode w - w//s)"
        self.plane_scale = torch.empty(d // 2, dtype=torch.float32)        # s_g(j)
        for g, (a, b) in enumerate(zip(self.groups[:-1], self.groups[1:])):
            self.plane_scale[a:b] = float(self.scales[g])
        self.mask = self.load_mask() if topk else torch.ones(nL, H, d // 2, dtype=torch.bool)

    def load_mask(self):
        """dimension_selection(topk, path) of the reference, on the CPU: top-k planes of the mean q/k 2-norm product per
        (layer, head), as a (L, H, d) bool mask (both halves of a plane)."""
        if not self.dims_path or not os.path.exists(self.dims_path):
            raise SystemExit(f"--dpe-dims: key-dimension tensor not found ({self.dims_path}); required for --dpe-topk > 0 (released masks: "
                             f"{', '.join(DPE_RELEASED)}; other models: recompute it, or --dpe-topk 0)")
        sel = torch.load(self.dims_path, map_location="cpu").float()
        idx = torch.topk(sel.mean(dim=0).mean(dim=0), dim=-1, k=self.topk)[1]      # (L, H, topk)
        L, H, K = idx.shape
        if (L, H) != (self.nL, self.H):
            raise SystemExit(f"--dpe-dims: mask for {L} layers x {H} heads, model has {self.nL} x {self.H}")
        half = torch.zeros(L, H, self.d // 2, dtype=torch.bool)
        half[torch.arange(L).view(L, 1, 1).expand(L, H, K), torch.arange(H).view(1, H, 1).expand(L, H, K), idx] = True
        return half

    def tag(self):
        t = f"dpew{self.w}k{self.topk}s" + "-".join(str(s) for s in self.scales)
        if ",".join(map(str, self.groups)) != DPE_GROUPS:
            t += "g" + "-".join(map(str, self.groups))
        if self.topk and self.dims_path not in [p for p, _ in DPE_RELEASED.values()]:
            t += "m" + os.path.basename(os.path.dirname(self.dims_path))
        return t

    def describe(self):
        return (f"DPE window {self.w}, groups {self.groups}, scales {self.scales}, top-{self.topk} key planes per (layer, head)"
                + (f" from {os.path.basename(os.path.dirname(self.dims_path))}" if self.topk else " (all planes scaled)")
                + f"; plane-mask agreement inside KV groups {self.group_agreement():.1%}")

    def group_agreement(self):
        rep = self.H // self.Hk
        m = self.mask.view(self.nL, self.Hk, rep, -1)
        return (m == m[:, :, :1]).all(2).float().mean().item()

    def wavelengths(self, inv):
        """Per group: (shortest, longest) wavelength in tokens."""
        wl = 2 * math.pi / inv.float().cpu()
        return [(wl[a:b].min().item(), wl[a:b].max().item()) for a, b in zip(self.groups[:-1], self.groups[1:])]

    def tables(self, Tp, Ta, inv):
        t = super().tables(Tp, Ta, inv)
        n = torch.arange(Ta, device=inv.device, dtype=torch.float32)
        s = self.plane_scale.to(inv.device)
        grp = torch.div(n[:, None], s[None], rounding_mode="floor")                 # (T, d/2) floor(n / s_g(j))
        t["dpe_q"] = cs_tables(grp + (self.w - self.w / s)[None], inv)
        t["dpe_k"] = cs_tables(grp, inv)
        return t

    def buffers(self):
        return ["std"]

    def per_head(self, li):
        return self.mask[li]

    def per_head_passes(self):
        return [self.prefill_passes(0, 1)[1]]

    def prefill_passes(self, r0, r1):
        return [Pass.band("near", "std", "std", 0, self.w - 1), Pass.band("far", "dpe_q", "dpe_k", self.w, per_head=True)]

    def decode_passes(self, m):
        w = self.w
        p = [Pass.block("near", "std", "std", max(0, m - w + 1), m + 1)]
        if m >= w:
            p.append(Pass.block("far", "dpe_q", "dpe_k", 0, m - w + 1, per_head=True))
        return p

    def graph_plan(self):
        return [Ring("near", self.w, "std")], [GraphPass("near", "std", "near"), GraphPass("far", "dpe_q", "store", per_head=True, k="dpe_k")]

    def identical_to_base(self, Tp, Ttotal):
        return Ttotal <= self.w


class DCA(Scheme):
    """ChunkLlama [chunkllama_attn_replace.py]: chunk_size c = 3 L0 // 4, local window l, chunk_len cl = c - l; keys at
    n mod cl (stored, once); query position: intra-chunk m mod cl, successor chunk min(m mod cl + cl, c), earlier chunks
    the constant qc[cl - 1] = min(2 cl - 1, c) (= c).  Temperature: every table x mscale = 1 + 0.05 ln(T / L0) for T > L0
    (both q and k, so logits x mscale^2), from the length of every prompt.  (The reference rebuilds its rotary cache only when
    a prompt is longer than every earlier one in the process, chunkllama_attn_replace.py l.70-73, so inside one official run
    later, shorter prompts are scored with the mscale of the longest prompt so far.)"""
    name, stored = "dca", "dca_k"

    def __init__(self, L0, local, mscale=True, cap=0):
        super().__init__(L0)
        self.cap = int(cap or 0)                    # > 0: the temperature uses min(T, cap), i.e. it is calibrated for `cap` tokens and frozen beyond
        self.c = 3 * L0 // 4
        self.l = local
        self.cl = self.c - self.l
        self.c_inter = min(2 * self.cl - 1, self.c)
        self.use_mscale = bool(mscale)
        self.ms = 1.0

    def tag(self):
        return f"dca{self.c}l{self.l}" + ("" if self.use_mscale else "nm") + (f"mc{self.cap // 1024}k" if self.cap and self.use_mscale else "")

    def describe(self):
        return (f"DCA chunk_size {self.c}, local {self.l}, chunk_len {self.cl}, inter position {self.c_inter}, mscale {'on' if self.use_mscale else 'off'}"
                + (f" (length capped at {self.cap})" if self.cap and self.use_mscale else ""))

    def mscale(self, T):
        T = min(T, self.cap) if self.cap else T
        return (1.0 + 0.05 * math.log(T / self.L0)) if (self.use_mscale and T > self.L0) else 1.0

    def tables(self, Tp, Ta, inv):
        self.ms = ms = self.mscale(Tp)
        t = super().tables(Tp, Ta, inv)
        n = torch.arange(Ta, device=inv.device, dtype=torch.float32)
        r = torch.remainder(n, self.cl)
        t["dca_k"] = cs_tables(r, inv, ms)
        t["dca_qi"] = cs_tables(r, inv, ms)
        t["dca_qs"] = cs_tables(torch.clamp(r + self.cl, max=self.c), inv, ms)
        t["dca_c"] = cs_tables(float(self.c_inter), inv, ms)
        return t

    def buffers(self):
        return ["dca_k"]

    def chunk_passes(self, C, r1):
        p = [Pass.block("intra", "dca_qi", "dca_k", C * self.cl, r1, causal=True)]
        if C >= 1:
            p.append(Pass.block("succ", "dca_qs", "dca_k", (C - 1) * self.cl, C * self.cl))
        if C >= 2:
            p.append(Pass.block("inter", "dca_c", "dca_k", 0, (C - 1) * self.cl))
        return p

    def row_groups(self, q0, q1):
        out = []
        for C in range(q0 // self.cl, (q1 - 1) // self.cl + 1):
            r0, r1 = max(q0, C * self.cl), min(q1, (C + 1) * self.cl)
            out.append((r0, r1, self.chunk_passes(C, r1)))
        return out

    def decode_passes(self, m):
        return self.chunk_passes(m // self.cl, m + 1)

    def graph_plan(self):
        cl = self.cl
        def prev_rows(T):
            C = T // cl
            return ((C - 1) * cl, C * cl) if C >= 1 else (0, 0)
        return ([Ring("cur", cl, "dca_k"), Ring("prev", cl, "dca_k", write=False, fill=prev_rows)],
                [GraphPass("intra", "dca_qi", "cur"), GraphPass("succ", "dca_qs", "prev"), GraphPass("inter", "dca_c", "store")])

    def graph_roll(self, m):
        return [("cur", "prev")] if m % self.cl == 0 else []

    def table_key(self, Tp):
        return self.mscale(Tp)

    def identical_to_base(self, Tp, Ttotal):
        """Chunk 0 is the plain model; in chunk 1 the successor position min(m mod cl + cl, c) is still m up to row c, and
        the third pass starts at row 2 cl.  The temperature stays 1 up to the training length."""
        return self.mscale(Tp) == 1.0 and Ttotal <= min(self.c + 1, 2 * self.cl)


class NTKDynamic(Scheme):
    """HF rope_type 'dynamic' [transformers 4.47 _compute_dynamic_ntk_parameters + _dynamic_frequency_update]: a single
    causal pass with base'(L) = base (f L / L0 - (f - 1))^(d/(d-2)) for L > L0.  Prefill: L = prompt length; decode row m:
    L = m + 1 (query and new key; the cached keys keep the rotation they were inserted with).  static: L = prompt length
    for the whole generation."""
    name, stored = "ntk", "std"

    def __init__(self, L0, factor, base, d, static=False):
        super().__init__(L0)
        self.f, self.base, self.d, self.static = float(factor), float(base), d, static
        self.dynamic = not static

    def tag(self):
        return f"ntk{self.f:g}" + ("s" if self.static else "")

    def describe(self):
        return f"NTK-Dynamic factor {self.f:g}, base {self.base:g} -> base'(L) = base (f L/{self.L0} - (f-1))^(d/(d-2)) for L > {self.L0}; {'static (L = prompt length)' if self.static else 'per decode step L = m + 1 (HF semantics)'}"

    def inv_freq(self, inv, L):
        if L <= self.L0:
            return inv
        base = self.base * ((self.f * L / self.L0) - (self.f - 1)) ** (self.d / (self.d - 2))
        return 1.0 / (base ** (torch.arange(0, self.d, 2, dtype=torch.int64).to(device=inv.device, dtype=torch.float) / self.d))

    def prefill_passes(self, r0, r1):
        return [Pass.block("all", "std", "std", 0, r1, causal=True)]

    def decode_passes(self, m):
        return [Pass.block("all", "std", "std", 0, m + 1)]

    def step_tables(self, m, inv0):
        """(cos, sin) (d,) of the decoded row m under the dynamic rule: angle m x inv'(m + 1)."""
        return cs_tables(float(m), self.inv_freq(inv0, m + 1))

    def graph_plan(self):
        return [], [GraphPass("all", "std", "store")]

    def decode_tables(self, tab, Tp, Ta, inv0):
        """step_tables for all rows 0..Ta-1 as one (Ta, d) table (same float32 arithmetic as inv_freq)."""
        if self.static:
            return tab
        dev = inv0.device
        L = torch.arange(1, Ta + 1, device=dev, dtype=torch.float64)
        base = self.base * ((self.f * L / self.L0) - (self.f - 1)) ** (self.d / (self.d - 2))
        e = torch.arange(0, self.d, 2, dtype=torch.int64).to(device=dev, dtype=torch.float) / self.d
        inv = torch.where((L <= self.L0)[:, None], inv0[None].float(), 1.0 / (base.float()[:, None] ** e[None]))
        f = (L - 1).float()[:, None] * inv
        return {**tab, "std": (f.cos(), f.sin())}

    def table_key(self, Tp):
        return int(Tp) if Tp > self.L0 else 0

    def identical_to_base(self, Tp, Ttotal):
        return Ttotal <= self.L0 if not self.static else Tp <= self.L0
