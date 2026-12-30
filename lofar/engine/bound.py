"""A method bound to an engine: its tables and the buffer lists the kernels take."""
import torch

from lofar.methods import GraphPass, Plain  # noqa: F401


def round_tables(*tabs):
    """cos and sin at bf16 precision, as the model's own rotary module hands them to the attention.  A constant table (ReRoPE's far
    position, DCA's inter-chunk position) keeps its rounding error on every row, so this is visible in the logits.  In place, each tensor
    once: tables share tensors, and at 4M rows a second copy is gigabytes."""
    seen = set()
    for tab in tabs:
        for pair in tab.values():
            for t in pair:
                if id(t) not in seen:
                    seen.add(id(t))
                    t.copy_(t.to(torch.bfloat16).float())


class Bound:
    def __init__(self, eng, method, inv=None):
        self.eng, self.m = eng, method
        self.inv = eng.inv0 if inv is None else inv
        self.tab, self.key = {}, object()
        self.masks = {}
        self.copies = {}
        # A model with sliding-window layers (Gemma 2): every method changes the global layers only; a sliding layer keeps plain RoPE with
        # the model's own frequencies over its window (it never sees a lag the model was not trained on).  `local` binds that plain scheme.
        self.local = Bound(eng, Plain(eng.entry.train, 1.0), inv=eng.inv_raw) if eng.a.sliding and inv is None else None

    def tables(self, Tp, Ta):
        """Tables for a prompt of Tp tokens and Ta rows; recomputed only when they change."""
        key = (self.m.table_key(Tp), Ta)
        if key != self.key:
            self.tab = self.m.tables(Tp, Ta, self.m.inv_freq(self.inv, Tp).to(self.inv.device).float())
            self.dec = self.m.decode_tables(self.tab, Tp, Ta, self.inv)
            if not self.eng.a.norm_single or self.eng.a.family == "gemma2":   # OLMo-2's rotary module stays in float32; Gemma 2's casts to bf16
                round_tables(self.tab, self.dec)
            self.key = key
        if self.local is not None:
            self.local.tables(Tp, Ta)
        return self.tab

    def on(self, sh):
        """The tables on a shard's GPU; the first shard's are the originals."""
        if sh.index == 0:
            return self.tab
        if sh.index not in self.copies or self.copies[sh.index][0] != self.key:
            self.copies[sh.index] = (self.key, {n: (c.to(sh.device), s.to(sh.device)) for n, (c, s) in self.tab.items()})
        return self.copies[sh.index][1]

    def mask(self, li):
        """(mask (H, P) uint8 on the device, uniform flag) of a per-head pass in layer li."""
        if li not in self.masks:
            M = self.m.per_head(li).to(self.eng.shard_of[li].device)
            self.masks[li] = (M.to(torch.uint8), bool((M == M[:1]).all()), bool(M.all()))
        return self.masks[li]

    @property
    def ph_rep(self):
        """K heads per V head of a per-head pass: query heads per KV head unless every head of a KV group has the same layout."""
        a = self.eng.a
        if not self.m.per_head_passes():
            return 1
        return 1 if all(self.mask(li)[1] for li in range(a.layers) if not self.keyless(li)) else a.rep   # sliding / GDN: no per-head keys

    def is_local(self, li):
        """Layer li is a sliding-window layer, run by `local` whatever the method."""
        return self.local is not None and self.eng.a.is_sliding(li)

    def is_gdn(self, li):
        """Layer li is a Gated DeltaNet layer (lofar/engine/gdn.py): no attention, no keys, a recurrent state per sequence."""
        return self.eng.a.is_gdn(li)

    def keyless(self, li):
        """Layer li holds none of the method's keys: a sliding-window layer (its own ring) or a Gated DeltaNet layer."""
        return self.is_local(li) or self.is_gdn(li)

    def key_names(self, passes):
        """Key layouts of the passes (per-head layouts apart)."""
        return {p.k for p in passes if not p.per_head}
