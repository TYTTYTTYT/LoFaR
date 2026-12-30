"""Scheduling: requests in, tokens out.

Long prompts run one at a time on a single-slot decoder whose store the prefill writes directly.  Short prompts share a continuous
batch: finished slots go idle and are refilled from the queue.  Prompts in one batch share their tables (Scheme.table_key).  Sorting
the prompts by content puts common prefixes next to each other (few-shot headers, chat preambles); a shared prefix is prefilled
once and the batch continues from it.  All of this keeps the decisions of a plain greedy loop: end at EOS, at the budget, or at a
stop string."""
import collections
import itertools
import time
import types

import numpy as np
import torch

from lofar.engine.bound import Bound
from lofar.engine.capacity import gdn_state_bytes
from lofar.engine.decode import Decoder
from lofar.engine.pin import PinRun
from lofar.engine.prefill import SUB, Prefill, key_lags
from lofar.kernels import lc
from lofar.methods import Plain

ROWS = 16384


def pipeline_room(eng, T, cq, per_layer_bytes):
    """Whether every shard can hold per_layer_bytes(shard) on top of what a prefill of T rows holds itself: then the layouts a
    sequential prefill shares across a shard's layers get one buffer per layer, and the shards can run as a pipeline."""
    from lofar.engine import prefill
    if not prefill.PIPELINE or len(eng.shards) < 2 or T <= cq:
        return False
    a = eng.a
    own = (T * a.D + 5 * min(cq, T) * a.H * a.d) * 2 + 2**30          # its rows, query and output chunks, slack
    return all(sh.arena.free_bytes() >= per_layer_bytes(sh) + own for sh in eng.shards)


class StoreTargets:
    """One prompt: the stored layout goes straight into the decoder's buffers, the other layouts into scratch buffers: one per layout
    and shard, or, when the shards can run as a pipeline and there is room, one per layout and layer."""
    lag = {}

    def __init__(self, dec, passes, T, cq=0):
        self.dec, self.T = dec, T
        eng, a = dec.eng, dec.a
        need = dec.b.key_names(passes) | {r.layout for r in dec.rings}
        names = [n for n in need if not (dec.need_store and n == dec.b.m.stored)]
        rows = max(T, 1)
        self.scratch = self.layer_scratch = None
        if names and not a.sliding and pipeline_room(eng, T, cq, lambda sh: len(sh.layers) * len(names) * rows * a.Hk * a.d * 2):
            self.layer_scratch = [{} if a.is_gdn(li) else {n: eng.take(li, 1, rows, a.Hk, a.d) for n in names} for li in range(a.layers)]
        else:
            self.scratch = [{n: sh.arena.take(1, rows, a.Hk, a.d) for n in names} for sh in eng.shards]
        self.per_layer = not names or self.layer_scratch is not None     # every buffer belongs to its layer: the prefill may pipeline
        self.ring_rows = {}                     # per shard and ring: (first, n) on the device, made here, not per layer (a host-to-device
        for sh in eng.shards:                   # copy from Python numbers waits for the GPU and would stall a pipelined prefill)
            for r in dec.rings:
                f, e = r.fill_rows(T)
                if e > f:
                    self.ring_rows[sh.index, r.name] = (torch.tensor([f], device=sh.device, dtype=torch.int32),
                                                        torch.tensor([e], device=sh.device, dtype=torch.int32), e - f)
        self.slot0 = {sh.index: torch.zeros(1, device=sh.device, dtype=torch.int32) for sh in eng.shards}

    def __call__(self, li):
        dec = self.dec
        K = dict(self.layer_scratch[li] if self.layer_scratch is not None else self.scratch[dec.eng.shard_of[li].index])
        if dec.need_store:
            K[dec.b.m.stored] = dec.K[li]
        return K, (dec.Kp[li] if dec.Kp is not None else None), dec.V[li]

    def done(self, li):
        dec = self.dec
        K, _, V = self(li)
        si = dec.eng.shard_of[li].index
        for r in dec.rings:
            rows = self.ring_rows.get((si, r.name))
            if rows is not None:
                first, n, w = rows
                lc.copy_rows(K[r.layout], dec.R[r.name][0][li], self.slot0[si], first, n, w, r.period, False)
                lc.copy_rows(V, dec.R[r.name][1][li], self.slot0[si], first, n, w, r.period, False)


class ScratchTargets:
    """k prompts: keys in scratch buffers shared by the layers of a shard, filled from a shared prefix before each layer.  Without a decoder
    the keys die with the layer (next-token logits only); with one they are copied into its slots after each layer."""

    def __init__(self, bound, passes, ids, lens, dec=None, slots=None, prefix=None, cq=0, pipe_cq=0):
        """cq: the window of layouts read at bounded lag (0: none).  pipe_cq: the prefill's chunk rows; one prompt without a decoder
        then gets its buffers per layer when the shards can run as a pipeline and there is room (teacher-forced passes)."""
        eng, a = bound.eng, bound.eng.a
        self.eng, self.dec, self.prefix, self.lens = eng, dec, prefix, lens
        self.slots = list(slots) if slots is not None else None           # the prefill's ring copy of sliding-window layers reads them
        k, Tm = ids.shape
        names = bound.key_names(passes)
        if dec is not None:
            names |= {r.layout for r in dec.rings} | ({bound.m.stored} if dec.need_store else set())
        if prefix is not None:
            names |= set(prefix.K)
        self.lag = {n: w for n, w in key_lags(passes).items() if w + cq < Tm} if cq and k == 1 and dec is None and prefix is None else {}
        self.ctx = []
        per_head = bound.m.per_head_passes()

        def buffers(take):
            K = {n: take(k, self.lag[n] + cq if n in self.lag else Tm, a.Hk, a.d) for n in names}
            return K, (take(k, Tm, a.Hk * bound.ph_rep, a.d) if per_head else None), take(k, Tm, a.Hk, a.d)

        one_layer = k * a.Hk * a.d * 2 * (sum(self.lag[n] + cq if n in self.lag else Tm for n in names) + Tm * (1 + (bound.ph_rep if per_head else 0)))
        self.layer_bufs = None
        if k == 1 and dec is None and prefix is None and pipe_cq and not eng.a.sliding and pipeline_room(eng, Tm, pipe_cq, lambda sh: len(sh.layers) * one_layer):
            self.layer_bufs = [None if a.is_gdn(li) else buffers(lambda *shape, li=li: eng.take(li, *shape)) for li in range(a.layers)]
        self.per_layer = self.layer_bufs is not None
        for sh in eng.shards:
            take, dev = sh.arena.take, sh.device
            c = types.SimpleNamespace()
            c.K, c.Kp, c.V = buffers(take) if self.layer_bufs is None else (None, None, None)
            c.arange = torch.arange(k, device=dev, dtype=torch.int32)
            c.first0 = torch.zeros(k, device=dev, dtype=torch.int32)
            if prefix is not None:
                c.pn = torch.full((k,), prefix.P, device=dev, dtype=torch.int32)
            if dec is not None:
                c.slot = torch.tensor(slots, device=dev, dtype=torch.int32)
                c.n = torch.tensor(lens, device=dev, dtype=torch.int32)
                c.ring_first = {r.name: torch.tensor([r.fill_rows(t)[0] for t in lens], device=dev, dtype=torch.int32) for r in dec.rings}
                c.ring_n = {r.name: torch.tensor([r.fill_rows(t)[1] for t in lens], device=dev, dtype=torch.int32) for r in dec.rings}
            self.ctx.append(c)
        self.rmax = max(lens) if dec is not None else 0

    def __call__(self, li):
        if self.layer_bufs is not None:
            return self.layer_bufs[li]
        p = self.prefix
        c = self.ctx[self.eng.shard_of[li].index]
        if p is not None:
            for n, buf in c.K.items():
                lc.copy_rows(p.K[n][li], buf, c.arange, c.first0, c.pn, p.P, 0, True)
            if c.Kp is not None:
                lc.copy_rows(p.Kp[li], c.Kp, c.arange, c.first0, c.pn, p.P, 0, True)
            lc.copy_rows(p.V[li], c.V, c.arange, c.first0, c.pn, p.P, 0, True)
        return c.K, c.Kp, c.V

    def done(self, li):
        dec = self.dec
        if dec is None:
            return
        c = self.ctx[self.eng.shard_of[li].index]
        if dec.need_store:
            lc.copy_rows(c.K[dec.b.m.stored], dec.K[li], c.slot, c.first0, c.n, self.rmax, 0, False)
        if dec.Kp is not None:
            lc.copy_rows(c.Kp, dec.Kp[li], c.slot, c.first0, c.n, self.rmax, 0, False)
        lc.copy_rows(c.V, dec.V[li], c.slot, c.first0, c.n, self.rmax, 0, False)
        for r in dec.rings:
            f, n = c.ring_first[r.name], c.ring_n[r.name]
            w = int((n - f).max())
            if w > 0:
                lc.copy_rows(c.K[r.layout], dec.R[r.name][0][li], c.slot, f, n, w, r.period, False)
                lc.copy_rows(c.V, dec.R[r.name][1][li], c.slot, f, n, w, r.period, False)


class PrefixStore:
    """K / V rows of a shared prefix, one copy per layer; the prefill's target for that one prompt."""

    lag = {}
    per_layer = True

    def __init__(self, bound, names, P):
        self.P = P
        eng, a = bound.eng, bound.eng.a
        self.K = {n: [eng.take(li, 1, P, a.Hk, a.d) for li in range(a.layers)] for n in names}
        self.Kp = [eng.take(li, 1, P, a.Hk * bound.ph_rep, a.d) for li in range(a.layers)] if bound.m.per_head_passes() else None
        self.V = [eng.take(li, 1, P, a.Hk, a.d) for li in range(a.layers)]

    def __call__(self, li):
        return {n: v[li] for n, v in self.K.items()}, (self.Kp[li] if self.Kp is not None else None), self.V[li]

    def done(self, li):
        pass


def strings_stop(stops):
    return (lambda text: any(x in text for x in stops)) if stops else None


def sampler(cfg, device):
    """Seeded sampling: repetition handling on the raw logits, then temperature, top-k, top-p (nucleus).
    cfg keys: temperature, top_p, top_k, seed; optional presence_penalty p (every token already generated gets logit - p,
    vLLM / Qwen3's 'presence_penalty' recipe against endless repetition), repetition_penalty r > 1 (HF / CTRL: generated
    tokens' logits divided by r when positive, multiplied when negative), no_repeat_ngram n (a token that would complete an
    n-gram already present in the generation is banned).  The sampler keeps the generation history itself (pick is called
    once per step)."""
    g = torch.Generator(device=device)
    g.manual_seed(int(cfg.get("seed", 0)))
    temp, top_p, top_k = float(cfg.get("temperature", 1.0)), float(cfg.get("top_p", 1.0)), int(cfg.get("top_k", 0))
    pp, rp, nng = float(cfg.get("presence_penalty", 0.0)), float(cfg.get("repetition_penalty", 1.0)), int(cfg.get("no_repeat_ngram", 0))
    hist = []
    seen = None

    def pick(logits):
        nonlocal seen
        z = logits.float().reshape(-1)
        if seen is None:
            seen = torch.zeros(z.numel(), dtype=torch.bool, device=z.device)
        if hist:
            if pp:
                z = torch.where(seen, z - pp, z)
            if rp != 1.0:
                z = torch.where(seen, torch.where(z > 0, z / rp, z * rp), z)
            if nng and len(hist) >= nng - 1:
                pre = tuple(hist[len(hist) - nng + 1:])                               # the n-1 tokens that any new n-gram would start with
                ban = [hist[j + nng - 1] for j in range(len(hist) - nng + 1) if tuple(hist[j:j + nng - 1]) == pre]
                if ban:
                    z[torch.tensor(ban, device=z.device)] = float("-inf")
        z = z / max(temp, 1e-6)
        if top_k > 0:
            v, i = torch.topk(z, min(top_k, z.numel()))
        else:
            v, i = torch.sort(z, descending=True)
        p = torch.softmax(v, -1)
        keep = (torch.cumsum(p, -1) - p) < top_p                  # smallest prefix with mass >= top_p (always >= 1 token)
        p = torch.where(keep, p, torch.zeros_like(p))
        t = int(i[torch.multinomial(p / p.sum(), 1, generator=g)])
        hist.append(t)
        seen[t] = True
        return t
    return pick


def common_prefix(a, b):
    n = min(len(a), len(b))
    x = np.asarray(a[:n]) != np.asarray(b[:n])
    return int(x.argmax()) if x.any() else n


def prefix_groups(reqs, min_prefix):
    """[(common prefix length P, [req, ...])]: requests sorted by content, so that long shared prefixes end up in one group; P < the
    shortest prompt of the group; P = 0 for what shares nothing worth keeping.  Each group is sorted by length."""
    rs = sorted(reqs, key=lambda r: r["ids"])
    groups = []
    for r in rs:
        if groups:
            P, g = groups[-1]
            p = common_prefix(g[0]["ids"], r["ids"])
            if p >= min_prefix:
                groups[-1] = (min(P, p), g + [r])
                continue
        groups.append((len(r["ids"]), [r]))
    out = []
    rest = []
    for P, g in groups:
        P = min(P, min(len(r["ids"]) for r in g) - 1)
        if len(g) > 1 and P >= min_prefix:
            out.append((P, sorted(g, key=lambda r: len(r["ids"]))))
        else:
            rest += g
    if rest:
        out.append((0, sorted(rest, key=lambda r: len(r["ids"]))))
    return out


class Generator:
    TAIL = 32
    MIN_PREFIX = 64
    PAD = 0

    window_keys = True                                 # forward(): layouts read at bounded lag kept as a window

    def __init__(self, eng, method, tok=None, eos=(), batch=128, cq=32768):
        self.eng, self.tok, self.eos, self.batch, self.cq = eng, tok, set(eos), batch, cq
        self.b = Bound(eng, method)
        self.m = method
        self.bbase = Bound(eng, Plain(eng.entry.train, eng.scaling, native=not eng.yarn, factor=eng.yarn))
        self.dec = {}                                  # (B, rows) -> Decoder; the arena keeps its carving between prompts
        self.base = eng.mark()
        if eng.a.sliding or eng.a.gdn:                 # sliding-window layers keep no prefix store, a Gated DeltaNet layer would need the
            self.MIN_PREFIX = 1 << 62                  # prefix's state: no shared-prefix prefill

    def bound_for(self, T, Ta):
        """The method, or the base model when every row of this generation is inside the method's window: one pass, no rings."""
        return self.bbase if self.m.identical_to_base(T, Ta) else self.b

    @staticmethod
    def passes(b, T):
        return sum((g[2] for g in b.m.row_groups(0, T)), [])

    def decoder(self, b, B, rows):
        key = (id(b), B, rows)
        if key not in self.dec:
            if self.dec:                               # one carving at a time
                self.dec.clear()
                self.eng.release(self.base)
            self.dec[key] = Decoder(self.eng, b, B, rows)
        return self.dec[key]

    # ---- one long prompt -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def generate_one(self, ids, max_new, stop_fn=None, keep_logits=False, sample=None, eos=None, ban_first=None):
        """Greedy (or sampled, sample(logits) -> token) generation of one prompt.  eos: end tokens instead of the model's;
        ban_first: token ids the first generated token may not be."""
        eos = self.eos if eos is None else eos
        T = len(ids)
        rows = -(-(T + max_new) // ROWS) * ROWS
        t0 = time.time()
        b = self.bound_for(T, T + max_new)
        if getattr(b.m, "runtime", None) == "pin":
            key = ("pin", rows)
            if key not in self.dec:
                self.dec.clear()
                self.eng.release(self.base)
                self.dec[key] = PinRun(self.eng, b, rows, self.cq)
            dec = self.dec[key]
            logits = dec.prefill(ids, max_new)
            step = lambda t, m: dec.step(t, m)
        else:
            b.tables(T, T + max_new)
            dec = self.decoder(b, 1, rows)
            dec.load_tables(T + max_new)
            mark = self.eng.mark()
            x = torch.as_tensor(np.asarray(ids), device=self.eng.device, dtype=torch.int64)[None]
            tg = StoreTargets(dec, self.passes(b, T), T, self.cq)
            logits = Prefill(self.eng, b, dec, self.cq).run(x, [T], tg)[0]
            self.eng.release(mark)
            dec.start[0] = T
            step = lambda t, m: dec.step([t], [m])[0]
        t_pre = time.time() - t0
        pick = sample or (lambda z: int(z.argmax()))
        out, lg = [], []
        if ban_first:
            logits = logits.float().index_fill(-1, torch.tensor(sorted(ban_first), device=logits.device), float("-inf"))
        nxt = pick(logits)
        t1 = time.time()
        for i in range(max_new):
            out.append(nxt)
            if keep_logits:
                lg.append(logits.float().cpu())
            if nxt in eos or i + 1 == max_new:
                break
            if stop_fn and stop_fn(self.tok.decode(out, skip_special_tokens=True)):
                break
            logits = step(nxt, T + i)
            nxt = pick(logits)
        info = dict(prompt_len=T, prefill_s=t_pre, decode_s=time.time() - t1, n_gen=len(out))
        return (out, info, lg) if keep_logits else (out, info)

    # ---- short prompts ---------------------------------------------------------------------------------------------------
    def _groups(self, reqs, full=True):
        """[(bound, requests)]: requests that share a method and tables."""
        by_key = collections.defaultdict(list)
        for r in reqs:
            T = len(r["ids"])
            Ta = T + (r.get("max_new", 0) if full else 0)
            b = self.bound_for(T, Ta)
            size = max(1024, 2 ** (Ta - 1).bit_length()) if full else 0    # size classes: a long item must not shrink the batch of the short ones
            by_key[(id(b), b.m.table_key(T), size)].append((b, r))
        return [(v[0][0], [r for _, r in v]) for _, v in sorted(by_key.items(), key=lambda kv: kv[0][2])]

    def _pad(self, rs):
        k, Tm = len(rs), max(len(r["ids"]) for r in rs)
        x = torch.full((k, Tm), self.PAD, device=self.eng.device, dtype=torch.int64)
        for i, r in enumerate(rs):
            x[i, :len(r["ids"])] = torch.as_tensor(r["ids"], device=self.eng.device)
        return x, [len(r["ids"]) for r in rs]

    def _prefix(self, b, ids, P, names):
        """Prefill the shared prefix once; returns its store (carved above the current mark)."""
        st = PrefixStore(b, names, P)
        x = torch.as_tensor([ids[:P]], device=self.eng.device, dtype=torch.int64)
        Prefill(self.eng, b, None, self.cq).run(x, [P], st, logits=False)
        return st

    @torch.no_grad()
    def logits(self, reqs, per_batch=128):
        """Next-token logits: yields (req, logits on the CPU) for reqs = [{ids, ...}]."""
        eng = self.eng
        self.dec.clear()
        eng.release(self.base)
        for b, rs in self._groups(reqs, full=False):
            if getattr(b.m, "runtime", None) == "pin":        # one prompt at a time, its calibration is per row
                for r in rs:
                    z = PinRun(eng, b, len(r["ids"]), self.cq, one_layer=True).prefill(r["ids"], 0)
                    eng.release(self.base)
                    yield r, z.float().cpu()
                continue
            Ta = max(len(r["ids"]) for r in rs)
            b.tables(len(rs[0]["ids"]), Ta)
            passes = self.passes(b, Ta)
            for P, group in prefix_groups(rs, self.MIN_PREFIX):
                mark = eng.mark()
                st = self._prefix(b, group[0]["ids"], P, b.key_names(passes)) if P else None
                for s in range(0, len(group), per_batch):
                    part = group[s:s + per_batch]
                    m2 = eng.mark()
                    x, lens = self._pad(part)
                    tg = ScratchTargets(b, passes, x, lens, prefix=st)
                    z = Prefill(eng, b, None, self.cq).run(x, lens, tg, start=P).float().cpu()
                    eng.release(m2)
                    yield from zip(part, z)
                eng.release(mark)

    def slots(self, b, rows, n):
        """Slots that fit the free arena for `rows` rows each."""
        eng, a = self.eng, self.eng.a
        rings, plan = b.m.graph_plan()
        need = 2 * rows + sum(2 * min(r.period, rows) for r in rings)
        if any(p.per_head for p in plan):
            need += (b.ph_rep - 1) * rows
        loc = 2 * min(a.sliding_window, rows) if a.sliding else 0      # a sliding-window layer: its key and value ring only
        gst = gdn_state_bytes(a) / (a.Hk * a.d * 2) if a.gdn else 0     # a Gated DeltaNet layer: its state (decode.Decoder.gst)
        fit = n
        for sh, base in zip(eng.shards, self.base):
            free = (sh.arena.size - base) * 2 * 0.8                    # the rest is prefill scratch
            per = sum(loc if b.is_local(li) else (gst if b.is_gdn(li) else need) for li in sh.layers)
            fit = min(fit, int(free / (per * a.Hk * a.d * 2)))
        return max(1, min(self.batch, fit))

    def _fit(self, b, passes, names, rs, P):
        """How many of the prompts rs, in order, one batched prefill can take, on every shard:
          - in the arena, beside the decoder's slots and one row buffer: their hidden states, queries and outputs, and the keys and
            values of each layout.  slots() leaves a fifth of the arena for this, which a full batch outgrows on a model with many
            query heads per key head (Qwen3-235B-A22B: 64 on 4);
          - outside it: what attn() allocates for itself, the output and lse of each pass of a multi-pass method before they are merged
            by lse, and the values repeated per query head of a per-head pass (DPE)."""
        a, eng = self.eng.a, self.eng
        nq = len({p.q for p in passes})
        per_head = b.m.per_head_passes()
        kv = a.Hk * a.d * (len(names) + 1 + (b.ph_rep if per_head else 0) + (2 if b.local is not None else 0))   # + sliding K, V
        fixed = SUB * (2 * a.D + 2 * (a.H + a.Hk) * a.d + (0 if a.moe else 3 * a.M))
        free = min(sh.arena.free_bytes() for sh in eng.shards) // 2 - fixed
        heap = min(torch.cuda.mem_get_info(sh.device)[0] + torch.cuda.memory_reserved(sh.device) - torch.cuda.memory_allocated(sh.device)
                   for sh in eng.shards) - 2**30
        n, Tm = 0, 0
        for r in rs:
            Tm = max(Tm, len(r["ids"]))
            live = max(len(g[2]) for g in b.m.row_groups(P, Tm))
            outs = (live if live > 1 else 0) * (Tm - P) * a.H * (a.d * 2 + 4) + (Tm * a.H * a.d * 2 if per_head else 0)
            if (n + 1) * ((Tm - P) * (a.D + (nq + 1 + (b.local is not None)) * a.H * a.d) + Tm * kv) > 0.98 * free or (n + 1) * outs > 0.9 * heap:
                break
            n += 1
        return max(1, n)

    @torch.no_grad()
    def generate(self, reqs):
        """Yields (req, tokens, info) in completion order.  reqs = [{ids, max_new, stop: [str]}, ...]."""
        for b, rs in self._groups(reqs):
            if getattr(b.m, "runtime", None) == "pin":          # one prompt at a time: its calibration is per slot
                for r in rs:
                    out, info = self.generate_one(r["ids"], r["max_new"], eos=r.get("eos"), ban_first=r.get("ban_first"),
                                                  stop_fn=r.get("stop_text") or strings_stop(r.get("stop")))
                    yield r, out, info
            else:
                yield from self._session(b, rs)

    def _session(self, b, rs):
        eng = self.eng
        rows = max(len(r["ids"]) + r["max_new"] for r in rs)
        rows = -(-rows // 256) * 256
        B = self.slots(b, rows, len(rs))
        b.tables(len(rs[0]["ids"]), rows)
        dec = self.decoder(b, B, rows)
        dec.load_tables(rows)
        passes = self.passes(b, rows)
        names = b.key_names(passes) | {r.layout for r in dec.rings} | ({b.m.stored} if dec.need_store else set())
        print(f"[generate] {len(rs)} prompts, {B} slots of {rows} rows", flush=True)
        groups = collections.deque(prefix_groups(rs, self.MIN_PREFIX))
        free = list(range(B))
        live = {}
        rows_, tokens = [-1] * B, [0] * B
        tok, eos, TAIL = self.tok, self.eos, self.TAIL

        def advance(s, nxt, z=None):
            st = live[s]
            r = st["req"]
            i = len(st["out"])
            if "force" in r:                               # teacher-forced trace (tests)
                r["trace"].append(z[s].float().cpu())
                nxt = r["force"][i]
            st["out"].append(nxt)
            stop = nxt in (r.get("eos") or eos) or i + 1 == r["max_new"]
            if not stop and r.get("stop"):
                tail = tok.decode(st["out"][-TAIL:], skip_special_tokens=True)
                stop = any(x in tail for x in r["stop"])
            if not stop and r.get("stop_text"):
                stop = r["stop_text"](tok.decode(st["out"], skip_special_tokens=True))
            if not stop:
                tokens[s], rows_[s] = nxt, st["T"] + i
                return None
            del live[s]
            free.append(s)
            rows_[s] = -1
            return r, st["out"], dict(prompt_len=st["T"], n_gen=len(st["out"]), decode_s=time.time() - st["t0"])

        refill = max(1, B // 4)
        P, group, st, mark = 0, collections.deque(), None, None
        while groups or group or live:
            if (group or groups) and (not live or len(free) >= refill):
                if not group:
                    if mark is not None:
                        eng.release(mark)
                    P, g = groups.popleft()
                    group = collections.deque(g)
                    mark = eng.mark()
                    st = self._prefix(b, group[0]["ids"], P, names) if P else None
                n = min(len(free), self._fit(b, passes, names, itertools.islice(group, len(free)), P))
                batch = [group.popleft() for _ in range(n)]
                got = [free.pop() for _ in range(n)]
                m2 = eng.mark()
                x, lens = self._pad(batch)
                tg = ScratchTargets(b, passes, x, lens, dec, got, st)
                z = Prefill(eng, b, dec, self.cq).run(x, lens, tg, start=P)
                for i, r in enumerate(batch):
                    if r.get("ban_first"):
                        z[i, list(r["ban_first"])] = -1e4
                nxt = z.argmax(-1).tolist()
                eng.release(m2)
                dec.start[got] = lens
                zs = {s: z[i] for i, s in enumerate(got)} if "force" in batch[0] else None
                for s, r, t in zip(got, batch, nxt):
                    live[s] = dict(req=r, T=len(r["ids"]), out=[], t0=time.time())
                    done = advance(s, t, zs)
                    if done:
                        yield done
                continue
            z = dec.step(tokens, rows_)
            nxt = z.argmax(-1).tolist()
            for s in list(live):
                done = advance(s, nxt[s], z)
                if done:
                    yield done
        if mark is not None:
            eng.release(mark)

    # ---- teacher-forced ----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, ids, nll=False, keep_last=None, T_prompt=None):
        """No generation: per-position NLL or the logits of the last rows, for sequences of any length; only the layer being computed
        holds keys, so memory follows one layer.  T_prompt: the prompt length the tables are built for, if the sequence continues a
        prompt (methods whose tables depend on it: DCA, NTK, Jet-Long)."""
        eng, a = self.eng, self.eng.a
        T = len(ids)
        Tp = T_prompt or T
        self.dec.clear()
        eng.release(self.base)
        b = self.bound_for(Tp, T)
        if getattr(b.m, "runtime", None) == "pin":
            run = PinRun(eng, b, T, self.cq, one_layer=True)
            out = run.prefill(ids, 0, final=(nll, keep_last))
            eng.release(self.base)
            return out
        b.tables(Tp, T)
        x = torch.as_tensor(np.asarray(ids), device=eng.device, dtype=torch.int64)[None]
        passes = self.passes(b, T)
        mark = eng.mark()
        tg = ScratchTargets(b, passes, x, [T], cq=self.cq if self.window_keys else 0, pipe_cq=self.cq)
        out = Prefill(eng, b, None, self.cq).run(x, [T], tg, logits=False, final=(nll, keep_last))
        eng.release(mark)
        return out
