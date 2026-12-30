"""One model on one or several GPUs: weights, plane frequencies, arenas, and the fused layer program shared by prefill and decode.

A model spread over GPUs is cut into shards of consecutive layers.  A shard's weights, its layers' keys and its working buffers live on
its GPU; only the hidden state of the rows crosses between shards, once per pass through the model."""
import os

import torch

from lofar.engine.arena import Arena
from lofar.kernels import BACKENDS, lc, set_softcap
from lofar.model.registry import arch, entry
from lofar.model.rope import planes
from lofar.model.weights import load_weights

NORM = {"none": 0, "head": 1, "whole": 2}
# LOFAR_GEMV: the matrix-vector products of a single row (a decode step at batch 1) run in lc.gemv instead of cuBLAS GEMM, for
# every method.  lc.gemv reads the weights at the speed of the memory with a smaller fixed cost per call, which is what counts for
# the matrices of up to GEMV_MAX_MB (LOFAR_GEMV_MAX_MB); above that cuBLAS is as fast and stays.  The sums run in another order
# than cuBLAS's, so the logits differ by the noise of bf16.  The default, "auto": on with the FlashAttention-3 backend (Hopper);
# 1 asks for it wherever the fused kernels have it; 0 is cuBLAS.
_GEMV = os.environ.get("LOFAR_GEMV", "auto")
GEMV = _GEMV == "1" or (_GEMV == "auto" and BACKENDS.get("attn") == "fa3")
GEMV_MAX_MB = float(os.environ.get("LOFAR_GEMV_MAX_MB", "128"))
HEAP_GB = 10.0                 # kept for the allocator by default: rotary tables, attention outputs of merged passes; see capacity.heap_gb


class Shard:
    """One GPU of an engine: consecutive layers and the arena that holds their keys."""

    def __init__(self, index, device, layers):
        self.index, self.device, self.layers = index, device, layers
        self.arena = None
        self._stream = None
        self._branch = None

    def scope(self):
        return torch.cuda.device(self.device)

    def branch_stream(self):
        """A second stream of this GPU: what a decode step launches on it between a fork from and a join with the capture stream
        (Stream.wait_stream both ways) becomes a second branch of the captured graph and runs beside the first.  One per GPU, for
        the reason given in capture_stream."""
        if self._branch is None:
            self._branch = torch.cuda.Stream(device=self.device)
        return self._branch

    def capture_stream(self):
        """The one stream this GPU's graphs are captured on.  torch.cuda.graph's own default stream belongs to the first GPU that captured,
        and a new stream per capture walks through torch's pool of 32, which breaks a capture once it wraps."""
        if self._stream is None:
            with self.scope():
                self._stream = torch.cuda.Stream()
        return self._stream


class Engine:
    def __init__(self, model, arena_gb=None, device="cuda", yarn=0.0, yarn_attn=None, devices=None, heap_gb=HEAP_GB):
        """arena_gb: per GPU; None takes what the weights leave, minus heap_gb.  devices: the GPUs of a spread model."""
        self.name, self.entry = model, entry(model)
        devs = [torch.device(d) for d in (devices or [device])]
        devs = [torch.device("cuda", torch.cuda.current_device()) if d.index is None else d for d in devs]
        n, nL = len(devs), arch(model).layers
        self.shards = [Shard(i, d, range(i * nL // n, (i + 1) * nL // n)) for i, d in enumerate(devs)]
        self.shard_of = [s for s in self.shards for _ in s.layers]
        self.device = devs[0]
        self.last = self.shards[-1]
        self.w = load_weights(self.entry.repo, layer_device=lambda li: self.shard_of[li].device)
        self.a = self.w.arch
        self.inv0, self.scaling = planes(self.entry.repo, yarn, self.entry.train, yarn_attn, self.device)
        # the model's own frequencies: a sliding-window layer (Gemma 2) keeps them under every method, YaRN included
        self.inv_raw = planes(self.entry.repo, 0.0, self.entry.train, None, self.device)[0] if yarn else self.inv0
        self.yarn = yarn
        torch.cuda.empty_cache()                      # what packing the weights freed would otherwise count as used
        for s in self.shards:
            gb = arena_gb if arena_gb is not None else torch.cuda.mem_get_info(s.device)[0] / 2**30 - heap_gb
            s.arena = Arena(gb, s.device)
        self.arena = self.shards[0].arena
        for L in self.w.layers:                       # lazily transposed views: one GEMM operand per weight
            L.qkv_t, L.o_t = (L.qkv.t(), L.o.t()) if L.gdn is None else (None, None)
            if self.a.moe:                            # (experts, in, out) operands of the grouped products
                L.gu_t, L.down_t, L.router_t = L.gu.transpose(1, 2), L.down.transpose(1, 2), L.router.t()
            else:
                L.gu_t, L.down_t = L.gu.t(), L.down.t()
        self.lm_t = self.w.lm_head.t()
        self.gemv = GEMV and hasattr(lc, "gemv") and not self.a.moe
        self.gemv_blocks = 2 * torch.cuda.get_device_properties(self.shards[0].device).multi_processor_count if self.gemv else 0
        self.pre = self.a.norm_order in ("pre", "sandwich")          # sandwich (Gemma 2): pre-norm flow plus a norm on each block output
        self.sandwich = self.a.norm_order == "sandwich"
        self.act = 1 if self.a.act == "gelu_tanh" else 0
        self.norm_mode = NORM[self.a.qk_norm]
        set_softcap(self.a.attn_softcap)
        self.gdn = None
        if self.a.gdn and self.a.family == "jet_nemotron":     # Jet-Nemotron: its JetBlocks (lofar/engine/jet.py), same interface
            from lofar.engine.jet import JetMixer
            self.gdn = JetMixer(self)
        elif self.a.gdn:                              # Olmo Hybrid: its Gated DeltaNet layers (lofar/engine/gdn.py)
            from lofar.engine.gdn import GDN
            self.gdn = GDN(self)

    def mark(self):
        return [s.arena.mark() for s in self.shards]

    def release(self, marks):
        for s, m in zip(self.shards, marks):
            s.arena.release(m)

    def zero_since(self, marks):
        """Zero what each shard's arena handed out since marks.  A Gated DeltaNet model keeps float32 states in the arena; carved again
        as bf16 keys and values, their bits can read as NaN, and a decode attention call reads (with weight 0) a few rows past its key
        count, where 0 * NaN poisons the output.  Its decoders therefore start from zeros."""
        for s, m in zip(self.shards, marks):
            s.arena.pool[m:s.arena.top].zero_()

    def take(self, li, *shape):
        """A buffer on the GPU of layer li."""
        return self.shard_of[li].arena.take(*shape)

    def combine(self, h, y, x, w, mode):
        lc.combine(h, y, x, w, mode, int(self.a.norm_single), self.a.eps)

    def qkv(self, P, slot, pos, L, args, qscale=None, oscale=None):
        """qscale (rows,) float32: the query of each row scaled before its rotation (ReRoPE log-n), see Scheme.prescale_pos.
        oscale ((rows,) float32, output index): that output times the row's scale after its rounding (fused LoFaR decode)."""
        a = self.a
        if oscale is None:
            lc.qkv(P, slot, pos, L.q_norm, L.k_norm, a.H, a.Hk, a.d, self.norm_mode, int(a.norm_single), a.eps, *args, qscale)
        else:
            lc.qkv(P, slot, pos, L.q_norm, L.k_norm, a.H, a.Hk, a.d, self.norm_mode, int(a.norm_single), a.eps, *args, qscale, *oscale)

    def rows(self, R, sh=None):
        """Row buffers for up to R rows."""
        a, take = self.a, (sh or self.shards[0]).arena.take
        if a.moe:                                     # the expert products run on token-expert pairs, see moe(); no dense MLP buffers
            return RowBuffers(take(R, a.D), take(R, a.D), take(R, (a.H + 2 * a.Hk) * a.d), take(R, a.H * a.d), None, None)
        return RowBuffers(take(R, a.D), take(R, a.D), take(R, (a.H + 2 * a.Hk) * a.d), take(R, a.H * a.d), take(R, 2 * a.M), take(R, a.M))

    def mv(self, x, W, Wt, out):
        """out (R, M) = x W^T for rows x (R, D), W (M, D) and its transposed view Wt.  One row with LOFAR_GEMV: lc.gemv."""
        if (self.gemv and x.shape[0] == 1 and W.shape[1] % 256 == 0 and W.shape[1] <= 16384 and W.numel() <= GEMV_MAX_MB * 2 ** 19
                and W.is_contiguous()):
            lc.gemv(W, x, out, self.gemv_blocks, 8)
        else:
            torch.mm(x, Wt, out=out)

    def to_qkv(self, li, x, P):
        """P (R, (H + 2 Hk) d) from the attention input x (R, D)."""
        L = self.w.layers[li]
        self.mv(x, L.qkv, L.qkv_t, P)
        if L.qkv_b is not None:                       # Jet-Nemotron: biased q, k, v projections (bf16 add, as nn.Linear's addmm rounds once
            P.add_(L.qkv_b)                           # after the sum: see tests; the difference is the noise of bf16)

    def after_attention(self, li, O, h, r):
        """Residual attention + MLP of layer li for rows h (R, D), O (R, H d).  r: RowBuffers.  Leaves in r.x the norm the next
        step needs (pre-norm models: the next layer's input, or the model's final norm), unless the next layer is on another GPU,
        which then computes it with first_norm."""
        w, L = self.w, self.w.layers[li]
        last = li + 1 == self.a.layers
        cut = not last and self.shard_of[li + 1] is not self.shard_of[li]
        self._attention_rest(O, h, r, L)
        if self.sandwich:                             # h += post_mlp(y), then the next input norm
            self.combine(h, r.y, None, L.post_mlp, 1)
            nxt = None if cut else (w.norm if last else w.layers[li + 1].norm_attn)
            if nxt is not None:
                self.combine(h, None, r.x, nxt, 0)
        elif self.pre:
            nxt = None if cut else (w.norm if last else w.layers[li + 1].norm_attn)
            self.combine(h, r.y, r.x if nxt is not None else None, nxt, 0)
        else:
            self.combine(h, r.y, None, L.norm_mlp, 1)

    def after_attention_rows(self, li, O, h, r):
        """after_attention for a prefill chunk: the next layer computes its own input norm."""
        L = self.w.layers[li]
        self._attention_rest(O, h, r, L)
        if self.sandwich:
            self.combine(h, r.y, None, L.post_mlp, 1)
        elif self.pre:
            self.combine(h, r.y, None, None, 0)
        else:
            self.combine(h, r.y, None, L.norm_mlp, 1)

    def _attention_rest(self, O, h, r, L):
        """Everything of a layer after attention up to the projected MLP output in r.y."""
        self.mv(O, L.o, L.o_t, r.y)
        if self.sandwich:                             # h += post_attn(y); x = pre_feedforward(h)
            self.combine(h, r.y, None, L.post_attn, 1)
            self.combine(h, None, r.x, L.norm_mlp, 0)
            x = r.x
        elif self.pre:
            self.combine(h, r.y, r.x, L.norm_mlp, 0)
            x = r.x
        else:
            self.combine(h, r.y, None, L.norm_attn, 1)
            x = h
        if self.a.moe:
            self.moe(L, x, r.y)
            return
        torch.mm(x, L.gu_t, out=r.gu)
        lc.gate(r.gu, r.m, self.act)
        self.mv(r.m, L.down, L.down_t, r.y)

    def moe(self, L, x, out):
        """Qwen3-MoE block on rows x (R, D) into out (R, D), as Hugging Face computes it by default (transformers 5,
        experts_implementation "grouped_mm"): router logits in bf16, softmax, top_k and renormalization in float32, weights back to bf16;
        the gated MLP of every token-expert pair in bf16 through grouped products, its output times its weight in bf16; the top_k
        outputs of a row summed in float32 and rounded once (sum over the slots).  Sparse: the grouped products run on the R * top_k
        pairs sorted by expert, so an expert without rows costs nothing and its weights are not read.  Fixed shapes and no host
        synchronization: the decode step captures it in a CUDA graph."""
        a = self.a
        R, k = x.shape[0], a.top_k
        logits = torch.mm(x, L.router_t)                                          # (R, experts) bf16
        tv, ti = torch.softmax(logits, -1, dtype=torch.float32).topk(k, -1)
        if a.norm_topk:
            tv = tv / tv.sum(-1, keepdim=True)
        tw = tv.to(x.dtype)
        fe = ti.reshape(-1)                                                       # expert of pair r * k + s
        order = torch.argsort(fe, stable=True)                                    # pairs sorted by expert
        counts = torch.zeros(a.experts, dtype=torch.int32, device=x.device).scatter_add_(0, fe, torch.ones_like(fe, dtype=torch.int32))
        offs = torch.cumsum(counts, 0, dtype=torch.int32)
        xs = x.index_select(0, order // k)
        gu = torch._grouped_mm(xs, L.gu_t, offs=offs)                             # (R k, 2 M)
        m = torch.empty(R * k, a.M, dtype=x.dtype, device=x.device)
        lc.gate(gu, m)
        ys = torch._grouped_mm(m, L.down_t, offs=offs)                            # (R k, D), sorted pairs
        ys = ys * tw.reshape(-1).index_select(0, order)[:, None]
        pos = torch.empty_like(order).scatter_(0, order, torch.arange(R * k, device=x.device))   # pair -> its row in ys
        torch.sum(ys.index_select(0, pos).view(R, k, a.D), 1, out=out)           # pair order (row, slot); float32 sum, one rounding

    def head(self, x, out=None):
        """Logits of the final-normed rows x: x W_head^T, then Gemma 2's final soft cap in bf16 as transformers computes it."""
        z = torch.mm(x, self.lm_t, out=out)
        cap = self.a.final_softcap
        if cap:
            z.copy_(torch.tanh(z / cap) * cap)
        return z

    def first_norm(self, h, r, li=0):
        if self.pre:
            self.combine(h, None, r.x, self.w.layers[li].norm_attn, 0)

    def final_norm(self, h, r):
        """After the last layer r.x holds norm(h) on pre-norm models; post-norm models compute it here."""
        if not self.pre:
            self.combine(h, None, r.x, self.w.norm, 0)
        return r.x

    def layer_input(self, h, r):
        return r.x if self.pre else h


class RowBuffers:
    __slots__ = ("x", "y", "P", "O", "gu", "m")

    def __init__(self, x, y, P, O, gu, m):
        self.x, self.y, self.P, self.O, self.gu, self.m = x, y, P, O, gu, m

    def slice(self, R):
        return RowBuffers(self.x[:R], self.y[:R], self.P[:R], self.O[:R], None if self.gu is None else self.gu[:R], None if self.m is None else self.m[:R])
