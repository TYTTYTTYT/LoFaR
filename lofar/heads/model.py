"""A differentiable forward of the dense decoders the engine serves (Qwen3, Llama-3, OLMo-2) in plain torch with FlexAttention, for
head analysis: DuoAttention's gate training needs gradients through every layer and the engine computes none.  Weights come from the
engine's loader (lofar.model.weights, safetensors straight to the GPU), RoPE planes from lofar.model.rope (Llama-3.1's scaled
frequencies included), RMSNorm rounding and QK-norm as the architecture says, so the numbers match the engine within bf16 noise
(tests/test_heads.py).  Every weight is frozen; gradients flow only to what a caller mixes into the attention (DuoAttention's gates).

A layer is project(li, x) -> q (1, H, T, d), k and v (1, Hk, T, d) after RoPE, then finish(li, x, o) with the attention output
o (1, H, T, d): output projection, residual, MLP.  layer(li, x, attend) runs both around attend(li, q, k, v); full_attend is plain
causal attention.  Masks are FlexAttention block masks (128-token blocks), cached per (kind, length, parameters)."""
import functools

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint

BF = torch.bfloat16
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
_flex = torch.compile(flex_attention)          # automatic dynamic shapes: one recompile when the length first changes


def causal(b, h, q, k):
    return q >= k


def streaming(sink, recent):
    """Token-level Lambda mask (DuoAttention's sdpa variant): the first `sink` keys and the last `recent` keys of every query."""
    def mod(b, h, q, k):
        return (q >= k) & ((k < sink) | (q - k < recent))
    return mod


def block_streaming(sink_blocks, local_blocks, block=128):
    """DuoAttention's training default (Block-Sparse-Attention's streaming mode, block 128): every query block sees the first
    `sink_blocks` key blocks and the last `local_blocks` key blocks up to its own, causal inside; sink 128 and recent 256 tokens give
    1 and 2 blocks."""
    def mod(b, h, q, k):
        return (q >= k) & ((k // block < sink_blocks) | (q // block - k // block < local_blocks))
    return mod


def sink(n):
    """The first `n` keys only (attention sinks)."""
    def mod(b, h, q, k):
        return (q >= k) & (k < n)
    return mod


def within(dist):
    """Keys at most `dist` positions behind the query (LoFaR's recent field for dist = L_c)."""
    def mod(b, h, q, k):
        return (q >= k) & (q - k <= dist)
    return mod


MASKS = {"causal": lambda: causal, "streaming": streaming, "block_streaming": block_streaming, "sink": sink, "within": within}


class HeadModel:
    def __init__(self, model, device="cuda"):
        from lofar.model.registry import entry
        from lofar.model.rope import planes
        from lofar.model.weights import load_weights
        self.name, self.device = model, device
        self.entry = entry(model)
        self.w = load_weights(self.entry.repo, device)
        self.a = self.w.arch
        assert not self.a.moe, "dense models only"
        if self.a.norm_order not in ("pre", "post") or self.a.sliding or self.a.attn_softcap:
            raise NotImplementedError(f"{model}: head analysis covers pre / post norm models without sliding layers or soft caps")
        inv, self.rope_scale = planes(self.entry.repo, device=device)
        self.inv = inv.to(device)
        self.scale = self.a.d ** -0.5
        self.masks = {}

    # ---- pieces ----------------------------------------------------------------------------------------------------------------------
    def rms(self, x, w):
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.a.eps)
        return (w * y).to(BF) if self.a.norm_single else w * y.to(BF)

    @functools.lru_cache(maxsize=8)
    def rope(self, T):
        f = torch.arange(T, device=self.device, dtype=torch.float32)[:, None] * self.inv[None]
        emb = torch.cat([f, f], -1)
        return (emb.cos() * self.rope_scale).to(BF), (emb.sin() * self.rope_scale).to(BF)

    @staticmethod
    def rotate(x, cos, sin):                         # x (1, heads, T, d); rotate_half pairing (dims j, j + d/2)
        h = x.shape[-1] // 2
        r = torch.cat([-x[..., h:], x[..., :h]], -1)
        return x * cos + r * sin

    def mask(self, kind, T, *args):
        key = (kind, T) + args
        if key not in self.masks:
            # compiled mask construction past 32k: the eager one evaluates the mask on every (query, key) pair at once (T^2 booleans)
            self.masks[key] = create_block_mask(MASKS[kind](*args), None, None, T, T, device=self.device, _compile=T > 32768)
        return self.masks[key]

    def attention(self, q, k, v, kind="causal", *args, lse=False):
        """FlexAttention under a mask of MASKS; lse=True also returns the natural-log log-sum-exp (1, H, T) in float32."""
        return _flex(q, k, v, block_mask=self.mask(kind, q.shape[2], *args), scale=self.scale, enable_gqa=True, return_lse=lse)

    def full_attend(self, li, q, k, v):
        return self.attention(q, k, v)

    # ---- the forward -------------------------------------------------------------------------------------------------------------------
    def embed(self, ids):
        return self.w.embed[torch.as_tensor(ids, device=self.device)]

    def project(self, li, x):
        a, L = self.a, self.w.layers[li]
        T = x.shape[0]
        h = self.rms(x, L.norm_attn) if a.norm_order == "pre" else x
        q, k, v = (h @ L.qkv.T).split([a.H * a.d, a.Hk * a.d, a.Hk * a.d], -1)
        if a.qk_norm == "whole":
            q, k = self.rms(q, L.q_norm), self.rms(k, L.k_norm)
        q, k, v = (t.view(T, -1, a.d).transpose(0, 1)[None] for t in (q, k, v))
        if a.qk_norm == "head":
            q, k = self.rms(q, L.q_norm), self.rms(k, L.k_norm)
        cos, sin = self.rope(T)
        return self.rotate(q, cos, sin), self.rotate(k, cos, sin), v

    def finish(self, li, x, o):
        a, L = self.a, self.w.layers[li]
        o = o[0].transpose(0, 1).reshape(x.shape[0], a.H * a.d) @ L.o.T
        x = x + (o if a.norm_order == "pre" else self.rms(o, L.norm_attn))
        h = self.rms(x, L.norm_mlp) if a.norm_order == "pre" else x
        g, u = (h @ L.gu.T).chunk(2, -1)
        m = (F.silu(g) * u) @ L.down.T
        return x + (m if a.norm_order == "pre" else self.rms(m, L.norm_mlp))

    def layer(self, li, x, attend):
        return self.finish(li, x, attend(li, *self.project(li, x)))

    def forward(self, ids, attend=None, grad_ckpt=False, layers=None):
        """Hidden states after the last layer (T, D), before the final norm.  `layers`: run only the first n layers."""
        attend = attend or self.full_attend
        x = self.embed(ids)
        for li in range(layers or self.a.layers):
            if grad_ckpt and torch.is_grad_enabled():
                x = checkpoint(self.layer, li, x, attend, use_reentrant=False)
            else:
                x = self.layer(li, x, attend)
        return x

    def final_norm(self, hidden):
        return self.rms(hidden, self.w.norm)

    def logits(self, hidden):
        return self.final_norm(hidden) @ self.w.lm_head.T

    def nll(self, ids, chunk=4096):
        """Per-position negative log-likelihood of ids[1:] (float32), the engine's teacher-forced quantity; logits in row chunks."""
        with torch.no_grad():
            h = self.forward(ids[:-1])
            tgt = torch.as_tensor(ids[1:], device=self.device)
            return torch.cat([F.cross_entropy(self.logits(h[i:i + chunk]).float(), tgt[i:i + chunk], reduction="none")
                              for i in range(0, h.shape[0], chunk)])
