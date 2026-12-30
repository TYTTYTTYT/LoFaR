"""Operation by operation: the same input through the reference's tensor operations and through the fused kernels; how many bf16 values
differ, and by how many units in the last place.  Shows which step of a layer is not bit-identical.
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_bits.py --model olmo2-7b-instruct"""
import argparse
import numpy as np, torch
from transformers import AutoModelForCausalLM
from lofar.model.spec import snapshot
from lofar.engine.engine import Engine
from lofar.kernels import attn, lc
from lofar.model.registry import entry

p = argparse.ArgumentParser(); p.add_argument("--model", default="olmo2-7b-instruct"); p.add_argument("--arena", type=float, default=2.0); a = p.parse_args()
model = AutoModelForCausalLM.from_pretrained(snapshot(entry(a.model).repo), dtype=torch.bfloat16, device_map="cuda").eval()
Identity = torch.nn.Identity


def rotate_half(x):
    n = x.shape[-1] // 2
    return torch.cat((-x[..., n:], x[..., :n]), dim=-1)


def norm(at, name):
    return getattr(at, name, None) or Identity()


if not hasattr(model.model.layers[0], "input_layernorm"):       # post-norm layer: the norms folded into the projections, as the engine packs them
    Seq = torch.nn.Sequential
    for L in model.model.layers:
        at = L.self_attn
        at.q_proj, at.k_proj = Seq(at.q_proj, at.q_norm), Seq(at.k_proj, at.k_norm)
        at.q_norm, at.k_norm = Identity(), Identity()
        at.o_proj = Seq(at.o_proj, L.post_attention_layernorm)
        L.mlp = Seq(L.mlp, L.post_feedforward_layernorm)
        L.input_layernorm = L.post_attention_layernorm = L.post_feedforward_layernorm = Identity()
torch.cuda.empty_cache()                      # what loading the reference left reserved; a large model needs it for the engine's copy
eng = Engine(a.model, arena_gb=a.arena)
A = eng.a
BF = torch.bfloat16


TOLERATED = 1.0                     # percent of values: packed matrix products round a few values differently from one product per matrix


def bits(name, o, n):
    o, n = o.reshape(-1), n.reshape(-1)
    d = o != n
    assert 100 * d.float().mean().item() < TOLERATED, f"{name}: {100 * d.float().mean().item():.2f}% of the values differ"
    u = (o.float() - n.float()).abs()
    ulp = 2.0 ** (torch.floor(torch.log2(o.float().abs().clamp(min=1e-30))) - 7)
    print(f"  {name:28s} differ {100 * d.float().mean().item():6.2f}%   max {float((u / ulp).max()):.1f} ulp", flush=True)


torch.manual_seed(0)
R_, T = 64, 512
ids = torch.randint(1000, 20000, (R_,), device="cuda")
h = model.model.embed_tokens(ids)
for li in (0, 7):
    L = model.model.layers[li]; at = L.self_attn; W = eng.w.layers[li]
    print(f"layer {li}")
    x_old = L.input_layernorm(h)
    r = eng.rows(R_)
    h1 = h.clone()
    if eng.pre:
        eng.combine(h1, None, r.x, W.norm_attn, 0)
        bits("input norm", x_old, r.x)
    x_new = r.x if eng.pre else h1
    P = torch.mm(x_new, W.qkv_t)
    q_o = at.q_proj[0](x_old) if isinstance(at.q_proj, torch.nn.Sequential) else at.q_proj(x_old)
    bits("q projection (packed vs own)", q_o, P[:, :A.H * A.d])
    q_old = norm(at, "q_norm")(at.q_proj(x_old).view(R_, A.H, A.d)); k_old = norm(at, "k_norm")(at.k_proj(x_old).view(R_, A.Hk, A.d)); v_old = at.v_proj(x_old).view(R_, A.Hk, A.d)
    c2, s2 = model.model.rotary_emb(h[None], torch.arange(T, device="cuda")[None])    # what the attention of this family receives
    c2, s2 = c2[0], s2[0]
    cb, sb = c2[:, :A.d // 2].contiguous(), s2[:, :A.d // 2].contiguous()
    pos = torch.arange(R_, device="cuda", dtype=torch.int32) + 100
    qr_old = (q_old * c2[pos.long()][:, None] + rotate_half(q_old) * s2[pos.long()][:, None]).to(BF)    # float32 tables: rounded here, once
    kr_old = (k_old * c2[pos.long()][:, None] + rotate_half(k_old) * s2[pos.long()][:, None]).to(BF)
    slot = torch.zeros(R_, device="cuda", dtype=torch.int32)
    q_new = torch.empty(1, T, A.H, A.d, device="cuda", dtype=BF); k_new = torch.empty(1, T, A.Hk, A.d, device="cuda", dtype=BF); v_new = torch.empty(1, T, A.Hk, A.d, device="cuda", dtype=BF)
    lc.qkv(P, slot, pos, W.q_norm, W.k_norm, A.H, A.Hk, A.d, eng.norm_mode, int(A.norm_single), A.eps, [q_new, k_new, v_new], [cb.float(), cb.float(), None], [sb.float(), sb.float(), None], [None] * 3, [None] * 3, [None] * 3,
           [0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0])
    bits("q norm + rope", qr_old, q_new[0, pos.long()])
    bits("k norm + rope", kr_old, k_new[0, pos.long()])
    bits("v", v_old, v_new[0, pos.long()])
    o = torch.randn(R_, A.H * A.d, device="cuda").to(BF) * 0.1
    y_old = at.o_proj(o)
    y_raw = torch.mm(o, W.o_t)
    h_old = h + y_old
    r2 = eng.rows(R_); h2 = h.clone()
    if eng.pre:
        eng.combine(h2, y_raw, r2.x, W.norm_mlp, 0)
        bits("o proj", y_old, y_raw)
        bits("h + o", h_old, h2)
        bits("norm before mlp", L.post_attention_layernorm(h_old), r2.x)
        xm_old, xm_new = L.post_attention_layernorm(h_old), r2.x
    else:
        eng.combine(h2, y_raw, None, W.norm_attn, 1)
        bits("h + norm(o proj)", h_old, h2)
        xm_old, xm_new = h_old, h2
    m = L.mlp[0] if isinstance(L.mlp, torch.nn.Sequential) else L.mlp
    if A.moe:                                    # router, the experts it picks, and the whole block (grouped products vs one per expert)
        bits("router logits", m.gate(xm_old)[0], torch.mm(xm_new, W.router_t))
        _, _, idx_old = m.gate(xm_old)
        p_new = torch.softmax(torch.mm(xm_new, W.router_t), -1, dtype=torch.float32)
        same = (p_new.topk(A.top_k, -1)[1].sort(-1).values == idx_old.sort(-1).values).all(-1).float().mean().item()
        print(f"  {'experts picked':28s} same set in {100 * same:.1f}% of the rows", flush=True)
        z_new = torch.empty(R_, A.D, device="cuda", dtype=BF)
        eng.moe(W, xm_new, z_new)
        bits("MoE block", m(xm_old[None])[0], z_new)
        h = h_old
        continue
    g_o, u_o = m.gate_proj(xm_old), m.up_proj(xm_old)
    gu = torch.mm(xm_new, W.gu_t)
    bits("gate | up projection", torch.cat([g_o, u_o], 1), gu)
    prod_old = m.act_fn(g_o) * u_o
    out = torch.empty(R_, A.M, device="cuda", dtype=BF)
    lc.gate(gu, out)
    bits("silu(gate) * up", prod_old, out)
    z_old = m.down_proj(prod_old)
    z_new = torch.mm(out, W.down_t)
    bits("down projection", z_old, z_new)
    h = h_old
