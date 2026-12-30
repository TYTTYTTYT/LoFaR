"""DPE's key-dimension statistics for a model without a released mask (Qwen3, OLMo-2, Gemma-2), in the layout of the released files
(qk_2_norm_selected_dim.pt: (texts, segments, layers, query heads, planes)), so that the DPE scheme's --dpe-topk selection reads it as
it reads Llama-3's.  Per plane j (dims j and j + d/2, the rotate_half pairing of Hugging Face and of the released masks) and per
segment of a text: the mean 2-norm of the query plane times the mean 2-norm of the key plane of the query head's key head.  A plane's
norm does not change under rotation, so the pre-RoPE projections (after the model's QK-norm, if it has one) are read.

    CUDA_VISIBLE_DEVICES=0 python tools/dpe_dims.py --model qwen3-8b            # -> $LOFAR_DATA/dpe/qwen3-8b/qk_2_norm_selected_dim.pt
    CUDA_VISIBLE_DEVICES=0 python tools/dpe_dims.py --model olmo2-7b-instruct

Texts: the PG19 streams of the perplexity runs (texts 0, 1, 2), the model's native window each, in 10 equal segments."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lofar.eval.benchmarks import perplexity as pp  # noqa: E402
from lofar.model.registry import entry  # noqa: E402
from lofar.model.spec import snapshot  # noqa: E402
from lofar.paths import DATA  # noqa: E402


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--texts", type=int, default=3)
    p.add_argument("--segments", type=int, default=10)
    p.add_argument("--tokens", type=int, default=0, help="tokens per text; default: the native window")
    p.add_argument("--out", default="")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    e = entry(a.model)
    tok = AutoTokenizer.from_pretrained(snapshot(e.repo))
    model = AutoModelForCausalLM.from_pretrained(snapshot(e.repo), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    cfg = model.config
    H, Hk = cfg.num_attention_heads, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    nL, T, S = cfg.num_hidden_layers, a.tokens or e.train, a.segments
    seg = T // S
    out = torch.zeros(a.texts, S, nL, H, d // 2)
    cur = {}                                         # layer -> {"q": (S, H, d/2) mean plane norms, "k": (S, Hk, d/2)}

    def plane_means(x, heads):                       # x (1, T, heads * d) or (1, T, heads, d) -> (S, heads, d/2)
        x = x.reshape(T, heads, d).float()
        n = (x[..., : d // 2] ** 2 + x[..., d // 2:] ** 2).sqrt()
        return n[: seg * S].view(S, seg, heads, d // 2).mean(1)

    hooks = []
    for li, layer in enumerate(model.model.layers):
        att = getattr(layer, "self_attn", None)
        if att is None:                              # a Gated DeltaNet layer of a hybrid (Olmo Hybrid): no RoPE, zeros (the scheme never reads them)
            continue
        qm = getattr(att, "q_norm", None) or att.q_proj
        km = getattr(att, "k_norm", None) or att.k_proj
        hooks.append(qm.register_forward_hook(lambda m, i, o, li=li: cur.setdefault(li, {}).__setitem__("q", plane_means(o, H))))
        hooks.append(km.register_forward_hook(lambda m, i, o, li=li: cur.setdefault(li, {}).__setitem__("k", plane_means(o, Hk))))
    rep = H // Hk
    for t in range(a.texts):
        ids = pp.stream_ids(tok, T, t)[:T]
        cur.clear()
        model(torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
        for li in range(nL):
            if li not in cur:
                continue
            q, k = cur[li]["q"], cur[li]["k"].repeat_interleave(rep, dim=1)
            out[t, :, li] = q * k
        print(f"[dpe] {a.model}: text {t} done ({T} tokens)", flush=True)
    for h in hooks:
        h.remove()
    path = a.out or os.path.join(DATA, "dpe", a.model, "qk_2_norm_selected_dim.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(out, path)
    print(f"[dpe] {tuple(out.shape)} -> {path}; mean {out.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
