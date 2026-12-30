"""Plane frequencies of a model, from transformers' own rotary module, so that YaRN and scaled tables are the reference's."""
import torch
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from lofar.model.spec import snapshot


def planes(repo, yarn=0.0, train=None, yarn_attn=None, device="cuda"):
    """(inverse wavelengths (P,) float32, attention scaling).  yarn: zero-shot YaRN factor with training length `train`."""
    import json
    raw = json.load(open(snapshot(repo) + "config.json"))
    if raw.get("model_type") == "jet_nemotron":       # custom code that transformers 5 cannot load: its RoPE is Llama's, built from config.json
        from transformers import LlamaConfig
        cfg = LlamaConfig(hidden_size=raw["hidden_size"], num_attention_heads=raw["num_attention_heads"],
                          num_key_value_heads=raw["num_key_value_heads"], head_dim=raw["hidden_size"] // raw["num_attention_heads"],
                          rope_theta=float(raw["rope_theta"]), max_position_embeddings=raw["max_position_embeddings"])
    else:
        cfg = AutoConfig.from_pretrained(snapshot(repo))
    if getattr(cfg, "head_dim", None) is None:
        cfg.head_dim = cfg.hidden_size // cfg.num_attention_heads
    if cfg.model_type == "olmo_hybrid" and (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta") is None:
        if yarn:                                  # Olmo Hybrid after its long-context stage: no RoPE; every plane of frequency 0 rotates
            raise ValueError(f"{repo}: the model has no RoPE")      # nothing, so the plain method is the model's own attention
        return torch.zeros(cfg.head_dim // 2, device=device), 1.0
    if yarn:
        scaled = (getattr(cfg, "rope_scaling", None) or getattr(cfg, "rope_parameters", None) or {}).get("rope_type", "default")
        if scaled != "default":
            raise ValueError(f"{repo}: YaRN would replace the model's own {scaled} frequencies")
        theta = (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta") or getattr(cfg, "rope_theta", None) or 10000.0
        cfg.rope_scaling = {"rope_type": "yarn", "factor": float(yarn), "original_max_position_embeddings": train, "rope_theta": theta,
                            **({"attention_factor": float(yarn_attn)} if yarn_attn is not None else {})}
        cfg.rope_theta = theta
    r = LlamaRotaryEmbedding(config=cfg).to(device)
    return r.inv_freq.float(), float(r.attention_scaling)
