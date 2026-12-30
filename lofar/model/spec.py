"""What the engine needs to know about a model, read from its config.json and weight names.

Every family handled here is the same decoder with four switches: where the layer norms sit (pre / post), whether q and k
are normalized (none / per head / over the whole projection), the head counts, and whether the MLP is one gated MLP or a
mixture of experts (Qwen3-MoE: a router picks top_k of `experts` gated MLPs per token, every layer).  A family with a different
block shape raises here, in one place, instead of producing wrong numbers later."""
import dataclasses
import json
import os

from lofar.paths import HF, hf_snapshot

HF_CACHE = HF
SINGLE_ROUND_NORM = {"olmo2", "gemma2", "olmo_hybrid", "jet_nemotron"}


def _allow_jet_layer_types():
    """transformers 5 validates config.layer_types against its own names, and AutoTokenizer reads the config: Jet-Nemotron's layer types
    (jet, swa, attn) are added to the allowed names so that its tokenizer loads (no effect on any other model)."""
    try:
        import transformers.configuration_utils as cu
    except ImportError:
        return
    if hasattr(cu, "ALLOWED_LAYER_TYPES"):
        cu.ALLOWED_LAYER_TYPES = tuple(dict.fromkeys(tuple(cu.ALLOWED_LAYER_TYPES) + ("jet", "swa", "attn")))


_allow_jet_layer_types()


@dataclasses.dataclass(frozen=True)
class Arch:
    family: str                 # config.model_type
    D: int                      # hidden size
    M: int                      # MLP width
    H: int                      # query heads
    Hk: int                     # key / value heads
    d: int                      # head dimension
    layers: int
    vocab: int
    theta: float                # RoPE base
    eps: float                  # RMSNorm epsilon
    norm_order: str             # "pre": norm(h) -> attn, norm(h) -> mlp; "post": attn -> norm, mlp -> norm; "sandwich" (Gemma 2): both
    qk_norm: str                # "none" | "head" | "whole"
    norm_single: bool           # RMSNorm rounds once: (weight * x).to(bf16); else weight * x.to(bf16), which rounds twice.  tests/test_bits.py
    window: int                 # config.max_position_embeddings (the training length may differ, see registry)
    eos: tuple = ()
    rope_type: str = "default"  # config rope scaling: llama3 models carry scaled frequencies of their own
    experts: int = 0            # mixture of experts: experts per layer (0: a dense MLP of width M)
    top_k: int = 0              # experts per token
    norm_topk: bool = True      # the top_k router probabilities renormalized to sum 1
    act: str = "silu"           # MLP activation: "silu", or "gelu_tanh" (Gemma 2's gelu_pytorch_tanh)
    norm_plus_one: bool = False # RMSNorm multiplies by 1 + weight in float32 (Gemma 2); the weights are stored as that float32 vector
    embed_scale: bool = False   # the embedding times sqrt(D), the factor rounded to bf16 (Gemma 2)
    attn_softcap: float = 0.0   # attention scores s -> cap tanh(s / cap) (Gemma 2: 50); 0: none
    final_softcap: float = 0.0  # logits z -> cap tanh(z / cap) (Gemma 2: 30); 0: none
    q_scale: float = 0.0        # softmax scale when it is not d^-0.5 (Gemma 2: query_pre_attn_scalar^-0.5); 0: d^-0.5
    sliding: tuple = ()         # layers with sliding-window attention (Gemma 2: the even layers); they never see keys further back than
    sliding_window: int = 0     # sliding_window - 1 tokens, keep plain RoPE under every method, and store only that window
    gdn: tuple = ()             # Gated DeltaNet layers (Olmo Hybrid: three of every four): no keys, a recurrent state per sequence; a
    gdn_dims: tuple = ()        # method changes the attention layers only.  (key heads, value heads, key dim, value dim, conv kernel,
                                # negative eigenvalues allowed)
    nope: bool = False          # the attention layers carry no position (Olmo Hybrid after its long-context stage: RoPE dropped)
    qkv_bias: bool = False      # q, k and v projections with a bias (Jet-Nemotron, Qwen2.5-style attention)

    @property
    def moe(self):
        return self.experts > 0

    @property
    def rep(self):
        return self.H // self.Hk

    @property
    def kv_bytes_per_token(self):
        return 2 * self.attn_layers * self.Hk * self.d * 2

    @property
    def scale(self):
        return self.q_scale or self.d ** -0.5

    def is_sliding(self, li):
        return li in self.sliding

    def is_gdn(self, li):
        return li in self.gdn

    @property
    def attn_layers(self):
        """Layers with attention (and keys): all but the Gated DeltaNet ones."""
        return self.layers - len(self.gdn)


def snapshot(repo):
    """Local snapshot directory (trailing slash) of a Hugging Face model, at its pinned revision when sources.py pins one.  "repo@rev": that
    revision (a branch or a commit), for models that differ only in their checkpoint (Olmo Hybrid's training stages)."""
    from lofar.sources import MODEL_REVISIONS
    repo, _, rev = repo.partition("@")
    return hf_snapshot(repo, "model", rev or MODEL_REVISIONS.get(repo)).rstrip("/") + "/"


def weight_map(root):
    """{weight name: file}."""
    idx = os.path.join(root, "model.safetensors.index.json")
    if os.path.exists(idx):
        return json.load(open(idx))["weight_map"]
    return {k: "model.safetensors" for k in _single_file_names(os.path.join(root, "model.safetensors"))}


def _single_file_names(path):
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        return list(f.keys())


def weight_shape(root, name, files):
    from safetensors import safe_open
    with safe_open(os.path.join(root, files[name]), framework="pt") as f:
        return f.get_slice(name).get_shape()


def read_arch(repo):
    root = snapshot(repo)
    c = json.load(open(os.path.join(root, "config.json")))
    files = weight_map(root)
    types = c.get("layer_types") or []
    gdn = tuple(i for i, t in enumerate(types) if t == "linear_attention") if c["model_type"] == "olmo_hybrid" else ()
    if c["model_type"] == "jet_nemotron":             # Jet-Nemotron: its JetBlocks take the place of the Gated DeltaNet layers (keyless, a state
        gdn = tuple(i for i, t in enumerate(types) if t == "jet")                # per sequence; lofar/engine/jet.py)
    first = next(i for i in range(c["num_hidden_layers"]) if i not in gdn)    # the block shape is read from an attention layer
    p = f"model.layers.{first}."
    moe = p + "mlp.gate.weight" in files and p + "mlp.experts.0.gate_proj.weight" in files
    mlp = ("mlp.gate.weight", "mlp.experts.0.gate_proj.weight", "mlp.experts.0.up_proj.weight", "mlp.experts.0.down_proj.weight") if moe else \
        ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
    needed = [p + s for s in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight") + mlp]
    missing = [n for n in needed if n not in files]
    if missing:
        raise ValueError(f"{repo}: not the supported decoder block, missing {missing}")
    if moe:
        if c.get("decoder_sparse_step", 1) != 1 or c.get("mlp_only_layers"):
            raise ValueError(f"{repo}: dense layers between the MoE layers are not implemented")
        if c.get("shared_expert_intermediate_size") or p + "mlp.shared_expert.gate_proj.weight" in files:
            raise ValueError(f"{repo}: shared experts are not implemented")
    act = c.get("hidden_activation") or c.get("hidden_act")
    if act != "silu" and not (act == "gelu_pytorch_tanh" and c.get("model_type") == "gemma2"):
        raise ValueError(f"{repo}: activation {act} is not implemented for {c.get('model_type')} (GeLU-tanh: Gemma 2 only)")
    qkv_bias = p + "self_attn.q_proj.bias" in files
    if c.get("mlp_bias") or (qkv_bias and c["model_type"] != "jet_nemotron") or p + "self_attn.o_proj.bias" in files:
        raise ValueError(f"{repo}: bias terms are implemented for Jet-Nemotron's q, k and v projections only")
    D, H = c["hidden_size"], c["num_attention_heads"]
    Hk = c.get("num_key_value_heads") or H
    d = c.get("head_dim") or D // H
    if p + "pre_feedforward_layernorm.weight" in files and p + "post_feedforward_layernorm.weight" in files:
        norm_order = "sandwich"
    elif p + "post_feedforward_layernorm.weight" in files:
        norm_order = "post"
    elif p + "input_layernorm.weight" in files:
        norm_order = "pre"
    else:
        raise ValueError(f"{repo}: unknown norm placement")
    qk_norm = "none"
    if p + "self_attn.q_norm.weight" in files:
        n = weight_shape(root, p + "self_attn.q_norm.weight", files)[0]
        qk_norm = "head" if n == d else ("whole" if n == H * d else None)
        if qk_norm is None:
            raise ValueError(f"{repo}: q_norm of size {n}")
    eos = c.get("eos_token_id")
    rope = c.get("rope_scaling") or c.get("rope_parameters") or {}
    moe_kw = dict(experts=c["num_experts"], top_k=c["num_experts_per_tok"], norm_topk=bool(c.get("norm_topk_prob", True))) if moe else {}
    M = c["moe_intermediate_size"] if moe else c["intermediate_size"]     # the width of one expert, or of the dense MLP
    g2 = {}
    if c["model_type"] == "gemma2":
        n = c["num_hidden_layers"]
        types = c.get("layer_types") or ["sliding_attention" if (i + 1) % 2 else "full_attention" for i in range(n)]   # as transformers
        g2 = dict(act="gelu_tanh", norm_plus_one=True, embed_scale=True, attn_softcap=float(c.get("attn_logit_softcapping") or 0.0),
                  final_softcap=float(c.get("final_logit_softcapping") or 0.0), q_scale=float(c["query_pre_attn_scalar"]) ** -0.5,
                  sliding=tuple(i for i, t in enumerate(types) if t == "sliding_attention"), sliding_window=int(c["sliding_window"]))
    if gdn and c["model_type"] == "olmo_hybrid":  # Olmo Hybrid: Gated DeltaNet layers (pre-norm) between OLMo-3 attention layers (post-norm)
        g2 = dict(gdn=gdn, gdn_dims=(c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"],
                                     c["linear_conv_kernel_dim"], bool(c.get("linear_allow_neg_eigval"))),
                  nope=(c.get("rope_parameters") or {}).get("rope_theta", 0) is None)
    if c["model_type"] == "jet_nemotron":
        jc, ec = c["efficient_attention_config"]["jet"], c["efficient_attention_config"]["swa"]
        Kd = jc["head_dim"]
        Vd = int(round(Kd * float(jc["expand_v"])))
        g2 = dict(gdn=gdn, gdn_dims=(jc["num_heads"], jc["num_heads"], Kd, Vd, jc["conv_size"], False),
                  sliding=tuple(i for i, t in enumerate(types) if t == "swa"), sliding_window=int(ec["window_size"]))
    return Arch(**moe_kw, **g2, qkv_bias=qkv_bias, rope_type=rope.get("rope_type") or rope.get("type") or "default", family=c["model_type"], D=D, M=M, H=H, Hk=Hk, d=d, layers=c["num_hidden_layers"], vocab=c["vocab_size"],
                theta=float(c.get("rope_theta") or (c.get("rope_parameters") or {}).get("rope_theta") or 10000.0),
                eps=float(c.get("rms_norm_eps", 1e-6)), norm_order=norm_order, qk_norm=qk_norm, norm_single=c["model_type"] in SINGLE_ROUND_NORM,
                window=c.get("max_position_embeddings", 0), eos=tuple(eos) if isinstance(eos, list) else ((eos,) if eos is not None else ()))
