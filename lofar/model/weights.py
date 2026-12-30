"""Weights of one model on the GPU, packed for the fused layer: q, k, v in one matrix, gate and up in another, so that each
layer needs fewer matrix products.  Read directly from the safetensors shards; Hugging Face's model class is only used by the
tests as the reference."""
import collections
import concurrent.futures as cf
import dataclasses
import os
import re

import torch
from safetensors import safe_open

from lofar.model.spec import Arch, read_arch, snapshot, weight_map

BF = torch.bfloat16
DROP_CACHE = os.environ.get("LOFAR_DROP_PAGE_CACHE") == "1"   # drop each shard's page cache once it is on the GPUs (a model larger
                                                                   # than the host's memory, e.g. Qwen3-235B)


@dataclasses.dataclass
class Layer:
    qkv: torch.Tensor           # ((H + 2 Hk) d, D)
    o: torch.Tensor             # (D, H d)
    gu: torch.Tensor            # (2 M, D); MoE: (experts, 2 M, D), gate then up of each expert
    down: torch.Tensor          # (D, M); MoE: (experts, D, M)
    norm_attn: torch.Tensor     # pre: input_layernorm; post: post_attention_layernorm
    norm_mlp: torch.Tensor      # pre: post_attention_layernorm (before the MLP); post: post_feedforward_layernorm
    q_norm: torch.Tensor = None
    k_norm: torch.Tensor = None
    router: torch.Tensor = None  # MoE: (experts, D)
    post_attn: torch.Tensor = None   # sandwich (Gemma 2): post_attention_layernorm, on the attention output; norm_attn is the input norm,
    post_mlp: torch.Tensor = None    # norm_mlp the pre_feedforward norm, post_mlp the post_feedforward norm on the MLP output
    gdn: "GDNWeights" = None         # a Gated DeltaNet layer (Olmo Hybrid): its mixer; qkv and o are None, norm_attn is its input norm
                                     # and norm_mlp the norm before its MLP (pre-norm, whatever the attention layers do)
    qkv_b: torch.Tensor = None       # ((H + 2 Hk) d,): bias of the q, k, v projections (Jet-Nemotron)


@dataclasses.dataclass
class GDNWeights:
    proj: torch.Tensor          # (2 Kd + 2 Vd + 2 Hv, D): q, k, v, g (output gate), a (decay), b (beta) projections in one matrix
    conv: tuple                 # weights (dim, 1, kernel) of the short convolutions of q, k, v
    A_log: torch.Tensor         # (Hv,)
    dt_bias: torch.Tensor       # (Hv,)
    o_norm: torch.Tensor        # (value head dim,): the gated RMSNorm of the output
    o: torch.Tensor             # (D, Vd)


@dataclasses.dataclass
class JetWeights:
    """A JetBlock (Jet-Nemotron): q, k (SiLU), v (dynamic convolution), g (output gate), a (decay), b (beta) projections in one matrix."""
    proj: torch.Tensor          # (2 Hk Kd + 2 Hv Vd + 2 Hv, D)
    A_log: torch.Tensor         # (Hv,)
    dt_bias: torch.Tensor       # (Hv,)
    gen_w1: torch.Tensor        # (D / reduction, D): the dynamic convolution's kernel generator, first linear map (no bias)
    gen_w2: torch.Tensor        # (Hv Vd kernel, D / reduction)
    gen_b2: torch.Tensor        # (Hv Vd kernel,)
    o_norm: torch.Tensor        # (Vd,)
    o: torch.Tensor             # (D, Hv Vd)


@dataclasses.dataclass
class Weights:
    arch: Arch
    embed: torch.Tensor         # (vocab, D)
    layers: list
    norm: torch.Tensor          # (D,)
    lm_head: torch.Tensor       # (vocab, D)


def load_weights(repo, device="cuda", threads=8, layer_device=None) -> Weights:
    """layer_device(li): the device of layer li, for a model spread over GPUs; the embedding sits with the first layer, the final norm
    and the head with the last.  Default: everything on `device`."""
    arch = read_arch(repo)
    root = snapshot(repo)
    files = weight_map(root)
    place = layer_device or (lambda li: torch.device(device))

    def where(name):
        if name.startswith("model.layers."):
            return str(place(int(name.split(".")[2])))
        return str(place(0 if name.startswith("model.embed") else arch.layers - 1))

    by_file = collections.defaultdict(lambda: collections.defaultdict(list))
    for name, f in files.items():
        by_file[f][where(name)].append(name)
    stacks = {}                                   # MoE: each layer's experts, allocated whole and filled tensor by tensor as they are read,
    if arch.moe:                                  # so that thousands of small expert tensors never sit in memory next to their copies
        for i in range(arch.layers):
            dev = place(i)
            stacks[i] = (torch.empty(arch.experts, 2 * arch.M, arch.D, dtype=BF, device=dev),
                         torch.empty(arch.experts, arch.D, arch.M, dtype=BF, device=dev))
    expert = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")

    def read(f):
        out = {}
        for d, names in by_file[f].items():
            with safe_open(os.path.join(root, f), framework="pt", device=d) as h:
                for n in names:
                    m = expert.match(n) if arch.moe else None
                    if m is None:
                        t = h.get_tensor(n)
                        out[n] = t.to(BF).float() if (arch.norm_plus_one and n.endswith("norm.weight")) else t.to(BF)   # bf16 first, as HF holds it
                        continue
                    gu, down = stacks[int(m[1])]
                    j, kind = int(m[2]), m[3]
                    dst = gu[j, :arch.M] if kind == "gate" else (gu[j, arch.M:] if kind == "up" else down[j])
                    dst.copy_(h.get_tensor(n))
        if DROP_CACHE:                            # the shard is on the GPUs now: let the kernel drop its pages, so that a model larger than
            fd = os.open(os.path.join(root, f), os.O_RDONLY)    # host memory streams through a few shards' worth of page cache
            try:
                torch.cuda.synchronize()
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        return out

    w = {}
    with cf.ThreadPoolExecutor(threads) as ex:
        for part in ex.map(read, by_file):
            w.update(part)
    pre = arch.norm_order == "pre"
    sandwich = arch.norm_order == "sandwich"
    if arch.norm_plus_one:                        # Gemma 2: RMSNorm multiplies by 1 + weight in float32; keep that vector (read as float32)
        for n in [n for n in w if n.endswith("norm.weight")]:
            w[n] = w[n].float() + 1.0

    layers = []
    for i in range(arch.layers):
        p = f"model.layers.{i}."
        if arch.is_gdn(i) and arch.family == "jet_nemotron":     # a JetBlock: input_layernorm -> mixer -> residual, post_attention_layernorm
            m = p + "self_attn."                                    # -> MLP -> residual (as the GDN layers below)
            g = m + "dynamic_conv1d.kernel_generator."
            layers.append(Layer(
                qkv=None, o=None,
                gu=torch.cat([w.pop(p + "mlp.gate_proj.weight"), w.pop(p + "mlp.up_proj.weight")]), down=w.pop(p + "mlp.down_proj.weight"),
                norm_attn=w.pop(p + "input_layernorm.weight"), norm_mlp=w.pop(p + "post_attention_layernorm.weight"),
                gdn=JetWeights(proj=torch.cat([w.pop(m + n + "_proj.weight") for n in ("q", "k", "v", "g", "a", "b")]),
                               A_log=w.pop(m + "A_log"), dt_bias=w.pop(m + "dt_bias"),
                               gen_w1=w.pop(g + "w1.weight"), gen_w2=w.pop(g + "w2.weight"), gen_b2=w.pop(g + "w2.bias"),
                               o_norm=w.pop(m + "o_norm.weight"), o=w.pop(m + "o_proj.weight"))))
            continue
        if arch.is_gdn(i):                        # Olmo Hybrid's Gated DeltaNet layer: input_layernorm -> mixer -> residual,
            m = p + "linear_attn."                # post_attention_layernorm -> MLP -> residual
            layers.append(Layer(
                qkv=None, o=None,
                gu=torch.cat([w.pop(p + "mlp.gate_proj.weight"), w.pop(p + "mlp.up_proj.weight")]), down=w.pop(p + "mlp.down_proj.weight"),
                norm_attn=w.pop(p + "input_layernorm.weight"), norm_mlp=w.pop(p + "post_attention_layernorm.weight"),
                gdn=GDNWeights(proj=torch.cat([w.pop(m + n + "_proj.weight") for n in ("q", "k", "v", "g", "a", "b")]),
                               conv=tuple(w.pop(m + n + "_conv1d.weight") for n in ("q", "k", "v")),
                               A_log=w.pop(m + "A_log"), dt_bias=w.pop(m + "dt_bias"), o_norm=w.pop(m + "o_norm.weight"),
                               o=w.pop(m + "o_proj.weight"))))
            continue
        if arch.moe:
            gu, down = stacks.pop(i)              # (experts, 2 M, D) gate then up, (experts, D, M) down
        else:
            gu, down = torch.cat([w.pop(p + "mlp.gate_proj.weight"), w.pop(p + "mlp.up_proj.weight")]), w.pop(p + "mlp.down_proj.weight")
        layers.append(Layer(
            qkv=torch.cat([w.pop(p + "self_attn.q_proj.weight"), w.pop(p + "self_attn.k_proj.weight"), w.pop(p + "self_attn.v_proj.weight")]),
            o=w.pop(p + "self_attn.o_proj.weight"),
            gu=gu,
            down=down,
            router=w.pop(p + "mlp.gate.weight", None) if arch.moe else None,
            norm_attn=w.pop(p + ("input_layernorm.weight" if pre or sandwich else "post_attention_layernorm.weight")),
            norm_mlp=w.pop(p + ("pre_feedforward_layernorm.weight" if sandwich else
                                ("post_attention_layernorm.weight" if pre else "post_feedforward_layernorm.weight"))),
            post_attn=w.pop(p + "post_attention_layernorm.weight") if sandwich else None,
            post_mlp=w.pop(p + "post_feedforward_layernorm.weight") if sandwich else None,
            q_norm=w.pop(p + "self_attn.q_norm.weight", None),
            k_norm=w.pop(p + "self_attn.k_norm.weight", None),
            qkv_b=torch.cat([w.pop(p + f"self_attn.{n}_proj.bias") for n in "qkv"]) if arch.qkv_bias else None))
    embed = w.pop("model.embed_tokens.weight")
    norm = w.pop("model.norm.weight")
    head = w.pop("lm_head.weight", None)
    head = head if head is not None else embed.to(norm.device)
    if arch.embed_scale:                          # Gemma 2: hidden = embed * sqrt(D) with the factor in bf16; the head keeps the plain table
        embed = embed * torch.tensor(arch.D ** 0.5, dtype=BF, device=embed.device)
    return Weights(arch=arch, embed=embed, layers=layers, norm=norm, lm_head=head)
