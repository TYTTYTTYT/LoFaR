"""Default parameters of each method for a model: every method that has a calibration length is calibrated for 128k, so that a new
model gets its configuration from its training length alone.  Explicit options override."""
import math
import types

from lofar.methods.schemes import DPE_GROUPS, DPE_RELEASED, DPE_SCALES_PAPER, DPE_SCALES_QWEN25

CALIBRATED = 131072


def group_size(L0, w):
    """Self-Extend: the smallest power of two with (L - w) / G + w <= L0 at L = 128k."""
    return 2 ** math.ceil(math.log2((CALIBRATED - w) / (L0 - w)))


def resolve(method, eng, options):
    a, L0 = eng.a, eng.entry.train
    qwen = a.family.startswith("qwen")
    o = types.SimpleNamespace(sw=None, sg=None, rerope_logn=0, dpe_scales=None, dpe_groups=DPE_GROUPS, dpe_topk=None, dpe_dims=None, dca_local=None,
                              dca_mscale=None, dca_mscale_cap=CALIBRATED, ntk_factor=None, ntk_static=False,
                              rerope_fdrop=0)
    if a.d != 128:                           # DPE's eight plane groups of the paper, over the planes of this head width (Gemma 2: 128 planes)
        P = a.d // 2
        o.dpe_groups = ",".join(str(i * P // 8) for i in range(9))
    for k, v in options.items():
        setattr(o, k, v)
    if o.sw is None:
        o.sw = L0 // 4 if method == "rerope" else (2048 if method == "jetlong" else 1024)
    if method == "selfextend" and o.sw >= L0:
        raise ValueError(f"Self-Extend: window {o.sw} must be below the training length {L0}")
    if o.sg is None and o.sw < L0:          # Self-Extend's group size; a window of L0 or more (ReRoPE 8192 on an 8k model) has none
        o.sg = group_size(L0, o.sw)
    released = DPE_RELEASED.get(eng.name)
    if o.dpe_scales is None:
        o.dpe_scales = DPE_SCALES_QWEN25 if qwen else (released[1] if released else DPE_SCALES_PAPER)
    if o.dpe_topk is None:
        o.dpe_topk = 48 if released else 0
    if o.dpe_dims is None:
        o.dpe_dims = released[0] if released else None
    if o.dca_local is None:
        o.dca_local = L0 // 16 if qwen else L0 // 8
    if o.dca_mscale is None:                 # the temperature is in chunkllama_attn_replace.py only, chunkqwen_attn_replace.py has none
        o.dca_mscale = 0 if qwen else 1
    if o.ntk_factor is None:
        o.ntk_factor = CALIBRATED / L0
    return o
