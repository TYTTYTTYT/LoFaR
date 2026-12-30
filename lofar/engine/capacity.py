"""GPU memory of a prompt, computed without loading anything, so that a harness can route work: one GPU if it fits, else a model spread
over several GPUs.  A prompt that fits no number of GPUs is refused here rather than failing hours in."""
import dataclasses
import os
import subprocess

DRIVER = 3 * 2**30             # held back for the driver and other processes on the GPU
FAR_DIM = 64
ROWS = 16384                   # a long prompt's rows are rounded up to this, see Generator


def gpu_bytes():
    """Memory of one GPU as the driver reports it; LC_GPU_GB overrides it, tests use that to force a spread model."""
    if os.environ.get("LC_GPU_GB"):
        return int(float(os.environ["LC_GPU_GB"]) * 2**30)
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True)
    return min(int(x) for x in out.split()) * 2**20


def layer_bytes(a, li=None):
    """Weights of a layer; li: that layer (a Gated DeltaNet layer of a hybrid model differs), else an attention layer."""
    mlp = (a.experts * 3 * a.M * a.D + a.experts * a.D) if a.moe else 3 * a.M * a.D       # experts and router, or the dense MLP
    if li is not None and a.is_gdn(li):
        Hk, Hv, Kd, Vd, W, _ = a.gdn_dims
        return ((2 * Hk * Kd + 2 * Hv * Vd + 2 * Hv) * a.D + Hv * Vd * a.D + mlp + 2 * a.D) * 2
    return ((a.H + 2 * a.Hk) * a.d * a.D + a.H * a.d * a.D + mlp + 2 * a.D) * 2


def gdn_state_bytes(a):
    """One sequence's state in one Gated DeltaNet layer: the recurrent state in float32 and the three short convolutions' inputs."""
    Hk, Hv, Kd, Vd, W, _ = a.gdn_dims
    return Hv * Kd * Vd * 4 + (2 * Hk * Kd + Hv * Vd) * W * 2


def weight_bytes(a):
    return sum(layer_bytes(a, li) for li in range(a.layers)) + a.vocab * a.D * 2 * 2


def shard_layers(a, n):
    """Layers of each of n shards: consecutive ranges, split as Engine splits them."""
    return [(i + 1) * a.layers // n - i * a.layers // n for i in range(n)]


def shard_weight_bytes(a, n):
    """Weights of each of n shards as load_weights places them: the embedding with the first layer, the head with the last."""
    emb = a.vocab * a.D * 2
    out, lo = [], 0
    for i, k in enumerate(shard_layers(a, n)):
        out.append(sum(layer_bytes(a, li) for li in range(lo, lo + k)) + (emb if i == 0 else 0) + (emb if i == n - 1 else 0))
        lo += k
    return out


def kv_bytes(method, a, rows):
    """Keys and values of one prompt of `rows` rows, every layer.  A sliding-window layer (Gemma 2) holds only a ring of its window under
    every method; the method's store is that of the global layers."""
    if a.gdn:                                         # Gated DeltaNet layers hold no keys, only a state per sequence
        g = dataclasses.replace(a, layers=a.attn_layers, gdn=(), gdn_dims=())
        return kv_bytes(method, g, rows) + gdn_state_bytes(a) * len(a.gdn)
    if a.sliding:
        nl = len(a.sliding)
        g = dataclasses.replace(a, layers=a.layers - nl, sliding=(), sliding_window=0)
        return kv_bytes(method, g, rows) + 2 * min(a.sliding_window, rows) * a.d * a.Hk * 2 * nl
    e = a.Hk * 2 * a.layers
    if getattr(method, "runtime", None) == "pin":
        full = rows * a.d if getattr(method, "far_full", False) or getattr(method, "far_wide", False) or getattr(method, "far_pin_all", False) else 0   # full-width far keys as well
        return (rows * (a.d + FAR_DIM) + full + 2 * (method.L + 1) * a.d + method.ns * a.d) * e
    rings, plan = method.graph_plan()
    n = 2 * rows + sum(2 * min(r.period, rows) for r in rings)
    if any(p.per_head for p in plan):                  # keys per query head only if the mask differs inside a key head, as Bound.ph_rep
        n += ((1 if bool((method.mask == method.mask[:, :1]).all()) else a.rep) - 1) * rows
    return n * a.d * e


def work_bytes(a, rows, cq=32768, sub=8192):
    """What a prefill holds next to the store: the rows' hidden state, one scratch key layout, chunk buffers of Q (up to three
    layouts) and O, the row buffers of one matrix product."""
    chunk = 4 * cq * a.H * a.d
    row = 2 * a.D + (a.H + 2 * a.Hk) * a.d + a.H * a.d + (a.top_k * (3 * a.D + 3 * a.M) + a.experts if a.moe else 3 * a.M)
    local = 2 * rows * a.Hk * a.d if a.sliding else 0  # the sliding layers' key and value buffers of the prompt (shared by a shard's layers)
    gdn = 0
    if a.gdn:                                          # a Gated DeltaNet layer's chunk: its projections, convolution outputs and fla's
        Hk, Hv, Kd, Vd, W, _ = a.gdn_dims              # per-64-row states (outside the arena, but on the same GPU)
        gdn = cq * (2 * Hk * Kd + 2 * Hv * Vd + 2 * Hv) * 3 + (cq // 64 + 1) * Hv * Kd * Vd * 2
    return (rows * (a.D + a.Hk * a.d) + local + chunk + sub * row + gdn) * 2


def heap_gb(rows):
    """Left outside the arena: rotary tables and FlashAttention's accumulators grow with the rows.  LOFAR_HEAP_SCALE (default 1) scales
    the reserve: the estimate is conservative, and near a GPU's limit a few GB of it decide whether a prompt fits."""
    return (6.0 + 5e3 * rows / 2**30) * float(os.environ.get("LOFAR_HEAP_SCALE", "1"))


def gpus_needed(method, a, rows, per_gpu=None, limit=8, arena=None):
    """Smallest number of GPUs that holds one prompt, or None.  Every shard must hold its layers' keys and its own weights (the first one
    the embedding, the last one the head, which also has the most layers).  arena (bytes per GPU): a fixed arena instead of what the
    weights leave."""
    per_gpu = per_gpu or gpu_bytes()
    rows = -(-rows // ROWS) * ROWS
    kv, work = kv_bytes(method, a, rows), work_bytes(a, rows)
    for n in range(1, limit + 1):
        fits = True
        for k, w in zip(shard_layers(a, n), shard_weight_bytes(a, n)):
            room = per_gpu - w - DRIVER - heap_gb(rows) * 2**30
            if arena is not None:
                room = min(room, arena)
            fits &= kv * k / a.layers + work <= room
        if fits:
            return n
    return None
