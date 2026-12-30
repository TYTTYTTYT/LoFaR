"""The engine's GPU kernels behind two names: `lc` (the fused layer kernels: qkv, combine, merge, gate, copy_rows) and `attn()`
(attention, docs/KERNELS.md Section 2).  Each has a native backend and a PyTorch fallback, chosen once at import:

  lc     CUDA library kernels/fused (torch.ops.lc), built by build_fused.sh for this GPU      fallback: kernels/torch_ops.py
  attn   the FlashAttention-3 fork (torch.ops.lc_fa3), Hopper (sm_90) only, build_fa3.sh      fallback: kernels/torch_attn.py
         FlashAttention-2 + a Triton far-pass kernel (kernels/fa2_attn.py) on Ampere (sm_80)
         FlashAttention-4 (kernels/fa4_attn.py, experimental) on Blackwell (sm_100 and newer)  (FlexAttention for prefill rows,
                                                                                               plain products for decode rows)

A fallback is taken, with a warning, when the native library is missing, not built for this GPU or not for this GPU's architecture;
LOFAR_KERNELS=torch forces both fallbacks (the tests use it to check them on Hopper), LOFAR_KERNELS=native refuses them,
LOFAR_KERNELS=fa4 takes FlashAttention-4 for attention on any GPU it runs on (to check it on Hopper).  Without
a GPU importing this module fails.  Native kernels take and return tensors in caller-owned memory, launch on the current stream and
are capturable by torch.cuda.graph; with any fallback GRAPHS is False and the engine runs its decode steps eagerly."""
import glob
import importlib.util
import os
import sys
import warnings

import torch

if not torch.cuda.is_available():
    raise RuntimeError("lofar needs an NVIDIA GPU with CUDA: torch sees none (CUDA_VISIBLE_DEVICES, the driver, a CUDA build of torch)")

MODE = os.environ.get("LOFAR_KERNELS", "auto")
if MODE not in ("auto", "native", "torch", "fa4"):
    raise ValueError(f"LOFAR_KERNELS={MODE}: auto, native, torch or fa4")
_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)
CAPABILITY = torch.cuda.get_device_capability()


def _load(name):
    hits = glob.glob(os.path.join(_LIB, name + "*.so"))
    if not hits:
        raise ImportError(f"{name} is not built: run lofar/kernels/build_fused.sh")
    spec = importlib.util.spec_from_file_location(name, hits[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fallback(what, why, cost):
    if MODE == "native":
        raise RuntimeError(f"{what}: {why}, and LOFAR_KERNELS=native refuses the PyTorch fallback")
    if MODE != "torch":
        warnings.warn(f"lofar: {what} falls back to PyTorch ({why}); {cost}", RuntimeWarning, stacklevel=2)


def _native_lc():
    _load("_fused")
    ops = torch.ops.lc
    t = torch.ones(1, 32, device="cuda", dtype=torch.bfloat16)        # a launch: the library may hold no code for this GPU
    ops.gate(t, torch.empty(1, 16, device="cuda", dtype=torch.bfloat16), 0)    # current schema (activation argument): rebuild if this fails
    torch.cuda.synchronize()
    return ops


def _native_fa3():
    if CAPABILITY != (9, 0):
        raise RuntimeError(f"FlashAttention-3 runs on Hopper (sm_90), this GPU is sm_{CAPABILITY[0]}{CAPABILITY[1]}")
    import lc_fa3._C  # noqa: F401  (registers torch.ops.lc_fa3)
    return torch.ops.lc_fa3.fwd


def _native_fa2():
    if CAPABILITY[0] != 8:
        raise RuntimeError(f"the FlashAttention-2 backend is for Ampere (sm_8x), this GPU is sm_{CAPABILITY[0]}{CAPABILITY[1]}")
    from lofar.kernels import fa2_attn
    fa2_attn._fa2()                            # imports flash_attn (FlashAttention-2)
    return fa2_attn.attn


def _native_fa4():
    from lofar.kernels import fa4_attn
    fa4_attn._fa4()                            # imports flash-attn-4 and the CuTe DSL; kernels compile on first use
    return fa4_attn.attn


lc, _fwd, _fa4_attn, _fa2_attn, BACKENDS = None, None, None, None, {}
if MODE != "torch":
    try:
        lc = _native_lc()
        BACKENDS["lc"] = "cuda"
    except Exception as e:                    # noqa: BLE001  (not built, built for another GPU, a failed launch)
        _fallback("the fused layer kernels", f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}",
                  "every layer step costs several times more")
    try:
        if MODE == "fa4" or CAPABILITY[0] >= 10:   # Blackwell: FlashAttention-4; LOFAR_KERNELS=fa4 also on Hopper
            _fa4_attn = _native_fa4()
            BACKENDS["attn"] = "fa4"
        elif CAPABILITY[0] == 8:                    # Ampere: FlashAttention-2 and the Triton far-pass kernel
            _fa2_attn = _native_fa2()
            BACKENDS["attn"] = "fa2"
        else:
            _fwd = _native_fa3()
            BACKENDS["attn"] = "fa3"
    except Exception as e:                    # noqa: BLE001
        _fallback("attention", f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}",
                  "FlexAttention for prefill, plain tensor products for decode, no CUDA graphs: much slower")
if lc is None:
    from lofar.kernels import torch_ops as lc  # noqa: E402
    BACKENDS["lc"] = "torch"
if _fwd is None and _fa4_attn is None and _fa2_attn is None:
    from lofar.kernels.torch_attn import attn as _torch_attn  # noqa: E402
    BACKENDS["attn"] = "torch"
GRAPHS = BACKENDS["lc"] == "cuda" and BACKENDS["attn"] in ("fa3", "fa4", "fa2")
META = BACKENDS["attn"] == "fa3"                              # attn_meta: one count kernel for the calls of a decode step
# attn(parts=True) and lc.merge_parts: the FA3 fork with no_combine and the fused kernel that merges its splits
PARTS = (BACKENDS["lc"] == "cuda" and BACKENDS["attn"] == "fa3" and hasattr(lc, "merge_parts")
         and any(x.name == "no_combine" for x in torch.ops.lc_fa3.fwd.default._schema.arguments))


SOFTCAP = [0.0]                               # the model's attention soft cap (Gemma 2: 50), set by Engine; attn(softcap=...) overrides it


def set_softcap(cap):
    cap = float(cap or 0.0)
    if SOFTCAP[0] and cap != SOFTCAP[0]:
        raise RuntimeError(f"attention soft cap {SOFTCAP[0]} already set by another engine in this process; one capped model per process")
    SOFTCAP[0] = cap


def attn(q, k, v, scale, causal=False, window=None, seqused_k=None, out=None, v_head_div=1, sink=None, splits=0, pack=None, meta=None, parts=False,
         softcap=None):
    """q (B, Sq, H, d), k (B, Sk, Hk, d), v (B, Sk, Hv, dv).  Returns o (B, Sq, H, dv) bf16 and lse (B, H, Sq) float32.
    seqused_k (B,) int32: keys used per batch element, shapes stay static for CUDA graphs.  window = (left, right).
    v_head_div: K carries a layout per query head, V one per KV head.  sink = (b, delta, tau): the far-field score modifier.
    meta (FA3 only, see attn_meta): the scheduler's metadata of this call; the call then launches no count kernel.
    parts=True (PARTS): a call that splits its keys leaves the splits unmerged and returns (o, lse, o_parts, lse_parts) with
    o_parts (S, B, H, Sq, dv) and lse_parts (S, B, H, Sq) float32; the caller merges them (lc.merge_parts, which also resets the
    semaphore in meta).  The result is in the parts only if the scheduler used more than one split for the key count (meta[0], or
    always without seqused_k); with one split the kernel has written o and lse.  A call that cannot split returns None parts.
    softcap: scores s -> cap tanh(s / cap) before the softmax (lse of the capped scores); None: the model's (set_softcap)."""
    cap = SOFTCAP[0] if softcap is None else float(softcap)
    if parts:
        wl, wr = window if window is not None else (-1, -1)
        o, lse, oa, la = _fwd(q, k, v, None, None, None, out, None, None, None, None, seqused_k, None, None, None, None, None, None, None, None, None, None,
                              None, scale, causal, wl, wr, 0, cap, True, meta, splits, pack, 0, None, None, 0.0, v_head_div, True)
        return (o, lse, None, None) if oa is None or oa.numel() == 0 else (o, lse, oa, la)
    if _fa2_attn is not None:
        return _fa2_attn(q, k, v, scale, causal, window, seqused_k, out, v_head_div, sink, splits, pack, softcap=cap)
    if _fa4_attn is not None:
        if cap:
            raise NotImplementedError("the FlashAttention-4 draft has no soft cap")
        return _fa4_attn(q, k, v, scale, causal, window, seqused_k, out, v_head_div, sink, splits, pack)
    if _fwd is None:
        return _torch_attn(q, k, v, scale, causal, window, seqused_k, out, v_head_div, sink, splits, pack, softcap=cap)
    wl, wr = window if window is not None else (-1, -1)
    b, dl, tau = sink if sink is not None else (None, None, 0.0)
    o, lse, *_ = _fwd(q, k, v, None, None, None, out, None, None, None, None, seqused_k, None, None, None, None, None, None, None, None, None, None, None,
                      scale, causal, wl, wr, 0, cap, True, meta, splits, pack, 0, b, dl, float(tau), v_head_div)
    return o, lse


def attn_meta(q, k, v, seqused_k, causal=False, splits=0, pack=None, window=None, softcap=None):
    """The scheduler's metadata of the call attn(q, k, v, ..., seqused_k=seqused_k) (FA3: how many splits the key count gets and the
    tile semaphore), from one small kernel.  Calls of the same shapes and key counts, the layers of a decode step, share it through
    attn(meta=...) and launch no count kernel of their own."""
    B, Sq, H, d = q.shape
    return torch.ops.lc_fa3.get_scheduler_metadata(B, Sq, k.shape[1], H, k.shape[2], d, v.shape[-1], q.dtype, seqused_k, None, None, None, None, None,
                                                   None, 0, causal, *(window if window is not None else (-1, -1)), 0,
                                                   bool(SOFTCAP[0] if softcap is None else softcap), splits, pack, 0)


class Eager:
    """What decode replays when CUDA graphs are off (a fallback backend): the step itself, run each time."""

    def __init__(self, fn):
        self.fn = fn

    def replay(self):
        self.fn()
