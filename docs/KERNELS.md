# Kernels

How the engine's GPU kernels are organised: the fused layer kernels, the one attention entry point `attn()` and its contract, the
FlashAttention-3 fork behind it on Hopper, the backends for other GPU architectures, and how a kernel is checked. The engine around
them is described in [DESIGN.md](DESIGN.md); installation in [SETUP.md](SETUP.md).

## 1. Where the kernels live

| What | Source | Built by | Output | Python |
|---|---|---|---|---|
| Fused layer kernels | `lofar/kernels/fused/` | `lofar/kernels/build_fused.sh`, for the GPU it finds (`CUDA_ARCH=90a,100a` to choose) | `lofar/kernels/lib/_fused*.so` | `lc` in `lofar.kernels` (`torch.ops.lc`) |
| Attention on Hopper: the FlashAttention-3 fork | `third_party/infrope_attn`, folder `hopper/` (Section 3) | `lofar/kernels/build_fa3.sh` | `lofar/kernels/lib/lc_fa3/` | `attn()` in `lofar/kernels/__init__.py` |

**The fused kernels** do the non-attention work of a decoder layer in as few launches as possible. All of them work on rows: a row
is one slot of a decode step or one token of a prefill chunk, so the same kernel serves both. They take and return bf16 in
caller-owned memory and round to bf16 where the reference's tensor operation does (`rnd` in `fused.cuh`).

| Kernel | Does |
|---|---|
| `combine` | h += y and the RMSNorm of h or of y |
| `qkv` | the packed QKV product to q, k, v: QK norm, every rotation of q and k a method needs, cache and ring writes |
| `merge` | log-sum-exp merge of the attention passes of a row |
| `gate` | the MLP gate: act(gate) × up (SiLU or GeLU-tanh) |
| `copy_rows` | keys and values of a batched prefill from the scratch buffer into the slots |
| `gemv` | the matrix-vector product of a single decode row (`LOFAR_GEMV`, Section 6) |
| `sink_merge`, `merge_parts`, `near_parts`, `merge_chunks` | the fused LoFaR decode: sink pass, sink reference, calibration constant and the merge with the recent and far passes (`LOFAR_FUSED_DECODE`, Section 6) |

### Backends

`lofar/kernels/__init__.py` picks a backend for each of the two names once, at import:

| Name | GPU | Native backend | PyTorch fallback, and when it is taken |
|---|---|---|---|
| `lc` | any | `kernels/fused` (`torch.ops.lc`) | `kernels/torch_ops.py`, with the same rounding points: the library is not built, or holds no code for this GPU (a test launch fails) |
| `attn()` | Hopper, sm_90 | the FlashAttention-3 fork (`torch.ops.lc_fa3`) | `kernels/torch_attn.py`: the library is not built |
| `attn()` | Ampere, sm_8x | FlashAttention-2 and a Triton kernel, `kernels/fa2_attn.py` (Section 8) | as above: `flash_attn` 2 is not installed |
| `attn()` | Blackwell, sm_100 and newer | FlashAttention-4, `kernels/fa4_attn.py` (Section 7), experimental | as above: `flash-attn-4` is not installed |
| `attn()` | any other | none | always |

- **The attention fallback** runs FlexAttention (compiled) for 128 query rows or more and plain float32 products over chunks of
  keys for fewer. FlexAttention compiles per shape (batch 1 or more, head dimensions, GQA, with or without the sink modifier); the
  fallback raises torch's recompile limit to 64 and makes hitting it an error, because past the limit FlexAttention would run
  uncompiled and materialize every score.
- **The `lc` fallback** covers `qkv`, `combine`, `merge`, `gate` and `copy_rows`. `gemv` and the fused LoFaR decode exist only in
  the CUDA library.
- **Warnings.** Each fallback warns once, saying why it was taken and what it costs.
- **No CUDA graphs with a fallback.** `GRAPHS` is False and decode runs each step eagerly (`kernels.Eager` stands in for a captured
  graph): a few fallback operations read row counts on the host, which a graph cannot hold.
- **No GPU.** Importing `lofar.kernels` raises. Only the engine imports it, so the CPU tools keep working.
- **`LOFAR_KERNELS`:**
  - `auto` (default): native where it can, fallback otherwise;
  - `torch`: both fallbacks on any GPU; this is how the fallbacks are tested on Hopper;
  - `native`: refuse the fallbacks (fail instead of running slowly);
  - `fa4`: FlashAttention-4 for attention on any GPU it runs on.
- **What a backend offers** is exported as flags: `BACKENDS` (`{"lc": "cuda" | "torch", "attn": "fa3" | "fa2" | "fa4" | "torch"}`),
  `GRAPHS` (decode steps are captured), `META` (`attn_meta`, FA3 only), `PARTS` (unmerged splits, FA3 only).

## 2. The `attn()` contract

`attn(q, k, v, scale, causal=False, window=None, seqused_k=None, out=None, v_head_div=1, sink=None, splits=0, pack=None, meta=None,
parts=False, softcap=None)` returns `(o, lse)`. It is the only way the engine calls attention, from three files:
`engine/prefill.py`, `engine/decode.py` and `engine/pin.py`.

| Argument | Meaning |
|---|---|
| `q`, `k`, `v` | bf16, shapes (B, Sq, H, d), (B, Sk, Hk, d), (B, Sk, Hv, dv); H is a multiple of Hk |
| head dims | d = dv = 128 or 256; the LoFaR far pass has d = 64 with dv = 128 or 256 (far keys keep only 32 slow rotary planes) |
| `scale` | softmax scale |
| `causal` | bottom-right aligned: with Sq < Sk, query i sees the first Sk − Sq + i + 1 keys |
| `window` | (left, right) local window; the LoFaR near-field prefill uses (L_c, 0) |
| `seqused_k` | (B,) int32, keys used per batch element; shapes stay fixed so a CUDA graph can be replayed with new counts |
| `out` | preallocated output (B, Sq, H, dv), written in place |
| `v_head_div` | K has one head per query head, V one per key head: V head = query head / `v_head_div` (DPE's far pass) |
| `sink` | (b, δ, τ): the far-field score modifier below |
| `splits`, `pack` | FlashAttention's work partitioning: split-KV parts (0: its heuristic) and PackGQA (None: its heuristic). They do not change the contract. The batched decoder sets `splits=1`, and `pack=True` on GQA models, from 8 slots on |
| `meta` | FA3 only (`META`): the scheduler's metadata of this call from `attn_meta(q, k, v, seqused_k, ...)`; the call then launches no key-count kernel. Calls of the same shapes and key counts (the layers of a decode step) share one. Not with `sink` |
| `parts` | FA3 only (`PARTS`): a call that splits its keys leaves the splits unmerged and returns `(o, lse, o_parts, lse_parts)`, float32 (S, B, H, Sq, dv) and (S, B, H, Sq), for a caller that merges them with other passes (`lc.merge_parts`). The result is in the parts only if the scheduler used more than one split (`meta[0]`; always without `seqused_k`); otherwise in `o` and `lse`, and the parts are None. The caller's merge resets the scheduler's semaphore, the last word of `meta` |
| `softcap` | scores s ↦ cap · tanh(s / cap) before the softmax, `lse` of the capped scores. None: the model's cap, set by the engine (`set_softcap`; Gemma 2: 50). A process holds one capped model at most |
| returns | `o` (B, Sq, H, dv) bf16; `lse` (B, H, Sq) float32, natural log, of the scaled and modified scores |

**The sink modifier** acts on the raw score s = q·k, before the scale: s' = s − δ·g(s) with g(s) = clamp((b − s)/τ + 1/2, 0, 1).
`b` and `δ` are (B, H, Sq) float32, one value per row and head; `τ` is a scalar in raw-score units, and τ ≤ 0 makes g the hard step
[s < b].
- **δ ≥ 0 is required.** The FA3 kernel takes the tile maximum of the modified scores as the transform of the raw maximum, which
  holds only while s − δ·g(s) does not decrease. A negative δ is not caught (checking would need a device synchronization).
- **On FA3** the modifier exists for bf16 with head dims 128 or 64 / 128, without soft cap; other calls with `sink` are refused.

**Rows without keys** are not part of the contract.

The engine merges the passes of a row by their `lse`, so `lse` must be exact and must include the modified scores. Every call must
also be capturable in a CUDA graph (Section 6).

## 3. The FlashAttention-3 fork

The Hopper backend is built from [github.com/TYTTYTTYT/infrope_attn](https://github.com/TYTTYTTYT/infrope_attn), branch `infrope`:
upstream FlashAttention at commit `fe5fb1b` plus the additions below. `scripts/setup_env.sh` clones it into
`third_party/infrope_attn` at the pinned commit `6fd43a5121b6085a3b6a5426cf3d4cde027192df`, and `build_fa3.sh` compiles its
folder `hopper/` and nothing else. The fork is the only source of these kernels: no installed `flash_attn_3` is used.

**What the fork adds to stock FlashAttention-3:**

| Addition | Where | Used for |
|---|---|---|
| a narrow kernel: head dim 64 for q and k, 128 for v | `instantiations/flash_fwd_hdim64_128_bf16_*` | LoFaR's far pass on compact keys |
| the sink-scale score modifier of Section 2 | `hopper/sinkscale.h`, instantiations `*_sinkscale_*` | far-field calibration inside the kernel. Tiles wholly below the ramp take a fast path (the shift folded into the row maximum); only tiles holding a score near or above the threshold pay the elementwise gate |
| `v_head_div` | `flash_api_stable.cpp` | DPE's far pass: keys per query head, values per key head; dense keys only |
| decode tiles | `get_decode_tile` in `flash_api_stable.cpp`, instantiations `*_decodetile_*` | a call whose query rows of one key head fit in 64 runs kernels with a query tile of 64 rows instead of 128. The key tile is the stock one, so the output is bit-identical; fewer padding rows are computed. bf16, head dim 128 and 64 / 128, no sink-scale, no soft cap |
| `no_combine` | `flash_api_stable.cpp` | `attn(parts=True)`: a split call leaves its splits unmerged for the caller's own merge |
| the split heuristic in 64-bit arithmetic | `heuristics.h` | calls above about 4.09M keys of head dim 128, where a 32-bit sum overflows |
| the library name `lc_fa3` | `setup.py` | no clash with an installed `flash_attn_3` |

- **Stock calls run stock code.** Each addition is a template parameter with its own instantiations (a `.cu` file per
  instantiation in `hopper/instantiations/`, listed in `hopper/setup.py`) behind a dispatch switch in `flash_api_stable.cpp`. A
  call that does not use an addition runs the same machine code as before it.
- **New arguments sit at the end of the op schema, with defaults** (`sink_b`, `sink_delta`, `sink_tau`, `v_head_div`,
  `no_combine` in `STABLE_TORCH_LIBRARY(lc_fa3, ...)`). The engine passes them through `attn()`, which calls
  `torch.ops.lc_fa3.fwd` positionally; `attn_meta()` calls `torch.ops.lc_fa3.get_scheduler_metadata`.
- **What is built:** forward only, bf16, head dims 64, 128 and 256, the 64 / 128 and 64 / 256 kernels, the soft cap, sm_90a,
  split-KV, PackGQA, windows, varlen. `build_fa3.sh` switches off the rest (backward, fp8, fp16, head dims 96 and 192, paged and
  appended KV, sm_80, clusters) with `FLASH_ATTENTION_DISABLE_*`.
  - `FA3_SLIM=1` also drops head dim 256, the 64 / 256 kernel and the soft cap: enough for models with head dim 128 and no soft
    cap, and faster to compile.
  - `DISABLE_EXTRA="A B"` switches off further features by their `FLASH_ATTENTION_DISABLE_` names.
  - `MAX_JOBS` (8) and `NVCC_THREADS` (2) bound the memory of the build; ninja rebuilds only what changed.
- **Toolchain.** With a system CUDA from 12.3 to 12.9 except 12.8, `hopper/setup.py` downloads `nvcc` 12.6.85 and `ptxas` 12.8.93
  into `third_party/infrope_attn/third_party/nvidia` and compiles with them (upstream's choice). With CUDA 12.8 or 13 it uses the
  system `nvcc`. torch must be 2.9 or newer: the additions are in `flash_api_stable.cpp` (torch's stable ABI), and `setup.py`
  refuses older versions.
- **Rebuilding.** The build prints the commit it compiled and whether the checkout has local changes, and replaces the library
  file atomically: a running process keeps the library it loaded, a process started afterwards gets the new one.
- **Other GPUs.** `build_fa3.sh` refuses a GPU that is not Hopper (`FORCE_FA3=1` builds anyway, for another machine).

## 4. Correctness

The kernel-level tests, lowest layer first; each names its command line at the top of the file. The engine-level tests are in
[VERIFY.md](VERIFY.md).

| Test | Checks | Pass criterion |
|---|---|---|
| `tests/test_attn_ref.py` | `attn()` against a plain PyTorch implementation of Section 2 in float64: 25 cases of causal, chunked and windowed prefill, `seqused_k` down to 1 key, every split and PackGQA setting, GQA 32/8 and 40/8, MHA, d = 64 / dv = 128, the sink modifier hard and ramp, `v_head_div` | max \|o − exact\| ≤ 2 × the error of the same formula in bf16 PyTorch + half a bf16 step; max \|lse − exact\| ≤ 1e-4 |
| `tests/test_attn_digest.py` | FA3 only: 16 `attn()` calls covering every way the engine uses it, split-KV to 1M keys included | bit-identical to `tests/golden/attn.json` |
| `tests/test_seqused.py` | per-slot key counts against one call per slot (the kernel against itself), every split setting of the decoder | max \|o − ref\| < 0.02, max \|lse − ref\| < 1e-2 |
| `tests/test_many_keys.py` | the split heuristic above 4M keys | runs, and the heuristic's splits agree with one split |
| `tests/test_fused.py` | the fused kernels against a float PyTorch reference, and the block layouts of `qkv` against each other | its stated tolerances; layouts bit-identical |

**The PyTorch reference** (`reference()` in `tests/test_attn_ref.py`) is the definition of correct attention. It writes the
contract of Section 2 out in plain PyTorch: the raw scores, the sink modifier on them, then the scale; the bottom-right causal mask
and the window, aligned to the keys each batch element uses; the head mapping of GQA and `v_head_div`; softmax, lse and the value
product.
- **The criterion.** The same function run in bf16 gives the error bf16 itself costs. As in FlashAttention's own tests, the kernel
  may be at most twice that far from the float64 result, plus half a bf16 step at the largest output (the rounding of the output
  itself). Its lse must be within 1e-4: the kernel scores in float32.
- **Tile edges.** Lengths are not multiples of the tiles, and key counts go down to 1.
- **Planted keys.** A few keys per batch element copy, at half strength, a query that can see them, in every key head from a query
  head that reads it. Half of them sit on the edges of what that query sees (its last key, and its first under a window), where
  off-by-one masks and key counts go wrong. Half strength gives each copy a few hundred times the weight of a background key
  without taking all of the attention, so a wrong mask, key count or head mapping moves the output.
- **One test for every backend.** It calls only `attn()` and prints the backend in use; `--only substring` runs some cases, so a
  partial backend can be checked feature by feature. `LOFAR_KERNELS=torch` checks the PyTorch fallback the same way.

**The digests** (`tests/test_attn_digest.py`) settle whether a change that must not move numbers (a refactor, a rebuild, another
compiler) moved any: it must print `16 of 16 bit-identical`, and otherwise prints how far each output moved.
- They hold for one GPU model and one torch version, both recorded in `tests/golden/attn.json`: the split heuristic reads the number
  of SMs, and the inputs are drawn on the GPU. On another machine, record first with `--write`, then compare after the change.
- A change that moves numbers on purpose is judged by the other tests, and the digests are recorded again.

**A new feature of `attn()`** extends the contract first: its formula goes into `reference()` and its cases into `cases()` of
`tests/test_attn_ref.py`, then into Section 2, then into the kernels.

## 5. Speed

| Script | Measures |
|---|---|
| `tests/test_fused.py --timing` | cost per call of each fused kernel, inside a CUDA graph |
| `bench/decode_roofline.py` | a decode step at batch 1 after a real prefill against its memory roofline: the bytes the step must read (weights, keys and values), the rate the GPU reads at, and the GPU time of every kernel of the step |
| `bench/method_cost.py` | prefill seconds, decode milliseconds per token and stored keys and values of each method on one prompt |
| `bench/gpu_alone.py` | helpers: wait until the process is alone on its GPU; sample clock, power and throttle state while something runs |

What bounds the speed, and therefore what a measurement should look at:
- **Decode** is bound by memory traffic. A step reads every weight once whatever the batch size, and per layer the keys and values
  its attention needs. The levers are fewer launches (fused kernels), fewer rows (shared prefixes, reuse of native rows) and more
  slots per read of the weights (batching).
- **Prefill** at long lengths is bound by computation: the matrix products and the attention tiles.
- **Measure on real stores, with the GPU to yourself.** The attention kernels are faster on an empty (zero) store than on real keys
  and values, and another process on the same GPU moves a timing more than a kernel change does.

## 6. Integration with the engine

- **One entry point.** The engine sees only `attn()` and `lc`. A kernel change that keeps the contract of Section 2 needs no change
  elsewhere.
- **CUDA graphs.** The decoder captures one graph per batch shape on one stream per GPU (`Shard.capture_stream()` in
  `engine/engine.py`) and replays it with new `seqused_k` values. A kernel used in decode must therefore:
  - launch on the current stream;
  - not synchronize the host;
  - not read sizes from the GPU on the host;
  - allocate only through torch (allocations then come from the graph's pool), or not at all.
- **Inputs must outlive the graph.** A captured graph holds raw addresses, so whatever owns its input tensors must stay alive while
  it is replayed. The engine's buffers come from the arena for this reason.
- **Several GPUs.** `tests/test_shards.py` must stay bit-identical. A kernel must not depend on the device it runs on, beyond the
  number of SMs the split heuristic reads.
- **Small kernels on decode rows.** A decode step launches each small kernel on one or a few rows, where latency counts and not
  throughput. `qkv` and `merge` therefore have a second block layout for calls of at most 4 rows: one block per (row, projection, head)
  for `qkv` and per (row, head) for `merge`, instead of one block per 32 heads. The arithmetic is the same and the results are
  bit-identical (`tests/test_fused.py` compares the layouts). With the QK norm over the whole projection the per-head layout of
  `qkv` needs head width 128 and at most 32 heads.
- **One key-count kernel per decode step.** The scheduler's metadata of an attention call depends on shapes and key counts only,
  and those are the same in every layer of a step. `attn_meta()` computes it once and every layer passes it (`attn(meta=...)`), in
  the plain decoder and in LoFaR's. The outputs do not change.
- **The step's inputs.** Everything position-dependent reaches a captured graph through device tensors (token, position, key
  counts) that the host writes before each replay. In the LoFaR decoder they live in one buffer per GPU, filled with one copy from
  pinned host memory.
- **Two branches in a captured graph.** What a step launches on a second stream between a fork (`side.wait_stream(main)`) and a
  join (`main.wait_stream(side)`) becomes a second branch of the graph and runs beside the first (`Shard.branch_stream()`). A block
  of the attention kernel takes a whole SM, so a side branch runs only on the SMs the attention call leaves free and behind its
  memory traffic: the attention call is launched first, and the side branch pays off only beside a call that is long enough.

**Fused LoFaR decode (`LOFAR_FUSED_DECODE`).** For a recipe whose calibration is the pivot alone (every recipe of `RECIPES`), on
a model without an attention soft cap (Gemma 2 takes the plain path).
After `qkv`, which also writes the far query times the calibration factor λ, a layer's attention is, by `LOFAR_DECODE_PARTS`:
- `2` (default): **two branches.** The far call is launched first; on the second branch run `near_parts` on the sink chunk (the
  sink pass in float32, the sink reference) and the recent attention call; after the join `merge_chunks` merges the far splits, the
  recent splits and the sink chunk, with the pivot constant on the far splits and one rounding. Both calls leave their splits
  unmerged (`attn(parts=True)`). The branches are used once the far field is large enough to hide the side branch:
  `branch_min_bytes()` in `engine/pin.py`, (160 + 4 × key heads) MiB of far keys and values per layer; `LOFAR_BRANCH_MIN_MB`
  overrides it. Below that the step runs as with `1`.
- `1`: the calls in a row, then `merge_parts`, which does the sink pass itself and merges every split of both calls.
- `0`: both calls with their own combine, then `sink_merge` (the sink pass and the merge of the three passes).

Values of the switch: `auto` (default) turns the fused decode on with the FlashAttention-3 and FlashAttention-2 backends and the
CUDA fused kernels, and off with FlashAttention-4 and the PyTorch fallback; `1` asks for it on any backend; `0` is the plain path
(three attention calls, `merge` and tensor kernels). Layouts `1` and `2` need the unmerged splits of the FA3 fork; without them the
fused decode runs as `0`.
- A call that the scheduler ran as a single split has written its ordinary output instead of the splits (short contexts), and the
  skipped combine kernel is what resets the scheduler's semaphore: the merge kernels handle both.
- The fused decode is not bit-identical to the plain path: the sink pass sums in another order (and in float32, where
  FlashAttention rounds the probabilities to bf16), and the splits are merged before any rounding. The difference is the bf16 noise
  between any two orders of the same sums, which is what `tests/test_decode.py` bounds on either path. `LOFAR_BRANCH_MIN_MB=1`
  forces the branches at every length, so that the test covers them on its short prompts.

**`lc.gemv` (`LOFAR_GEMV`).** The matrix-vector products of a single decode row, for every method except on mixture-of-experts
models. A warp streams its rows of the weights 512 bytes at a time with several 16-byte loads in flight per thread; the input is
staged in shared memory as float32 in the order the lanes read it. It is used for matrices up to `LOFAR_GEMV_MAX_MB` (128 MiB: the
QKV, output and down projections of an 8B model) whose input width is a multiple of 256; larger ones stay with cuBLAS. Float32 sums in a fixed order, one rounding per
output: not bit-identical to cuBLAS. `auto` (default): on with the FlashAttention-3 backend; `1`: on wherever the fused kernels
have it; `0`: cuBLAS.

**The two decode paths and the recorded numbers.** `LOFAR_FUSED_DECODE=0 LOFAR_GEMV=0` gives the plain path. Greedy tokens at a
near tie can differ between the two paths (the mean NLL does not), so `tests/test_golden.py` keeps a record per path:
`tests/golden/engine*.json` for the plain path and `engine*_fast.json` for the default one.

**A backend for another architecture** goes behind the same `attn()`:
- it is chosen by device capability in `lofar/kernels/__init__.py`, before the PyTorch fallback;
- it gets its own module next to `fa2_attn.py` and `fa4_attn.py`, and a build script or an install step of its own;
- it must pass `tests/test_attn_ref.py` unchanged, then the engine tests of [VERIFY.md](VERIFY.md). A backend that accumulates in
  another order moves the mean NLL of `tests/test_golden.py` in the third decimal and greedy tokens at near ties, which is judged by
  the log-odds criterion of `tests/test_decode.py`; the GPU model then gets a record of its own (`test_golden.py --write`).

## 7. The FlashAttention-4 backend (Blackwell)

`lofar/kernels/fa4_attn.py` implements the `attn()` contract on FlashAttention-4, which is written in the CuTe DSL and runs on
Hopper and Blackwell. `lofar.kernels` takes it on sm_100 and newer, or on any GPU with `LOFAR_KERNELS=fa4`. It is experimental:
the reference backend of the paper's results is FlashAttention-3.

| Feature of the contract | On FlashAttention-4 |
|---|---|
| causal, windows, `seqused_k`, `out`, GQA, head dims 64 / 128 | FA4's own arguments (`_flash_attn_fwd`) |
| the sink modifier | a `score_mod` that reads b and δ per (batch, head, row) from `aux_tensors`. FA4 hands `score_mod` the scaled score, so b, δ and τ are passed in scaled units; the hard step is a ramp of width 1e-30 |
| `v_head_div` | V is repeated per key head: a copy per call (DPE only) |
| `splits`, `pack` | on Blackwell passed on, 0 and None leaving the choice to FA4's heuristics; FA4's Hopper path runs one split |
| `softcap` | not implemented: a model with an attention soft cap (Gemma 2) raises |
| `meta`, `parts` | not available (`META` and `PARTS` are False); the fused LoFaR decode and `lc.gemv` are off unless asked for with `1` |
| CUDA graphs | decode steps are captured; FA4 compiles each shape on its first call, which happens in the warm-up runs before capture |

**Limits:** no attention soft cap, no `meta` and no unmerged splits, one split on Hopper, a copy of V per call with
`v_head_div`.

**Install.** FlashAttention-4 comes from PyPI, with pinned companions and without dependency resolution (a plain install would
replace torch):

```bash
pip install --no-deps flash-attn-4==4.0.0b38 quack-kernels==0.6.5 nvidia-cutlass-dsl==4.8.1 nvidia-cutlass-dsl-libs-base==4.8.1 \
    nvidia-cutlass-dsl-libs-core==4.8.1 nvidia-cutlass-dsl-libs-cu13==4.8.1 cuda-bindings==13.0.3 cuda-pathfinder \
    apache-tvm-ffi==0.1.15.post2 torch-c-dlpack-ext==0.1.5 einops
```

- **Blackwell:** a CUDA 13 toolkit and `torch==2.14.0` from `https://download.pytorch.org/whl/cu130`.
- **Hopper** (to check the backend there, with `LOFAR_KERNELS=fa4`): `nvidia-cutlass-dsl-libs-cu12==4.8.1` and
  `"cuda-bindings>=12.8,<13"` in place of the two cu13 packages; a virtual environment of its own keeps the main one unchanged.
- **aarch64 hosts:** torch 2.14.0 has aarch64 CUDA wheels, and the packages above are pure Python or have aarch64 wheels.
- **Fused kernels:** `build_fused.sh` compiles for the GPU it finds, sm_100a on Blackwell (`nvcc` 12.8 or newer). They use no
  Hopper-only instructions. `build_fa3.sh` refuses a GPU that is not Hopper.

**Checks.** `tests/test_attn_ref.py` (the sink modifier included), `tests/test_fused.py`, `tests/test_seqused.py`,
`tests/test_many_keys.py`, `tests/test_decode.py`, `tests/test_shards.py` and `verify` apply as they are.
`tests/test_attn_digest.py` does not: its digests are FA3's. `tests/test_golden.py` compares with the record of the GPU model
(`tests/golden/engine_nvidia_gb200.json` for a GB200).

## 8. The FlashAttention-2 backend (Ampere)

`lofar/kernels/fa2_attn.py` implements `attn()` on sm_8x, chosen at import when the GPU is Ampere and `flash_attn` (2.x) imports.
Every method runs on it, with CUDA-graph decode. `scripts/setup_ampere.sh` sets the environment up.

**What takes which kernel:**

| Call | Many query rows (prefill) | Few query rows (decode) |
|---|---|---|
| equal widths: causal, window, key counts, soft cap (native, YaRN, NTK, ReRoPE, Self-Extend, Jet-Long, DCA, LoFaR near and sink) | FA2 `flash_attn_func`; with key counts `flash_attn_with_kvcache` (`cache_seqlens`) | the same |
| narrow keys, wide values (LoFaR far: 64 / 128, 64 / 256) | the Triton kernel `far_prefill`; with key counts FA2 on zero-padded q and k | the Triton kernel `tri`, keys split over the GPU, one merge kernel |
| keys per query head, values per key head (`v_head_div`, DPE far) | FA2 with the values repeated per query head | `tri` |
| the sink modifier | `tri` | `tri` |

- **`tri`:** one program per (row block, key head, split); GQA rows packed; float32 online softmax; the sink ramp on the raw scores;
  then the scale and the soft cap. For decode rows it splits the keys so that the programs fill the GPU and merges the float32
  partials in one kernel. The split count depends on shapes only, so a captured graph stays valid.
- **`far_prefill`:** causal prefill of narrow keys and wide values without key counts, window or sink: one program per (block of
  query rows, query head), the full key blocks without a mask and the diagonal blocks with it.
- **Empty rows.** FA2 returns lse = +inf for a row without keys; the wrapper maps it to −inf, as the merges expect.
- **Not on FA2:** `parts=True` and `attn_meta` (`META` and `PARTS` are False). The fused LoFaR decode runs as layout `0`
  (Section 6); `lc.gemv` is off unless `LOFAR_GEMV=1`.
- **Switches:**

  | Variable | Default | Effect |
  |---|---|---|
  | `LOFAR_FA2_FAR_KERNEL` | `1` | `0`: the far prefill without key counts as FA2 on zero-padded q and k instead of `far_prefill` |
  | `LOFAR_FA2_PAD_FAR` | on | `0`: the far prefill with key counts in `tri` instead of padded FA2 |
  | `LOFAR_FA2_PAD_MAX` | `256` | widest values whose far prefill is padded (`128`: values of width 256 go to `tri`) |

**Build.** `flash-attn` 2.8.3 compiles with `-std=c++17`, while the headers of torch 2.14 need C++20: `setup_ampere.sh` builds
from the source distribution with `sed -i "s/-std=c++17/-std=c++20/g" setup.py` and
`FLASH_ATTN_CUDA_ARCHS=80 pip install --no-build-isolation .`, keeping every head dimension and dtype (FA2's dispatch references
all of them). The fused kernels build for sm_80 as they are: their 1024-thread kernels carry `__launch_bounds__(1024)`, without
which `qkv` asks sm_80 for more registers than a block may hold.

**Checks.** The tests of Section 4 except the digests, and the engine tests of [VERIFY.md](VERIFY.md), apply as they are.
`tests/test_golden.py` compares with the record of the GPU model (`tests/golden/engine_nvidia_a100_sxm4_80gb_fast.json` for an
80 GB A100).
