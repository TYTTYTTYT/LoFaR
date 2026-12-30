# Verifying the engine

How the correctness of the engine is checked, and how to check it from outside: the tests in the tree, what each of them compares
and needs (Section 1); the rule each position method implements, with the source it is taken from (Section 2); how to compare a
method with its authors' code (Section 3); how to run the engine on a short input (Section 4); shorter checks (Section 5).

## 1. The tests

Every test is a script: `PYTHONPATH=. python tests/<name>.py`, on the GPU of `CUDA_VISIBLE_DEVICES`. Each prints what it compared
and fails with an assertion.

**Kernels** (details in [KERNELS.md](KERNELS.md) Section 4):

| Test | Checks | Against | Needs |
|---|---|---|---|
| `tests/test_attn_ref.py [--only substring]` | `attn()`: masks, windows, key counts, GQA, `v_head_div`, the 64 / 128 far kernel, the sink modifier, lse | a float64 PyTorch implementation of the contract | a GPU, any backend |
| `tests/test_attn_digest.py [--write]` | every way the engine calls `attn()` | recorded digests, bit for bit (`tests/golden/attn.json`) | the FlashAttention-3 backend; a record of this GPU model and torch version |
| `tests/test_seqused.py` | attention with per-slot key counts, every split setting of the decoder | one call per slot | a GPU |
| `tests/test_many_keys.py` | the split heuristic above 4M keys | one split | a GPU that holds 4.15M keys of one layer |
| `tests/test_fused.py [--timing]` | the fused layer kernels; the block layouts of `qkv` against each other | float PyTorch references | the built fused kernels |
| `tests/test_gemm_precision.py --model M` | reports the error of the bf16 matrix products at each batch size | float64 | a GPU, the model |

**Engine:**

| Test | Checks | Against | Pass | Needs |
|---|---|---|---|---|
| `python -m lofar.cli verify --model M` | the native model: teacher-forced logits, greedy text, mean NLL on real text | Hugging Face transformers (Gemma 2: its eager attention) | \|NLL difference\| < 0.002 and p99 of the log-odds change < 1.0 | the model, in GPU memory twice; the `pg19` data |
| `tests/test_bits.py --model M` | every operation of a layer | the reference's own tensor operations | reports how many bf16 values differ, per step | the model |
| `tests/test_decode.py --model M` | decode of every method: one slot, a batch with refills, a shared prefix | a teacher-forced prefill of the same tokens, which computes every row from scratch | log-odds change between the reference's top two tokens < 1.5 (mixture of experts: 3.0), no flip where the reference's margin is clear | the model |
| `tests/test_golden.py [--write] [--models ...]` | mean NLL along a real text and greedy tokens of every method | the record of this GPU model and decode path (`tests/golden/engine*.json`) | mean NLL within 2e-4, the same tokens | the models (default: Qwen3-8B, Llama-3-8B-Instruct, OLMo-2-7B-Instruct) |
| `tests/test_shards.py --model M` | a model spread over GPUs: prefill, decode, batch, shared prefix, every method | the same model on one GPU | bit-identical logits | 2 GPUs or more (default model: `qwen3-0.6b`) |
| `tests/test_window.py --model M` | a key layout kept as a window in a teacher-forced pass | full buffers | bit-identical | the model |
| `tests/test_far_ref.py --model M` | the LoFaR runtime, also with every band kept (`far_full`) and with nothing pinned (`far_true`) | a dense float32 forward that computes every layer's attention from the definition of Section 2 (`lofar/heads/model.py`) | log-odds change < 1.5 and KL < 0.05 at the last position | the model |
| `tools/jet_nemotron/verify_engine.py ref \| engine` | Jet-Nemotron, as `verify` | its released code, run in a second environment (transformers 4.51.3) | as `verify` | see the file |

- **`verify`** runs a model that does not fit one GPU spread over the visible GPUs, in the engine and in the reference
  (`device_map="auto"`).
- **`test_golden.py`** keeps one record per GPU model and per decode path: `engine.json` (H200) or `engine_<GPU name>.json` for the
  plain path (`LOFAR_FUSED_DECODE=0 LOFAR_GEMV=0`), and the same names with `_fast` for the default path. cuBLAS picks other kernels
  on another GPU model, so greedy tokens at near ties differ there even where the mean NLL agrees. A GPU without a record is
  compared with the H200 one; `--write` records it. The LoFaR cases run with the recipes written in the test (`TEST_RECIPES`), not
  those of `RECIPES`: the test holds the runtime, not a recipe.

**Harness** (CPU):

| Test | Checks | Needs |
|---|---|---|
| `tests/test_prompts.py [--write] [--models ...]` | token ids and generation settings of every item of every benchmark against recorded digests (`tests/golden/prompts.json`); then the stored predictions of finished runs through the current scorers | the prepared data and the tokenizers of Qwen3-8B, Llama-3-8B-Instruct and OLMo-2-7B-Instruct |
| `tests/test_lme_official.py` | the official LongMemEval judge prompt of every question type and of the abstention items | nothing |
| `tests/test_helmet_partial.py` | row selection and cache copy of partial HELMET runs | nothing |
| `tests/test_band_pin.py` | the pinned mode of `tools/static_attn/static_attn.py` against a closed-form float64 reference | nothing |

`tests/test_heads.py`, `tests/test_needle.py` and `tests/test_sinkhist.py` check the head-analysis code ([HEADS.md](HEADS.md)).

**What the tests establish.** The native model is compared with an implementation from outside this repository (Hugging Face
transformers). The position methods are compared with the engine itself (decode against prefill, several GPUs against one, a
record) and, for LoFaR, with a dense reference of its definition that is part of this repository. These tests find errors of
execution; they do not show that a baseline computes what its authors released. No test in the tree runs a baseline's official
code: Section 3 describes that comparison.

## 2. What each method computes

Notation: query at position m, key at n, lag m − n. RoPE plane j rotates by the angle θ_j per position, and the score of a pair is
the sum over the planes of Re(q_j k̄_j e^{i r θ_j}) for an effective relative position r. Each method is a rule for r. The rule is
also in the docstring of the method's class in `lofar/methods/schemes.py`, with the official file it is taken from.

- **Native / YaRN** (`plain`): r = m − n. YaRN changes the frequencies θ_j and scales attention by its mscale; both come from
  transformers' `rope_type="yarn"` with factor f.
- **NTK** (`ntk`, dynamic): r = m − n with base' = base · (f L / L0 − (f − 1))^{d/(d−2)} for L > L0 (transformers'
  `_compute_dynamic_ntk_parameters`). In prefill, L is the prompt length. When decoding row m, L = m + 1 for the new query and key;
  cached keys keep the rotation they were inserted with.
- **ReRoPE** (`rerope`; `rerope_patch.py`): r = m − n for lag < w, else r = w on every plane. With log-n (`rerope_logn`), the query
  of row m is scaled by max(1, ln(m + 1) / ln L0) before the rotation; the official file hard-codes L0 = 4096, the option gives it.
- **Self-Extend** (`selfextend`; `self_extend_patch/Llama.py`): r = m − n for lag ≤ w − 1, else floor(m/G) − floor(n/G) + w − w/G.
  The official prefill adds the float w − w/G and its decode the integer w − w//G; they agree when G divides w.
- **DCA** (`dca`; `chunkllama_attn_replace.py`): chunk c = 3 L0 // 4, local window l, chunk length cl = c − l. Keys sit at n mod cl.
  The query sits at m mod cl within its own chunk, at min(m mod cl + cl, c) for the next chunk, and at min(2 cl − 1, c) for earlier
  chunks. The temperature multiplies the cos / sin tables by mscale = 1 + 0.05 ln(T / L0) for T > L0, on queries and keys, so the
  logits scale by mscale². With `dca_mscale_cap` the temperature uses min(T, cap) (tag `mc128k`: T capped at 128k). ChunkQwen has
  no temperature (`dca_mscale` 0).
- **DPE** (`dpe`; `dpe_for_llama.py`): r_j = m − n for lag ≤ w − 1; else, on the planes selected for the head (the top-k of the mean
  q / k norm product, released for Llama-3; every plane with `dpe_topk` 0), floor(m/s_g) − floor(n/s_g) + w − w/s_g with the scale
  s_g of the plane's group, and the raw lag on the other planes. The groups are 8 bands of 8 planes for head dimension 128. The
  official prefill offset is the float w − w/s and its decode offset the integer w − w//s: w must be a multiple of every scale.
- **Jet-Long** (`jetlong`; the paper, arXiv 2607.07740; no code released): r = m − n for lag ≤ w, else floor(m/G) − floor(n/G)
  without offset, with G = max(1, ceil(L / L0)) from the prompt length L.
- **LoFaR** (`lofar`; `lofar/methods/lofar.py`, runtime `lofar/engine/pin.py`):
  - recent field, lag ≤ L_c: r = m − n on every plane;
  - far field, lag > L_c: only the planes j ≥ cf contribute, all at r = L_c;
  - sinks, the first 128 keys, when beyond L_c: planes j < cf at the true lag, planes j ≥ cf at r = L_c;
  - calibration of the far scores of a row and head: ℓ ↦ p + λ (ℓ − p) on the scaled logits, with the pivot p = b − δ, b the
    largest sink logit of that row and head, λ = 1 + c · (max(1, ln m / ln L0) − 1), c = `logn_c` and δ = `pivot_delta`;
  - one softmax over the three fields.

  `tests/test_far_ref.py` holds this definition as a dense reference.

## 3. Checking a method against its authors' code

For one method on one model:

1. **Reference:** compute next-token logits with the official patch applied to the Hugging Face model, in float32 if memory
   allows. For Jet-Long, write the attention scores from the paper.
2. **Engine:** compute the same logits with the engine (Section 4).
3. **Compare** on the same tokens, at lengths where the method changes something: beyond its window and beyond the training length,
   and at two lengths, since a wrong rule usually grows with the length.

**Official sources:**

| Method | Repository, commit | File |
|---|---|---|
| ReRoPE | [bojone/rerope](https://github.com/bojone/rerope), `acfe788` | `rerope_patch.py` |
| Self-Extend | [datamllab/LongLM](https://github.com/datamllab/LongLM), `cdbbb06` | `self_extend_patch/Llama.py` |
| DCA | [HKUNLP/ChunkLlama](https://github.com/HKUNLP/ChunkLlama), `2add4d7` | `chunkllama_attn_replace.py`, `chunkqwen_attn_replace.py` |
| DPE | [LuLuLuyi/DPE](https://github.com/LuLuLuyi/DPE), `91beef1` | `dpe_for_llama.py`; the masks under `dimension_selection/result` |
| YaRN, NTK | transformers, `modeling_rope_utils.py`; [jquesnelle/yarn](https://github.com/jquesnelle/yarn), `995db5b` | |
| Jet-Long | none released | |

The line numbers in the docstrings of `lofar/methods/schemes.py` refer to these commits. The patches are written for Llama on
transformers 4.47; a separate environment with `transformers==4.47.0` runs them as they are.

**Which model.** Llama-3-8B-Instruct: its 8k window lets prompts of 12k to 24k tokens exercise every far field cheaply, and every
official patch supports Llama. Qwen3-8B (32k window) needs prompts beyond 32k and a transformers version newer than some of the
patches.

**Settings.** `lofar/settings.py` holds the setting of every model and method of the paper as a tag, and
`settings.spec(model, column)` returns the method and options that produce it. For Llama-3-8B-Instruct (L0 = 8192):

| Method | Tag | `--method` and options |
|---|---|---|
| native | | `plain` |
| YaRN | `yarn16` | `plain`, `Engine(..., yarn=16)` |
| NTK | `ntk16` | `ntk`, `{"ntk_factor": 16}` |
| Self-Extend | `se1024g32` | `selfextend`, `{"sw": 1024, "sg": 32}` |
| DPE | `dpew1024k48s2-8-2-8-32-32-16-4` | `dpe`, `{"sw": 1024, "dpe_topk": 48, "dpe_scales": "2,8,2,8,32,32,16,4"}`: the released Llama-3 mask (top 48 of 64 planes per head) |
| Jet-Long | `jl2048` | `jetlong`, `{"sw": 2048}` |
| ReRoPE | `rerope2048` | `rerope`, `{"sw": 2048, "rerope_logn": 0}` |
| DCA | `dca6144l1024mc128k` | `dca`, `{"dca_local": 1024, "dca_mscale": 1, "dca_mscale_cap": 131072}` |
| LoFaR | `lc1024f32fs0lognpx1pd2` | `lofar`, the model's entry of `RECIPES`: `{"L_c": 1024, "cf": 32, "logn_c": 1.0, "pivot_delta": 2.0}` |

**Check the configuration before the numbers.** Options merge into defaults (`lofar/methods/options.py`), and a LoFaR recipe given
as an option merges into the model's entry of `RECIPES`. Every result folder is named by the tag of its configuration, so compare
tags first:

```python
from lofar.eval.run import method_tag
print(method_tag(dict(model="llama3-8b-instruct", method="selfextend", options={"sw": 1024, "sg": 32})))   # se1024g32
```

**How close is right.** The engine computes in bf16 with fused kernels, a reference in float32, so they never agree to the bit.

| Quantity | The same method | A wrong rule |
|---|---|---|
| mean NLL over a few thousand tokens | within about 0.002 to 0.005 nats | 0.02 or more, often growing with the length |
| next-token argmax agreement | 97% to 99% | below 95% |
| log-odds between the reference's top two tokens | p99 below about 0.5 | single rows of 1 or more where the reference is confident |

- The pattern counts as much as the size: a wrong rule usually shows only at some lags (past the window, at the far boundary,
  after a chunk edge).
- Compare with the discrepancy of the native model on the same tokens, not only with a fixed threshold: an error confined to some
  layers or lags can stay under a threshold and still be several times the native model's discrepancy.

## 4. Running the engine on a short input

```python
import torch
from transformers import AutoTokenizer
from lofar.engine.engine import Engine
from lofar.engine.generate import Generator
from lofar.methods import build
from lofar.methods.options import resolve
from lofar.model.registry import entry
from lofar.model.spec import snapshot

model = "llama3-8b-instruct"                     # registry name (lofar/model/registry.py)
tok = AutoTokenizer.from_pretrained(snapshot(entry(model).repo))
eng = Engine(model, arena_gb=40)                 # yarn=16 for YaRN
m = build("selfextend", eng, resolve("selfextend", eng, {"sw": 1024, "sg": 32}))
g = Generator(eng, m, tok, ())

ids = tok(open("some_text.txt").read())["input_ids"][:12000]
nll = g.forward(ids, nll=True)                    # (T - 1,) float64: position t predicts t + 1
logits = g.forward(ids, keep_last=256)            # (256, vocab) float32: the logits of the last 256 rows
```

- `forward` is teacher-forced: one prefill, no generation, the path of the perplexity results. It is what to compare with a
  reference's forward pass.
- `generate_one(ids, n)` decodes greedily; `tests/test_decode.py` shows its use with `keep_logits=True`.
- `resolve` fills every option the call does not set. Print `vars(resolve(name, eng, opts))` to see what runs;
  `lofar/methods/options.py` holds the defaults.
- A new `Engine` per method is the safest. Within one engine, call `eng.release([0] * len(eng.shards))` between methods, as the
  tests do.

**Switches,** as environment variables set before the import:

| Variable | Effect | Use |
|---|---|---|
| `LOFAR_KERNELS=torch` | every kernel in plain PyTorch (`lofar/kernels/torch_ops.py`, `torch_attn.py`) | a second, slower path: it separates a kernel error from a method error |
| `LOFAR_FUSED_DECODE=0`, `LOFAR_GEMV=0` | the plain decode path: separate attention calls and merge, cuBLAS products | decode only ([KERNELS.md](KERNELS.md) Section 6) |
| `CUDA_VISIBLE_DEVICES` | which GPU | |

## 5. Shorter checks

In decreasing order of what they cover for the effort:

1. **ReRoPE, Self-Extend and DCA against the official patches** on Llama-3-8B-Instruct at 12k tokens: each patch is a few dozen
   lines on transformers 4.47.
2. **The kernel against a float64 attention written independently:** random q, k, v, causal and windowed, GQA, the shapes of
   [KERNELS.md](KERNELS.md) Section 2, through `from lofar.kernels import attn`.
3. **LoFaR's far field by hand:** with `LOFAR_KERNELS=torch`, take one layer's queries and keys, compute the recent, sink and far
   scores from Section 2, and compare with the engine's attention output for that layer.
4. **The scorers:** score a sample of saved outputs (`$LOFAR_OUT/ruler/...`, `$LOFAR_OUT/bench/...`) again with the official
   RULER, LongBench and InfiniteBench scoring scripts.
