# Adding a model

From a Hugging Face model id to a full row of results: check that the engine supports the model, register it, check the engine
against Hugging Face on it, see what the baselines do, give it data and a LoFaR recipe, run the suite and read the results.
The commands assume the environment of [SETUP.md](SETUP.md) (`PYTHONPATH`, `LOFAR_DATA`, `LOFAR_OUT`); [USAGE.md](USAGE.md) is
the reference of the commands, methods, benchmark options and result folders used here.

## 1. Is it supported?

The engine runs one decoder block with a few switches, read from `config.json` and the weight names by `read_arch`
(`lofar/model/spec.py`). It refuses anything else in that one place.

| Supported | Not supported (raises in `read_arch`, or needs another kernel build) |
|---|---|
| q, k, v, o projections and a gated MLP (`gate_proj`, `up_proj`, `down_proj`) with SiLU; GeLU-tanh for Gemma 2 | other block shapes (cross attention), other activations |
| a mixture of experts in every layer as Qwen3-MoE: router `mlp.gate`, experts `mlp.experts.N.{gate,up,down}_proj`, top-k with or without renormalization | shared experts, dense layers between MoE layers (`decoder_sparse_step`, `mlp_only_layers`) |
| RMSNorm before the sublayers, after them, or both (Gemma 2's sandwich, `1 + weight` in float32) | bias terms, except on the q, k, v projections of Jet-Nemotron |
| q / k norm: none, per head, or over the whole projection | |
| GQA or MHA; any RoPE base; the RoPE scaling of the config (`rope_type`, e.g. Llama-3.1's) | head dimensions other than 128 and 256 (the attention build: [KERNELS.md](KERNELS.md)) |
| Gemma 2: sliding-window layers, attention and final soft caps, embedding scale | |
| hybrids: Gated DeltaNet layers between attention layers (Olmo Hybrid); JetBlocks and sliding-window layers between full-attention layers (Jet-Nemotron). Both need the packages of `scripts/setup_env.sh --extras` | other keyless layer types |

The registered families are Qwen3 (0.6B to 32B), Qwen3-MoE (30B-A3B, 235B-A22B), Llama-3 and 3.1, OLMo-2, Gemma 2 (2B, 9B), Olmo
Hybrid and Jet-Nemotron. A new size of a supported family is one line.

- **Sliding-window layers** keep plain RoPE with the model's own frequencies over their window under every method, and store a
  ring of that window at decode. A position method changes the full-attention layers only.
- **Keyless recurrent layers** (Gated DeltaNet, JetBlocks) carry a state per sequence and no keys; a method does not touch them.
- **Models with sliding-window or keyless layers** prefill one prompt at a time: no shared-prefix prefill.
- **Mixture of experts** (`Engine.moe`): the router and its top-k as Hugging Face computes them, then the expert products as
  grouped matrix products over the token-expert pairs sorted by expert (`torch._grouped_mm`). An expert without tokens costs
  nothing and its weights are not read; the block has fixed shapes and no host synchronization, so decode captures it in a CUDA
  graph. The reference is transformers' default MoE path (`experts_implementation="grouped_mm"`), which sums the top-k outputs of a
  row in float32 and rounds once. Its `eager` path rounds after each expert and is not the reference.

## 2. Register it

1. **The registry,** `lofar/model/registry.py`: one `Entry(name, repo, train, tokens_of)`.
   - `train` is the length the model was trained at, its native window. Every default of Section 4 is derived from it.
   - `tokens_of` names a registered model with the same tokenizer, whose RULER prompts this model shares (Qwen3-14B reads
     Qwen3-8B's). Leave it empty for a new tokenizer (Section 5).
   - `repo` may name a revision as `org/name@revision`.
   - For a base model: `raw=True` runs every benchmark that has one with its plain-text prompt (results in `*_raw` folders);
     `tok` and `chat` name repositories whose tokenizer files or chat template the model borrows (`prepare` links them into the
     snapshot).
2. **The pinned revision,** `lofar/sources.py`: add `repo: commit` to `MODEL_REVISIONS` (the commit from the model page's
   history), so the weights are fixed. Add the name to `DEFAULT_MODELS` if `prepare` should fetch it by default.
3. **Download:** `python -m lofar.data prepare --only models --models NEW` (gated models need `hf auth login` first).

Result folders follow from the name (`lofar/eval/benchmarks/common.py`; the layout is in [USAGE.md](USAGE.md)): a suffix
`_<name without dashes>` on the benchmark folders (Qwen3-8B, the default model, has none) and `rope_<name without dashes>/long`
for perplexity and passkey.

## 3. Check the engine on it

In this order; each must pass before the next:

```bash
python -m lofar.cli verify --model NEW                       # teacher-forced logits, greedy text and mean NLL against Hugging Face
python tests/test_bits.py --model NEW                        # a new family: every operation of a layer against Hugging Face
python tests/test_decode.py --model NEW                      # decode against a teacher-forced prefill, every method
```

- **`verify`** allows 0.002 in mean NLL and 1.0 in the 99th percentile of the log-odds change between the reference's top two
  tokens. A wrong layer (norm placement, rounding, RoPE) is far off that; bf16 noise is not.
- **`test_bits.py`** counts, for each step of a layer, how many bf16 values differ from the reference's own tensor operations. Use
  it for a new family, or when `verify` fails, to find the step.
  - **Rounding:** the usual difference is where RMSNorm rounds. OLMo-2 rounds once, `(weight * x).to(bf16)`, where Llama and Qwen
    round twice. A family that rounds once goes into `SINGLE_ROUND_NORM` in `lofar/model/spec.py`.
- **`test_decode.py`** checks that every method decodes what a fresh prefill computes (one slot, batch with refills, shared
  prefix). On a mixture of experts the bound is 3.0 instead of 1.5: a router near-tie picks another expert and can cascade through
  the layers.
- **A model too large to check cheaply** (the Hugging Face reference of Qwen3-235B-A22B reads about 470 GB of weights):
  run the checks on the smallest model of the same architecture whose `config.json` differs only in sizes (Qwen3-30B-A3B for
  Qwen3-235B-A22B: same experts per token, head dimension, key heads, RoPE, no dense layers); the engine's code is the same for
  any sizes. On the large model itself run a short smoke test over its GPUs: a chat answer, a prefill with `LOFAR_PIPELINE=0`
  against the pipeline (logits identical), a few items of each benchmark (`--limit`).

**Record the model's numbers,** so that later changes are held to them:
- add the model and its methods to `METHODS` in `tests/test_golden.py`, then run `python tests/test_golden.py --write --models NEW`;
- for a new tokenizer family, add the model to `MODELS` in `tests/test_prompts.py` once its data exist (Section 5), then run
  `python tests/test_prompts.py --write --models NEW`.

## 4. The baselines on it

Every baseline has a default calibrated for 128k from `train` alone (`lofar/methods/options.py`), so a new model runs without
settings:

| Method | `--method` | Default for a model trained at L0 |
|---|---|---|
| YaRN | `plain --yarn F` | factor 128k / L0; only for models with plain RoPE (`rope_type` "default") |
| NTK | `ntk` | factor 128k / L0; only for plain RoPE |
| Self-Extend | `selfextend` | window 1024, group size the smallest power of two that reaches 128k |
| ReRoPE | `rerope` | window L0 / 4 |
| DCA | `dca` | chunk 3 L0 / 4, local window L0 / 16 (Qwen) or L0 / 8; the temperature (mscale) off for Qwen as in its release, otherwise on and frozen at its 128k value |
| DPE | `dpe` | window 1024; the released key-dimension mask and scales for Llama-3 / 3.1; otherwise no mask (k = 0) with the paper's scales (Qwen: Qwen2.5-7B's) |
| Jet-Long | `jetlong` | window 2048 |

- **Other settings for one run:** `--options '{"sw": 2048}'` ([USAGE.md](USAGE.md) lists the options of every method). An option
  changes the run's tag, so the run gets its own folder.
- **The paper's models** run in the suite at the settings of `lofar/settings.py`, found by the validation search of
  [TUNING.md](TUNING.md). To give a new model tuned settings, add its row of tags to `PAPER` there;
  `python -m lofar.settings --model NEW` checks that each tag is the tag its options produce.
- **LongBench native truncation:** the cut for a model's own window is `NATIVE_CUT` in `lofar/eval/suite.py`, LongBench's official
  `model2maxlen`. A native window not listed there needs an entry.
- **Models without a chat template** take only perplexity, the passkey sweep, RULER and LongBench v1 (`matrix()` in `suite.py`).

## 5. Data for a new tokenizer

RULER prompts depend on the tokenizer, because the haystack is cut to a token budget. A model with `tokens_of` set shares an
existing family's prompts and skips this section. A new tokenizer gets a family of its own:

1. **Name it** in `lofar/eval/benchmarks/ruler.py`: add `"fam": "<repo whose tokenizer builds the prompts>"` to `FAMILIES`, and
   `"NEW": "fam"` to `_FAMILY`.
2. **Generate:** `python -m lofar.data prepare --only models,ruler --families fam --models NEW`. This makes split `test` (seed 42)
   and `val`, the validation set, at 128k; about 15 minutes per split on 13 cores.
3. **Record the checksums:** `python -m lofar.data record ruler/fam`. This adds the new files to `data/checksums.json`.
   - **Recorded checksums are never changed:** a file that differs from its record is reported and left as recorded.

Everything else needs nothing per model:
- the other benchmarks are tokenized at run time;
- the LongMemEval-style validation set is text;
- passkey and 4-needle prompts are built at run time from the model's tokenizer.

## 6. A LoFaR recipe

`--method lofar` needs a recipe: the model's entry in `RECIPES` (`lofar/methods/lofar.py`), or `--options '{"recipe": {...}}'`.
The suite leaves LoFaR out for a model without an entry. Recipes are chosen on the validation set, never on the test benchmarks,
as [TUNING.md](TUNING.md) describes. In short:

1. **Geometry (L_c, cf):** L_c is the recent field, cf the first rotary plane the far field keeps. Start from the recipe of the
   model in `RECIPES` with the nearest native window and head dimension.
   - **Limits:** the far keys hold the planes from cf on in 64 elements, 32 planes at most: cf is between 32 and 64 for head
     dimension 128, and between 96 and 128 for head dimension 256.
   - **Teacher-forced check:** run it before any grid. It gives perplexity along a 128k book stream, then passkey at three depths
     from 16k to 128k (`--T` and `--lengths` go further):
     `python tools/tune.py teach --model NEW --grid '{"L_c": 768, "cf": 32, "logn_c": 1}'`.
   - **What to look for:** perplexity that does not rise past the native window, and passkey at 100%.
   - **Search:** a cross search over `L_c` and `cf` on the small validation set at c = 1 and δ = 0, then the whole set for the
     settings within 1 point of the best ([TUNING.md](TUNING.md), "The search rule"). `python tools/tune.py geometry --model NEW`
     is a quicker diagnostic: it compares the geometries listed for the model in `GEOMETRY` of `tools/tune.py` by held-out PG-19
     perplexity.
2. **Calibration (c = `logn_c`, δ = `pivot_delta`)** at the geometry found, by the same rule: [TUNING.md](TUNING.md) has the
   steps of δ for the model's training window and the commands (`tools/tune.py run` and `report`).
3. **Record it:** the first place on the whole set goes into `RECIPES` (`lofar/methods/lofar.py`) and `lofar/settings.py`, and the
   rounds into `configs/tuning/<model>/lofar.json`, so that `scripts/reproduce_tuning.sh` runs them again.

## 7. Run the suite

```bash
python -m lofar.cli suite --model NEW --gpus 0,1,2,3
python -m lofar.cli suite --model NEW --gpus 0,1,2,3 --only nll,sweep,ruler,lme,niah4/       # a part: job label prefixes
```

- **Matrix:** `suite` runs the paper's matrix for one model, greedily over the GPUs, with native runs before the methods that
  reuse their rows. Every job resumes from its result files, so an interrupted suite is started again with the same command.
- **Job labels** are `<group>/<method>`; [USAGE.md](USAGE.md) lists the groups and what each runs.
- **The stopping rule for long lengths:** a baseline is not run beyond the length where it stops working.
  - **Passkey:** the sweep doubles the length from 2 L0 and stops once fewer than half of the samples pass, or at
    `LOFAR_SWEEP_TOP` (4M by default).
  - **4-needle beyond 128k** (`niah4_long`, `niah4_hint_long`): a baseline's lengths run one at a time from short to long, and none
    after a length where it passed no item. `LOFAR_N4_NOSTOP=1` runs every length.
  - **LoFaR** runs every length.
  - **Perplexity at 2M and 4M** runs for the baselines without a length setting (ReRoPE, DCA, Jet-Long); LoFaR runs the 4M stream.
- **Long prompts:** prompts that do not fit one GPU run last, with the model spread over as many GPUs as they need.
- **Cost:** as a planning figure, every method on every benchmark for an 8B model is in the order of 250 GPU-hours on 141 GB
  Hopper GPUs. Most of it is LongBench v1, 4-needle beyond 128k, InfiniteBench, RULER and LongMemEval.

## 8. Read the results

```bash
python -m lofar.cli report --model NEW                       # the tables below, from the result files only (CPU)
python -m lofar.cli report --model NEW --json NEW.json       # also every aggregate (per task, per length, per type)
```

The report rebuilds the suite's matrix and its output tags, so it shows exactly what `suite` writes:

- **Headline table:** one row per method and one column per benchmark.
  - A cell is the benchmark's headline metric over the rows present.
  - An unfinished run shows how many items it has, as `61.2 (310/500)`; a run with no rows shows `-`.
- **Perplexity:** per position bin of the 1M-token PG-19 stream, plus 2M and 4M for the methods that run there.
- **Reach,** as a multiple of L0:
  - passkey: the largest length at which at least 85% of the samples pass at every length up to it;
  - 4-needle: pass rate at least 50% at every length from L0.
- **4-needle by length:** pass rate and samples per length.

| Benchmark | Headline metric (%) | Scoring |
|---|---|---|
| MMLU, MMLU-Pro, GSM8K, MATH-500, HumanEval | accuracy | official prompts; short, within the native window |
| LongMemEval-S | overall accuracy, GPT-4o judge | judged after generation; abstention included |
| RULER 128k | mean of the 13 task scores | official string match; the task groups (NIAH, Agg, QA) are in `--json` |
| LongBench v1 | mean of the task means | official `eval.py` metrics; truncation as in `suite.py` |
| LongBench v2 | overall accuracy | official `result.py`; easy / hard / short / medium / long in `--json` |
| InfiniteBench | mean of the 7 English task scores | official `compute_scores`, 100 items per task |
| 4-needle | pass rate (all 4 needles found) at 128k | per length in the 4-needle table |

**How to read them:**
- **Native rows** run inside the native window only. Short tasks and LongBench are cut to it, so the native row is a reference,
  not a competitor at 128k.
- **Short tasks** check that a method leaves the model intact inside its window. Most methods equal the native row there, because
  their rows are taken from the native run when the method is provably identical at that length (`"reused": "plain"` in the rows).
- **Comparing methods:** a difference within about one standard error is noise. That is about 2 points on LongMemEval (500 items),
  1 to 1.5 on RULER, and 2 on LongBench v2 (503 items). For a decision, use a paired test over items, as `tools/val_paired.py` does
  for the validation set.
- **Perplexity beyond 128k** shows whether a method stays a language model at that length. Retrieval at that length is the
  passkey and 4-needle tables.
