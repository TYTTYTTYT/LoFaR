# Using the engine and the evaluation harness

Reference for running single experiments: commands, models, methods, benchmarks, where results go, environment variables.
The scripts that reproduce the paper ([README](../README.md)) are built from these commands.

## Commands

Everything goes through two entry points, `python -m lofar.cli` (runs, suites, reports) and `python -m lofar.data` (data), with the
repository on `PYTHONPATH`:

| Command | What it does |
|---|---|
| `cli run` | one model, one method, one benchmark: generates what its result files do not hold yet, scores it, prints the aggregate |
| `cli suite` | the paper's evaluation matrix for one model (every method on every benchmark, perplexity, passkey), greedily over the GPUs given |
| `cli report` | the tables of every result of a model, read from the result files (CPU) |
| `cli verify` | the engine against Hugging Face on real text: the first check of a new model |
| `data prepare` / `data verify` | download and build the datasets / check them against the recorded checksums |
| `python -m lofar.settings` | the paper's setting of every model and method, with a round-trip check of the tags |

```bash
python -m lofar.cli run --model qwen3-8b --method lofar --bench ruler --bench-opts '{"length": 131072}' --gpus 0
python -m lofar.cli run --model qwen3-8b --method rerope --bench gsm8k --gpus 0,1                    # one baseline on one benchmark
python -m lofar.cli run --model qwen3-8b --method plain --yarn 4 --bench lme --gpus 0                # YaRN x4 on LongMemEval
python -m lofar.cli run --model llama3-8b-instruct --method dca --bench lbv2 --bench-opts '{"trunc": 120000}' --gpus 0,1,2,3
python -m lofar.cli run --model qwen3-8b --method selfextend --options '{"sw": 2048, "sg": 16}' --bench ruler \
    --bench-opts '{"length": 131072, "tasks": "niah_single_1,qa_1"}' --gpus 0                        # own options, two RULER tasks
python -m lofar.cli run --model qwen3-8b --method lofar --bench niah4 --min-tokens 1000000 --gpus 0,1,2   # 1M prompts over 3 GPUs
python -m lofar.cli run --model qwen3-30b-a3b --method lofar --options '{"recipe": {"L_c": 8192, "cf": 38, "logn_c": 5.0}}' \
    --bench ruler --bench-opts '{"length": 131072}' --gpus 0                                          # a model without a recipe
python -m lofar.cli suite --model qwen3-8b --gpus 0,1,2,3                                           # the whole matrix of a model
python -m lofar.cli suite --model qwen3-8b --gpus 0,1,2,3 --only ruler/,lbv1/lofar                  # part of it
python -m lofar.cli report --model qwen3-8b                                                         # tables of every result of a model
```

- **Interrupted runs** are started again with the same command and continue where they stopped; finished items are never redone.
- **Native rows are reused:** an item whose prompt and answer fit where a method is identical to the native model (inside its window)
  takes the `plain` run's row when that run exists with the same benchmark options (`--no-reuse` turns this off).
- **GPUs:** `--gpus 0,1` starts one worker per GPU. A model whose weights need k GPUs runs on groups of k: with k = 4,
  `--gpus 0,1,2,3,4,5,6,7` means two groups. Prompts too long for one worker run last, with the model spread over as many GPUs as
  they need.

### `run`

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | registry name, see [Models](#models) |
| `--method` | `plain` | see [Methods](#methods) |
| `--options` | `{}` | JSON options of the method, see [Method options](#method-options); LoFaR takes `{"recipe": {...}}` |
| `--yarn F` | `0` (off) | with `--method plain`: zero-shot YaRN with scale factor F |
| `--bench` | required | see [Benchmarks](#benchmarks) |
| `--bench-opts` | `{}` | JSON options of the benchmark, see [Benchmark options](#benchmark-options) |
| `--gpus` | `0` | comma list of GPU indices; one worker per GPU or per group of GPUs |
| `--batch` | `128` | decode slots per worker (prompts generated together) |
| `--arena-gb` | what the weights leave | GB per GPU for keys and values |
| `--limit N` | `0` (all) | only the first N items |
| `--ids` | all | comma list of item ids |
| `--min-tokens`, `--max-tokens` | `0` (no bound) | only prompts of at least / at most this many tokens (4-needle: its nominal length) |
| `--no-reuse` | off | do not reuse the native model's rows |
| `--no-judge` | off | LongMemEval: generate only, no GPT-4o judge |
| `--root` | `$LOFAR_OUT` | results root |

### `suite`

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | registry name; the model must have its data (RULER prompts of its tokenizer family) |
| `--gpus` | `0` | the GPUs the jobs are scheduled on, greedily; a job that needs several takes them together |
| `--only` | every job | comma list of job-label prefixes, e.g. `ruler/`, `lbv1/lofar`, `nll/`; `niah4` also matches `niah4_hint` and `niah4_long` |
| `--arena-gb` | what the weights leave | GB per GPU for keys and values |
| `--root` | `$LOFAR_OUT` | results root |

The jobs are labelled `<benchmark>/<method>` and scheduled in the order of `matrix` in `lofar/eval/suite.py`. The methods are `yarn`
(models with plain RoPE trained below 128k), the baselines `selfextend`, `dpe`, `rerope`, `dca`, `ntk` (plain RoPE only), `jetlong`,
and `lofar` when the model has a recipe; `native` is the model as it is. For the six models of the paper every method runs at its
setting of the paper (`lofar/settings.py`); any other model runs the methods' defaults.

| Label | Benchmark and setting |
|---|---|
| `nll/<method>`, `nll/native` | perplexity along a 1M-token PG-19 stream |
| `sweep/<method>` | passkey retrieval at doubling lengths from twice the window to 4M |
| `nll2m/`, `nll4m/` | perplexity along 2M and 4M tokens for ReRoPE, DCA and Jet-Long, and along 4M for LoFaR (the paper reports `nll4m/lofar` and `nll4m/rerope`) |
| `mmlu/`, `gsm8k/`, `math500/`, `humaneval/`, `mmlu_pro/` | short tasks, every method and `native` |
| `lme/<method>` | LongMemEval-S |
| `ruler/<method>` | RULER at 131072 |
| `lbv1/<method>`, `lbv1/native` | LongBench v1; `native` cut to the model's window (LongBench's `model2maxlen`) |
| `lbv2/<method>`, `lbv2/native` | LongBench v2, cut to 120000 tokens (`native`: to the window) |
| `ib/<method>` | InfiniteBench, 7 English tasks, cut to 127000 tokens, 100 items per task |
| `niah4/`, `niah4_hint/` | 4-needle retrieval up to 140k tokens, plain question and with the needle pattern given |
| `niah4_long/`, `niah4_hint_long/` | the same beyond 140k (to 1M), with the model spread over the GPUs a prompt needs; a baseline stops after a length at which it retrieves nothing |

A base model without a chat template takes only `nll`, `sweep`, `ruler` and `lbv1`. A base model that ships a chat template but is
marked `raw` in the registry (Jet-Nemotron-4B) runs LongMemEval, LongBench, InfiniteBench and 4-needle with plain-text prompts.

### `report`, `verify`

- **`report --model M`** prints the headline metric of every method on every benchmark, perplexity by position and the passkey and
  4-needle reach, marking unfinished runs (`61.2 (310/500)`); `--json FILE` also writes every aggregate, `--root` reads another
  results root.
- **`verify --model M`** compares teacher-forced logits, greedy text and the mean NLL with Hugging Face
  ([VERIFY.md](VERIFY.md)).

## Models

`--model` takes the registry name (`lofar/model/registry.py`); every model loads from its pinned revision (`lofar/sources.py`).

| `--model` | Hugging Face repo | Native window | Type | In the paper |
|---|---|---|---|---|
| `olmo2-7b-instruct` | `allenai/OLMo-2-1124-7B-Instruct` | 4k | dense, QK norm, no key-head sharing | main results |
| `llama3-8b-instruct` | `meta-llama/Meta-Llama-3-8B-Instruct` | 8k | dense | main results, analysis |
| `gemma2-9b-it` | `google/gemma-2-9b-it` | 8k | every other layer sliding-window attention, head dimension 256 | main results, analysis |
| `jet-nemotron-4b` | `jet-ai/Jet-Nemotron-4B` | 32k | hybrid: JetBlocks, sliding-window and three full-attention layers; base model | main results, analysis |
| `qwen3-8b` | `Qwen/Qwen3-8B` | 32k | dense, QK norm | main results, analysis |
| `qwen3-235b-a22b` | `Qwen/Qwen3-235B-A22B` | 32k | MoE, 128 experts, top 8 | main results |
| `llama3.1-8b-instruct` | `meta-llama/Llama-3.1-8B-Instruct` | 128k | dense | native 128k reference row |
| `qwen3-4b` | `Qwen/Qwen3-4B` | 32k | dense | head analysis |
| `qwen3-4b-instruct` | `Qwen/Qwen3-4B-Instruct-2507` | 262k | dense | far-band test inside the window |

The registry also knows `qwen3-0.6b`, `qwen3-14b`, `qwen3-32b`, `qwen3-30b-a3b`, `llama3-8b`, `gemma2-2b-it` and two Olmo Hybrid
checkpoints; the paper reports nothing on them.

- **LoFaR settings** of the six main models are in `RECIPES` (`lofar/methods/lofar.py`), chosen on the validation set
  ([TUNING.md](TUNING.md)); for another model pass a recipe with `--options '{"recipe": {...}}'`.
- **Data** is shared by tokenizer family: the Qwen3 models and Jet-Nemotron use the `qwen3` RULER prompts, Llama-3 and 3.1 `llama3`,
  OLMo-2 `olmo2`, Gemma-2 `gemma2`.
- **Baseline defaults are calibrated for 128k** from the native window alone (`lofar/methods/options.py`).
- **GPUs.** The capacity planner (`lofar/engine/capacity.py`) decides how many GPUs a prompt takes from the memory the driver
  reports. As a guide: at 128k one GPU of 80 GB or more runs each of the five smaller models (OLMo-2, which stores keys per query
  head, takes two 80 GB GPUs); 1M-token prompts take between one and six 141 GB GPUs depending on model and method;
  Qwen3-235B-A22B takes four 141 GB GPUs (eight 80 GB GPUs) for its weights and a 128k prompt, six 141 GB GPUs at 1M.

## Methods

| `--method` | Method | Reference |
|---|---|---|
| `plain` | the native model; with `--yarn F`, YaRN with scale factor F | [Peng et al., 2023](https://arxiv.org/abs/2309.00071) |
| `ntk` | NTK-aware RoPE scaling (dynamic) | community method, described in the YaRN paper |
| `selfextend` | Self-Extend: grouped positions for distant tokens | [Jin et al., 2024](https://arxiv.org/abs/2401.01325) |
| `dca` | Dual Chunk Attention | [An et al., 2024](https://arxiv.org/abs/2402.17463) |
| `rerope` | ReRoPE: relative positions capped beyond a window | [Su, 2023](https://kexue.fm/archives/9708) |
| `dpe` | DPE: dimension-wise positional embeddings | [Lu et al., 2025](https://arxiv.org/abs/2504.18857) |
| `jetlong` | Jet-Long: dynamic bifocal RoPE | [arXiv 2607.07740](https://arxiv.org/abs/2607.07740) |
| `lofar` | **LoFaR** | `lofar/methods/lofar.py` |

### Method options

`--options` is a JSON object; a key left out takes the default, computed from the model's native window L0 so that every baseline is
configured for 128k (`lofar/methods/options.py`). The run's folder name (its tag, e.g. `se1024g8`, `rerope8192ln8192`) shows the values.

| Key | Methods | Default | Meaning |
|---|---|---|---|
| `sw` | `rerope`, `selfextend`, `dpe`, `jetlong` | ReRoPE L0 / 4; Jet-Long 2048; others 1024 | window of exact relative positions |
| `sg` | `selfextend` | smallest power of 2 with (128k - sw) / G + sw <= L0 | group size G of the distant positions |
| `rerope_logn` | `rerope` | `0` (off) | L: scale queries by max(1, ln(m + 1) / ln L) |
| `dpe_scales` | `dpe` | Qwen: the Qwen2.5 list of DPE's config; Llama: the released or the paper's list | comma list, one scale per plane group |
| `dpe_groups` | `dpe` | eight equal groups of the planes | plane-group boundaries |
| `dpe_topk`, `dpe_dims` | `dpe` | 48 and the released mask for Llama-3 / 3.1-8B-Instruct; 0 otherwise | key planes chosen per head and their mask file |
| `dca_local` | `dca` | Qwen L0 / 16, others L0 / 8 | local window inside a chunk |
| `dca_mscale`, `dca_mscale_cap` | `dca` | Llama 1, Qwen 0 (as each reference implementation); cap 131072 | temperature 1 + 0.05 ln(T / L0) on or off, and the length it stops growing at |
| `ntk_factor` | `ntk` | 128k / L0 | scale factor |
| `ntk_static` | `ntk` | `false` | `true`: the base set once from the prompt length |
| `recipe` | `lofar` | `RECIPES[model]` | LoFaR's hyperparameters, merged over the model's recipe |

The LoFaR recipe keys of the paper (the other keys of `LoFaR.__init__` are variants used by the ablations and diagnostics):

| Key | Meaning | Qwen3-8B |
|---|---|---|
| `L_c` | recent field: distances up to `L_c` keep exact RoPE; far keys are encoded at distance `L_c` | 4096 |
| `cf` | first low-frequency plane: the far keys keep the planes from `cf` on | 36 |
| `logn_c` | strength c of the calibration of the far logits around the sink level | 2.0 |
| `pivot_delta` | offset δ in nats: the pivot sits this far below the sink level | 0 |
| `n_sink` | the first keys of the prompt, which keep every plane at the true distance | 128 |

A recipe given on the command line is merged over the model's entry in `RECIPES`, so give every key that should differ from it.

## Benchmarks

| `--bench` | Benchmark | Reference |
|---|---|---|
| `ruler` | RULER, 13 synthetic tasks | [Hsieh et al., 2024](https://arxiv.org/abs/2404.06654) |
| `lme` | LongMemEval-S, about 115k tokens of chat history per question, GPT-4o judge | [Wu et al., 2024](https://arxiv.org/abs/2410.10813) |
| `lbv1`, `lbv2` | LongBench v1 and v2 | [Bai et al., 2023](https://arxiv.org/abs/2308.14508), [2024](https://arxiv.org/abs/2412.15204) |
| `ib` | InfiniteBench, 7 English tasks | [Zhang et al., 2024](https://arxiv.org/abs/2402.13718) |
| `niah4` | 4-needle retrieval in essays, from 8k (32k for the Qwen3 models) to 1M tokens | the setting of DPE |
| `mmlu`, `mmlu_pro`, `gsm8k`, `math500`, `humaneval` | short tasks, within the native window | |

Perplexity along PG-19 book streams and the passkey sweep up to 4M tokens are teacher-forced and run as `suite` jobs
(`--only nll/` or `--only sweep/`). HELMET runs through its official code with the engine as the generator
(`python -m lofar.eval.helmet`, see the module's docstring and `scripts/reproduce_main.sh`).

### Benchmark options

`--bench-opts` is a JSON object (`lofar/eval/benchmarks`). Some options name their own result folder (`length`, `trunc`, `hint`,
`think`, the penalties); the others are recorded next to the results ([Results](#results)).

| `--bench` | Options (default) | The suite's setting |
|---|---|---|
| `ruler` | `length` (32768; prompts must be prepared at that length), `tasks` (`"all"` or a comma list), `n` (50 per task), `chat` (on for `-instruct` models), `max_new` (0: the task's budget), `stop_blank` (false) | `{"length": 131072}` |
| `lme` | `n` (500), `max_new` (0: 128), `data` (another file in the LongMemEval-S format) | defaults |
| `lbv1` | `tasks` (`en16`; also `zh5`, `all21`, `e`, or task names), `trunc` (0: none; N: the official middle cut to N tokens), `per_task` (0: all) | native: `trunc` = the window |
| `lbv2` | `trunc` (0; official 120000), `think` (false), `think_budget` (16384), `lb_prompt` (`official`), `presence_penalty`, `repetition_penalty`, `no_repeat_ngram` | `{"trunc": 120000}` |
| `ib` | `tasks` (`en7`; also `retr`, `all10`, or task names), `trunc` (0; official 127000), `per_task` (0: all), `think`, `think_budget`, penalties as `lbv2` | `{"trunc": 127000, "per_task": 100}` |
| `niah4` | `hint` (false; true: the question gives the needle pattern), `think` (false); lengths: `--min-tokens` / `--max-tokens` | plain and `{"hint": true}` |
| `mmlu_pro` | `per_category` (100; 0: all 12032) | defaults |
| `mmlu`, `gsm8k`, `math500`, `humaneval` | none | |

## Results

Results go under `--root` (default `$LOFAR_OUT`), one folder per benchmark, model and method tag; the table and figure generators and
`report` read this layout. `<sfx>` is empty for Qwen3-8B and `_<model name without dashes>` for every other model; `<tag>` is the
method's tag.

| Benchmark | Folder |
|---|---|
| short tasks | `std/<model>/<tag>/<bench>.jsonl` |
| `ruler` | `ruler/long<sfx>/<length>/<tag>/` |
| `lme` | `lme<sfx>[_<data file>]/<tag>/` (`results.jsonl`, the judge's `judged.jsonl` and `metrics.json`) |
| `lbv1`, `lbv2`, `ib`, `niah4` | `bench/<bench><sfx>[_hint, _think, ...]/<tag>[_tr<trunc>]/` |
| perplexity, passkey | `rope_<model name without dashes>/long/`; five models have short folder names (`ROPE_OUT` in `lofar/eval/benchmarks/common.py`) |
| HELMET | `helmet/<model>/<tag>/` (`helmet_first<N>/` for a run on the first N items) |

Every row records its prompt length, generated tokens and score. The options a folder name does not show are recorded next to it
(`<results path>.options.json`), and a run with other values of them is refused instead of mixing its rows with the stored ones.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `LOFAR_DATA` | `$LOFAR_WORK/lofar_data` | prepared datasets |
| `LOFAR_OUT` | `<repo>/outputs` | results |
| `LOFAR_WORK` | the repository | base of the `LOFAR_DATA` default |
| `LOFAR_TABLES`, `LOFAR_FIGS` | `$LOFAR_OUT/tables`, `$LOFAR_OUT/figs` | where the table and figure generators write |
| `LOFAR_HELMET` | `<repo>/third_party/HELMET` | HELMET's official code |
| `HF_HUB_CACHE` | huggingface_hub's | models and Hugging Face datasets |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | none | the GPT-4o judge of LongMemEval and of HELMET's LongQA and Summ |
| `LOFAR_KERNELS` | `auto` | `native`: refuse the PyTorch fallback; `torch`: use it everywhere; `fa4`: the FlashAttention-4 backend ([KERNELS.md](KERNELS.md)) |
| `LOFAR_FUSED_DECODE` | `auto` | LoFaR's decode step with the fused sink-and-merge kernels: `auto` (on with the FlashAttention-3 and FlashAttention-2 backends), `1`, `0` |
| `LOFAR_GEMV` | `auto` | matrix-vector products of a single decode row in the fused kernels instead of cuBLAS: `auto` (on with the FlashAttention-3 backend), `1`, `0` |
| `LOFAR_PIPELINE` | `1` | `0`: a model over several GPUs runs its shards one after the other in a prefill |
| `LOFAR_DECODE_PIPELINE` | `auto` | batched decode over several GPUs as micro-batches: `auto` (when it pays), `1` (always), `0` (never) |
| `LOFAR_SWEEP_TOP` | `4194304` | the longest length of the passkey sweep |
| `LOFAR_N4_N` | `20` | 4-needle items per length |
| `LOFAR_N4_NOSTOP` | unset | `1`: a baseline runs every 4-needle length, also after a length at which it retrieves nothing |
| `CUDA_ARCH` | the visible GPU | `build_fused.sh` targets, e.g. `90a` (Hopper), `100a` (Blackwell) |
| `LC_GPU_GB` | the driver's | memory of one GPU in GB, as the capacity planner sees it |

The two decode switches change logits only by bf16 rounding noise.

## Tests

The tests are plain scripts (`python tests/<name>.py`, with the repository on `PYTHONPATH`); [VERIFY.md](VERIFY.md) lists what
each one checks and what it needs. Three run without a GPU or model files: `tests/test_helmet_partial.py`,
`tests/test_lme_official.py` and `tests/test_band_pin.py`.
