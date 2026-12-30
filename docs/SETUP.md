# Setup

From a clean machine to a first run. Two scripts do all of it:

```bash
bash scripts/setup_env.sh          # Sections 2 and 3: Python environment, third-party sources, kernels
source .venv/bin/activate && export PYTHONPATH=$PWD
bash scripts/prepare_data.sh       # Section 5: models, datasets, generated prompts, checksums
```

This document describes what they do step by step, so that each step can also be run by hand, and lists the requirements,
the environment variables and the checks of an installation.

## 1. Requirements

**GPU.** An NVIDIA GPU; the attention backend follows its architecture ([KERNELS.md](KERNELS.md) Section 1):

| Architecture | Attention backend | Set up by |
|---|---|---|
| Hopper, sm_90 (H100, H200) | the FlashAttention-3 fork, built from source as `lc_fa3` | `scripts/setup_env.sh` |
| Ampere, sm_80 (A100) | FlashAttention-2 and a Triton kernel | `scripts/setup_ampere.sh` |
| Blackwell, sm_100 and newer (B200, GB200) | FlashAttention-4, experimental | `scripts/setup_env.sh`, then the packages of [KERNELS.md](KERNELS.md) Section 7 |
| any other GPU, or kernels not built | PyTorch fallback of every kernel: correct, much slower, no CUDA graphs, with a warning | nothing |

Without a GPU the engine refuses to start. The CPU tools still work: data preparation, `python -m lofar.cli report`,
`tests/test_prompts.py`, the table and figure generators.

**GPU memory.** The weights take 2 bytes per parameter, the keys and values of a prompt grow with its length
([DESIGN.md](DESIGN.md), Memory). A model or a prompt that does not fit one GPU is spread over several, so the number of GPUs
bounds the length. At 128k tokens the native model's store is at most 21 GiB for each default model except OLMo-2-7B, which has
32 key heads, stores 64 GiB and takes two 80 GB GPUs. Qwen3-235B-A22B needs 4 GPUs of 141 GB or 8 of 80 GB.
[USAGE.md](USAGE.md) has the guide for longer prompts.

**Software.**
- CUDA toolkit 12.6 or newer with `nvcc` on the `PATH` (the kernels are compiled locally), from
  [NVIDIA's CUDA downloads](https://developer.nvidia.com/cuda-downloads). Blackwell needs CUDA 13 (`nvcc` 12.8 or newer compiles the
  fused kernels for sm_100a, and PyTorch 2.14.0 has sm_100 code only in its `cu130` build).
- Python 3.12, git, and `g++` with C++20.

**Disk.**

| What | Where | Size |
|---|---|---|
| the five default models | Hugging Face cache | roughly 75 GB |
| Qwen3-235B-A22B (`--models all`) | Hugging Face cache | about 470 GB |
| benchmark datasets | Hugging Face cache | about 3.5 GB |
| RULER prompts at 128k, PG-19 streams, the validation set, DPE masks | `$LOFAR_DATA` | about 4 GB |
| HELMET's data and scorers (`--helmet`) | `$LOFAR_DATA/helmet` | about 60 GB |
| results and logs | `$LOFAR_OUT` | |

**Accounts.**
- Hugging Face, with access granted to the gated models: `meta-llama/Meta-Llama-3-8B-Instruct`, `google/gemma-2-9b-it` and
  `google/gemma-2-2b-it` (its tokenizer builds the RULER prompts of the Gemma 2 family); with `--analysis` also
  `meta-llama/Llama-3.1-8B-Instruct`; with `--helmet` also `meta-llama/Llama-2-7b-hf` (tokenizer only). Log in with
  `hf auth login`, or set `HF_TOKEN`.
- `OPENAI_API_KEY` for the GPT-4o judge of LongMemEval and of HELMET's long-QA and summarization sets. `OPENAI_BASE_URL` selects
  another OpenAI-compatible endpoint. Everything else runs without a key; `--no-judge` generates LongMemEval answers without
  judging them.

## 2. Python environment and third-party sources

`bash scripts/setup_env.sh [--venv DIR] [--torch-index URL] [--extras] [--no-kernels]`

| Option | Default | Meaning |
|---|---|---|
| `--venv DIR` | `.venv` in the repository | the virtual environment, created if missing |
| `--torch-index URL` | `https://download.pytorch.org/whl/cu126` | the PyTorch wheel index of the machine's CUDA version |
| `--extras` | off | also the packages of the gated-delta-rule layers: needed for Jet-Nemotron-4B and for the hybrid-model analysis |
| `--no-kernels` | off | skip Section 3 (a machine without `nvcc` or without a GPU) |

The same by hand:

```bash
git clone https://github.com/TYTTYTTYT/LoFaR.git && cd LoFaR
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip wheel setuptools packaging ninja
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126    # the build of the machine's CUDA version
pip install -r requirements.txt                                                 # every other package, pinned
python -m nltk.downloader punkt punkt_tab                                       # the sentence splitter of RULER's essay haystack
pip install einops fla-core==0.5.2 flash-linear-attention==0.5.2                # --extras

mkdir -p third_party                                                            # third-party sources at pinned commits
git clone https://github.com/TYTTYTTYT/infrope_attn.git third_party/infrope_attn
git -C third_party/infrope_attn checkout 6fd43a5121b6085a3b6a5426cf3d4cde027192df
git -C third_party/infrope_attn submodule update --init csrc/cutlass
git clone https://github.com/princeton-nlp/HELMET.git third_party/HELMET
git -C third_party/HELMET checkout aeadacc6593e9a222a84b0660b186a4e23d2efda
```

- **PyTorch** must be the build for the machine's CUDA version: choose the index on
  [PyTorch's install page](https://pytorch.org/get-started/locally/) (2.14.0 is under
  [previous versions](https://pytorch.org/get-started/previous-versions/)). 2.14.0 comes as `cu126` and `cu130` builds, for x86-64
  and aarch64. The attention fork needs PyTorch 2.9 or newer.
- **`third_party/infrope_attn`** is the FlashAttention fork the Hopper attention kernels are built from
  ([KERNELS.md](KERNELS.md) Section 3). **`third_party/HELMET`** is HELMET's official code, which `lofar/eval/helmet.py` runs
  unchanged. Both folders are ignored by git; `LOFAR_HELMET` points to another checkout of HELMET.
- **Packages that are easy to miss** in a hand-made environment, all in `requirements.txt`: `accelerate` (the Hugging Face
  reference of `tests/test_bits.py`, and of `verify` on a model spread over GPUs), `rouge-score` and `absl-py` (the ROUGE of
  InfiniteBench's `longbook_sum_eng`), and NLTK's `punkt` data (five RULER tasks generate no samples without it).

## 3. Build the kernels

```bash
PY=$(which python) bash lofar/kernels/build_fused.sh       # the fused layer kernels, for the GPU of the machine
PY=$(which python) bash lofar/kernels/build_fa3.sh         # Hopper only: the FlashAttention-3 fork as lc_fa3
python -c "from lofar.kernels import BACKENDS; print(BACKENDS)"    # {'lc': 'cuda', 'attn': 'fa3'} on Hopper
```

Both scripts write to `lofar/kernels/lib` and replace a library atomically: a running process keeps the one it loaded.

| Variable | Script | Meaning |
|---|---|---|
| `PY` | both | the Python of the environment (default `python`) |
| `CUDA_ARCH` | `build_fused.sh` | target architectures, e.g. `90a` or `90a,100a`; default: the GPU of the machine; required where no GPU is visible |
| `MAX_JOBS`, `NVCC_THREADS` | `build_fa3.sh` | parallel compile jobs (8) and threads per job (2): they bound the memory of the build |
| `FA3_SLIM=1` | `build_fa3.sh` | without head dimension 256, the 64 × 256 kernel and the soft cap (Gemma 2 needs them): a faster build |
| `FORCE_FA3=1` | `build_fa3.sh` | build although the visible GPU is not Hopper |

- `build_fa3.sh` compiles `third_party/infrope_attn/hopper`, only what the engine uses. With a system CUDA of 12.3 to 12.9 except
  12.8 the fork's build downloads its own `nvcc` (12.6) and `ptxas` (12.8) on first use.
- **Ampere:** `bash scripts/setup_ampere.sh [--venv DIR] [--torch-index URL] [--extras]` replaces Sections 2 and 3: it builds
  FlashAttention 2.8.3 from its source distribution for sm_80 instead of the fork ([KERNELS.md](KERNELS.md) Section 8).
- **Blackwell:** `build_fused.sh` compiles for sm_100a; the FlashAttention-4 packages are installed separately
  ([KERNELS.md](KERNELS.md) Section 7).
- Rebuild after a change under `lofar/kernels/fused` or in `third_party/infrope_attn`.

## 4. Environment variables

The layout is in `lofar/paths.py`; nothing else in the engine names a path outside the repository.

| Variable | Default | Meaning |
|---|---|---|
| `PYTHONPATH` | | must contain the repository root |
| `LOFAR_DATA` | `$LOFAR_WORK/lofar_data` | every prepared dataset |
| `LOFAR_OUT` | `<repo>/outputs` | results and logs |
| `LOFAR_WORK` | the repository folder | only the base of the `LOFAR_DATA` default |
| `HF_HUB_CACHE` | huggingface_hub's own | Hugging Face models and datasets |
| `HF_TOKEN` | | Hugging Face token, instead of `hf auth login` |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | | the GPT-4o judges |
| `TOKENIZERS_PARALLELISM` | | set it to `false`: prompts are tokenized in a pool of processes |
| `LOFAR_HELMET` | `third_party/HELMET` | HELMET's official code |
| `LOFAR_KERNELS` | `auto` | `auto`, `native`, `torch` or `fa4`: kernel backends ([KERNELS.md](KERNELS.md) Section 1) |

The switches of a run (decode paths, pipelines, benchmark lengths, output folders of the table generators) are listed in
[USAGE.md](USAGE.md). Two more matter for large models:

| Variable | Default | Meaning |
|---|---|---|
| `LOFAR_HEAP_SCALE` | `1` | scales the memory reserve outside the arena in the capacity estimate; a value below 1 lets a prompt near a GPU's limit run |
| `LOFAR_DROP_PAGE_CACHE` | off | `1`: drop each shard's page cache once its weights are on the GPUs (a model larger than the host's memory) |

## 5. Prepare the data

`bash scripts/prepare_data.sh [--models LIST|all] [--analysis] [--helmet]`

| Option | Meaning |
|---|---|
| `--models LIST` | comma list of registry names (`lofar/model/registry.py`). Default: the paper's models that run on one node, `olmo2-7b-instruct,llama3-8b-instruct,gemma2-9b-it,jet-nemotron-4b,qwen3-8b`. `all` adds `qwen3-235b-a22b` |
| `--analysis` | also the models and data of the analysis experiments: `llama3.1-8b-instruct`, `qwen3-4b`, `qwen3-4b-instruct`, and the step `heads` |
| `--helmet` | also HELMET's data and scorers (`scripts/helmet_prep.sh`) |

It runs:

```bash
python -m lofar.data prepare --models <LIST>      # every default step, below
python -m lofar.data verify                       # every prepared file against data/checksums.json
```

`prepare` runs its steps in this order. Each step skips what is present and correct, so the command can be run again at any
time.

| Step | What | Where |
|---|---|---|
| `models` | weights, configs and tokenizers of the models, and the tokenizers that build the RULER prompts of their families | Hugging Face cache |
| `hf` | LongMemEval-S, LongBench v1 and v2, InfiniteBench, MMLU, MMLU-Pro, GSM8K, MATH-500, HumanEval | Hugging Face cache |
| `ruler-src` | RULER's sources: SQuAD v2, HotpotQA, the word list, and the essay haystack (also used by the 4-needle task), each checked against a recorded checksum | `$LOFAR_DATA/ruler/src` |
| `ruler` | RULER prompts at 128k per tokenizer family (`qwen3`, `llama3`, `olmo2`, `gemma2`): split `test` (RULER's seed 42) and `val` (the validation set: another seed, later QA questions) | `$LOFAR_DATA/ruler/<family>/<split>/<length>` |
| `pg19` | the PG-19 book streams of the perplexity runs, streamed from the Hub; only the books listed in `data/pg19_books.json` are kept | `$LOFAR_DATA/pg19` |
| `tuning` | the LongMemEval-style part of the validation set, assembled from `data/tuning` and LongMemEval-S | `$LOFAR_DATA/tuning` |
| `dpe` | DPE's released key-dimension masks | `$LOFAR_DATA/dpe` |
| `heads` | not run by default: DuoAttention's haystack and its released head patterns ([HEADS.md](HEADS.md)) | Hugging Face cache, `$LOFAR_DATA/heads` |

Options of `python -m lofar.data prepare`:

| Option | Default | Meaning |
|---|---|---|
| `--only` | every step but `heads` | comma list of steps |
| `--models` | the five single-node models | registry names |
| `--families` | those of `--models` | RULER tokenizer families |
| `--splits` | `test,val` | RULER splits |
| `--lengths` | `131072` | RULER lengths, e.g. `--only ruler --families qwen3 --splits test --lengths 32768,65536` |
| `--jobs` | 13 | RULER tasks generated in parallel |
| `--data-root` | `$LOFAR_DATA` | another data root for this call |

- **Pinned sources.** Every Hugging Face repository, model and download URL is pinned to a revision or commit in
  `lofar/sources.py`. Models load from their pinned snapshot in the cache; the engine downloads nothing at run time.
- **Checksums.** Every generated or downloaded file under `$LOFAR_DATA` has a checksum in `data/checksums.json`. A step checks its
  files after it makes them; `verify` lists what matches, what is missing and what differs, and exits with 1 if a file differs.
  Hugging Face files are checked by huggingface_hub itself.
- **The essay haystack** is not in the repository. `lofar/eval/ruler_tasks/essays.py` builds it from the 204 pinned sources of
  `data/ruler/essay_sources.tsv`: 49 text files of a GitHub repository at a fixed commit and 155 Wayback Machine snapshots,
  converted to text as RULER's own download script does. The sha256 of every essay and of the built file is checked.
- **Not prepared.** Passkey and 4-needle prompts are built at run time. Token ids are never stored: prompts are tokenized at run
  time by a pool of CPU workers while the GPU runs.
- **Time.** The downloads follow the link; the essay haystack takes about half an hour (requests to the archive are spaced 4 s apart); RULER
  takes about 15 minutes per family and split on 13 CPU cores.
- **In the repository** (`data/`): only what this project produced, described in [data/README.md](../data/README.md).

## 6. Check the installation

```bash
python tests/test_fused.py                          # fused kernels against a PyTorch reference
python tests/test_attn_ref.py                       # attn() against a float64 PyTorch reference, any backend
python tests/test_seqused.py                        # attention with per-slot key counts
python -m lofar.cli verify --model qwen3-8b         # the engine against Hugging Face on real text
python tests/test_decode.py --model qwen3-8b        # decode against a teacher-forced prefill, every method
python tests/test_golden.py --models qwen3-8b       # mean NLL and greedy tokens against the recorded values
python tests/test_prompts.py                        # every benchmark's prompts against recorded digests (CPU)
```

`tests/test_prompts.py` is the check of the data: it rebuilds the prompts of every benchmark for Qwen3-8B, Llama-3-8B-Instruct and
OLMo-2-7B-Instruct and compares their token ids and generation settings with recorded digests. [VERIFY.md](VERIFY.md) lists every
test, what it compares and what it needs.

## 7. First run

```bash
python -m lofar.cli run --model qwen3-8b --method lofar --bench ruler --bench-opts '{"length": 131072}' --gpus 0
python -m lofar.cli suite --model qwen3-8b --gpus 0,1,2,3 --only ruler,lme      # jobs of the paper's matrix, greedily over the GPUs
python -m lofar.cli report --model qwen3-8b                                     # tables from the result files (CPU)
```

Results go under `$LOFAR_OUT`, one folder per benchmark, model and method tag; every run resumes from its result files.
[USAGE.md](USAGE.md) lists the commands, models, methods, benchmark options and the result layout; the [README](../README.md)
lists the scripts that reproduce the paper (`scripts/reproduce_main.sh` runs the evaluation of one model);
[TUNING.md](TUNING.md) describes the hyperparameter search on the validation set.
