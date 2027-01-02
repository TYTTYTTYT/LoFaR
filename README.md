# LoFaR

[![arXiv](https://img.shields.io/badge/arXiv-2612.50938-b31b1b.svg)](https://arxiv.org/abs/2612.50938)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Code, data and reproduction scripts for the paper
**"LoFaR: Understanding RoPE and Extending Models Far Beyond Their Training Length Efficiently"**
([arXiv:2612.50938](https://arxiv.org/abs/2612.50938)).

LoFaR is a training-free way to run a RoPE language model far beyond the context length it was trained on, and it follows from
an analysis of what RoPE's frequency bands are used for at each distance ([what we found](#what-we-found)). Tokens within a recent
field keep exact RoPE; every token farther away keeps only its low-frequency planes, encoded at one fixed distance, and the
attention it receives is calibrated against the level of the attention sink. Far keys are therefore stored in a fraction of the
memory and scored with a narrower kernel. This repository contains

- the **inference engine** behind the results of the paper: LoFaR and seven training-free baselines (YaRN, NTK-Dynamic,
  Self-Extend, DPE, Jet-Long, ReRoPE, DCA) run on the same code path, to 1M tokens of generation and 4M tokens of teacher-forced
  evaluation;
- the **evaluation harness** with the official protocols of RULER, LongMemEval, LongBench v1 and v2, InfiniteBench, HELMET, 4-needle
  and passkey retrieval, PG-19 perplexity and five short tasks;
- the **analysis tools** of the paper: band interventions inside the training window, head analyses, and the experiments beyond it;
- the **validation set** on which the hyperparameters of the paper were chosen, released here as a dataset
  ([data/README.md](data/README.md));
- **scripts that rerun every experiment of the paper**, including the hyperparameter search of LoFaR and of the baselines, and
  write its tables and figures.

## What we found

RoPE rotates bands of query and key embeddings at frequencies spanning several orders of magnitude. The paper asks whether all of
them are always necessary: for each band and each context distance, it measures whether a model uses the band to keep track of
position, to carry content, or does not use it at all. Three interventions do the measuring - *removal* takes out the whole
contribution of a group of bands, a *random phase* takes out its position and content but keeps its magnitude, and *position-only
attention* takes out its content but keeps its position. On the six models of the paper they give four findings.

1. **Near tokens use the high- and mid-frequency bands as a positional bias**, mostly in streaming heads, while the low-frequency
   bands carry content.
2. **For far tokens, the high- and mid-frequency bands act like noise and can be dropped.**
3. **Recalibrating attention against the logit of the attention sinks improves performance on long-context tasks beyond the
   training window.**
4. **Static attention heads have a closed-form distance profile.** The function that earlier work obtains by training a
   replacement for these heads has an analytic solution, which we re-purpose as an analysis method, because it separates the
   position information from the content.

LoFaR puts the findings together: it drops the high- and mid-frequency bands of far tokens, holds all far tokens at the same
position, and calibrates far tokens against the attention sinks. `scripts/reproduce_analysis.sh` reruns the interventions, the
head analyses and the static-head fit the findings rest on.

## Results

![4-needle NIAH accuracy from 32k to 1M tokens, six models and eight methods](docs/figs/niah4.png)

4-needle NIAH accuracy from 32k to 1M tokens, every method at its setting of the paper; in brackets, the length as a multiple of
the model's native window. 20 items per cell, 10 for Qwen3-235B-A22B beyond 256k and for LoFaR on OLMo-2-7B at 1M; hatched: the
key-value cache does not fit on our GPUs. Passkey retrieval, which the paper reports to 4M tokens, is in `figs/passkey.pdf` of the
paper and in the `passkey` figure of `scripts/make_tables_figures.sh`.

Average rank over the seven long-context benchmarks of the paper (LongMemEval, RULER, LongBench v1 and v2, InfiniteBench and
HELMET at 128k, and PG-19 perplexity between 512k and 1M); lower is better. 👑 marks the best average rank for a model,
as the crowns of the paper do.

| Method | OLMo-2-7B (4k) | Llama-3-8B (8k) | Gemma-2-9B (8k) | Jet-Nemotron-4B (32k) | Qwen3-8B (32k) | Qwen3-235B-A22B (32k) |
|---|---|---|---|---|---|---|
| YaRN | 6.29 | 7.14 | 5.00 | 4.43 | 5.29 | 4.71 |
| NTK-Dynamic | 6.00 | 6.71 | 5.57 | 5.29 | 6.00 | 6.71 |
| Self-Extend | 5.43 | 3.86 | 5.00 | 6.43 | 4.14 | **3.14** 👑 |
| DPE | 6.00 | 3.57 | 7.57 | 3.86 | 4.71 | 4.43 |
| Jet-Long | 4.71 | 4.00 | 3.71 | 6.14 | 3.57 | 3.86 |
| ReRoPE | 1.86 | 4.86 | 3.14 | **2.29** 👑 | 3.57 | 4.71 |
| DCA | 3.71 | 3.57 | 3.71 | 4.29 | 5.71 | 4.71 |
| **LoFaR (ours)** | **1.14** 👑 | **1.71** 👑 | **2.14** 👑 | 2.57 | **2.43** 👑 | **3.14** 👑 |

LoFaR has the best average rank for five of the six models, on Qwen3-235B-A22B together with Self-Extend, and the second best,
behind ReRoPE, for Jet-Nemotron-4B. The per-benchmark numbers are in the paper; `scripts/reproduce_main.sh` reruns them and
`scripts/make_tables_figures.sh` writes the tables and figures above from the results.

## Contents

- [What we found](#what-we-found)
- [Results](#results)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Setup](#setup)
- [Reproducing the paper](#reproducing-the-paper)
- [What to expect from a rerun](#what-to-expect-from-a-rerun)
- [The validation set](#the-validation-set)
- [Using the engine on its own](#using-the-engine-on-its-own)
- [Documentation](#documentation)
- [License and citation](#license-and-citation)

## Project structure

The project has two repositories:

| Repository | Contents |
|---|---|
| this one | the engine, the methods, the evaluation harness, the analysis tools, the validation set and the reproduction scripts |
| [`infrope_attn`](https://github.com/TYTTYTTYT/infrope_attn) | the attention kernels: a fork of FlashAttention (branch `infrope`) with the additions the engine needs on top of FlashAttention-3 |

`scripts/setup_env.sh` clones the kernel repository at a pinned commit into `third_party/infrope_attn` and builds it; nothing has to
be installed from it by hand. [docs/KERNELS.md](docs/KERNELS.md) describes the kernels and the backends for other GPU architectures.

| Path | Contents |
|---|---|
| `lofar/model/` | model registry, architecture records and weight loading |
| `lofar/engine/` | prefill, decoding, the key-value cache, multi-GPU placement |
| `lofar/kernels/` | fused CUDA kernels of the engine, the build scripts, PyTorch fall-backs |
| `lofar/methods/` | LoFaR (`lofar.py`) and the baselines (`schemes.py`), with their default options |
| `lofar/settings.py` | the setting of every model and method in the paper |
| `lofar/eval/` | benchmarks, the run and suite drivers, the HELMET adapter |
| `lofar/heads/` | head analyses: DuoAttention gates, attention mass, the needle experiment |
| `lofar/data.py`, `lofar/sources.py` | data preparation and the pinned revision of every model and dataset |
| `tools/` | drivers of the hyperparameter search, the ablations and the analysis experiments; judges and table helpers |
| `analysis/` | generators of the paper's tables and figures |
| `bench/` | cost measurements |
| `configs/` | the candidate settings of every search round and of the ablations |
| `data/` | the validation set, the PG-19 book lists, checksums of every prepared file |
| `scripts/` | environment setup, data preparation and one script per group of experiments |
| `tests/` | correctness tests of the kernels, the engine and the harness |
| `docs/` | setup, usage, design, kernels, verification, tuning, head analysis, adding a model |

## Requirements

- **GPUs.** NVIDIA Hopper (H100 / H200) for the FlashAttention-3 backend the paper's numbers were produced with. An Ampere backend
  (FlashAttention-2, `scripts/setup_ampere.sh`), a Blackwell backend (FlashAttention-4) and a PyTorch fall-back exist
  ([docs/KERNELS.md](docs/KERNELS.md)). At 128k one GPU with 80 GB or more runs each of the five smaller models (OLMo-2 takes two
  80 GB GPUs); 1M-token prompts take one to six 141 GB GPUs depending on model and method; Qwen3-235B-A22B takes four 141 GB GPUs
  or eight 80 GB GPUs. The engine plans the number of GPUs per prompt from the memory it finds, and every script takes `--gpus`.
- **Software.** Linux, Python 3.12, a CUDA toolkit 12.6 or newer with `nvcc` on the `PATH`, git.
- **Accounts.** A Hugging Face login with access to the gated models (`meta-llama/Meta-Llama-3-8B-Instruct`,
  `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-2-9b-it`, `google/gemma-2-2b-it`, and for HELMET the tokenizer of
  `meta-llama/Llama-2-7b-hf`), and an OpenAI API key in `OPENAI_API_KEY` for the GPT-4o judges of LongMemEval and HELMET.
- **Disk.** Roughly 90 GB for the five smaller models and the benchmark data, about 470 GB more for Qwen3-235B-A22B, about 60 GB
  more for HELMET.
- **Code that comes with downloads.** Besides the sources that `scripts/setup_env.sh` clones at pinned commits, the engine imports
  one module (`dynamic_conv.py`) from the Jet-Nemotron-4B snapshot at its pinned revision, tokenizers are loaded with
  `trust_remote_code=True`, and `scripts/helmet_prep.sh` loads three HELMET datasets (TREC, BANKING77, Multi-LexSum) through their
  loading scripts.

## Setup

```bash
git clone https://github.com/TYTTYTTYT/LoFaR.git
cd LoFaR
bash scripts/setup_env.sh              # venv, pinned packages, third-party sources at pinned commits, kernel builds
source .venv/bin/activate
export PYTHONPATH=$PWD
bash scripts/prepare_data.sh           # models, datasets, RULER prompts, PG-19 streams, the validation set; then a checksum check
```

`setup_env.sh --extras` adds the packages Jet-Nemotron-4B needs; `prepare_data.sh --analysis --helmet` adds the models and data of
the analysis experiments and of HELMET; `--models` chooses the models. Every script prints its options with `--help`.
[docs/SETUP.md](docs/SETUP.md) has the manual steps and the checks of an installation.

A first run:

```bash
python -m lofar.cli run --model qwen3-8b --method lofar --bench ruler --bench-opts '{"length": 131072}' --gpus 0
```

## Reproducing the paper

One script per group of experiments. All of them take `--gpus`, resume from their result files, and write under `$LOFAR_OUT`
(default `outputs/`). `scripts/reproduce_all.sh --gpus 0,1,2,3` runs them in order.

| Script | What it runs | Paper |
|---|---|---|
| `scripts/reproduce_main.sh --model M` | every method at its setting of the paper on perplexity to 1M tokens, the passkey sweep, the short tasks, LongMemEval, RULER 128k, LongBench v1 / v2, InfiniteBench, 4-needle to 1M and HELMET; the official LongMemEval judge | the long-context table, the per-benchmark tables of the appendix, the retrieval, passkey and perplexity figures |
| `scripts/reproduce_tuning.sh --model M` | the hyperparameter search of LoFaR and of the baselines on the validation set, round by round, with the ranking of every round | the settings of the paper (`lofar/settings.py`) |
| `scripts/reproduce_ablations.sh` | the ablation and calibration tables on the validation set, the far low-frequency planes at other distances, the far-band test inside a 262k window, the sink-level diagnostic, retrieval at or below the training window | the ablation section and its appendix tables |
| `scripts/reproduce_analysis.sh` | the band interventions inside the training window (removal, random phase, position-only attention) on six models, the head analyses, the fitted against the closed-form distance profile of the static heads, the random-phase experiment at 128k, the far-band runs to 1M | the analysis section and its appendix |
| `scripts/reproduce_cost.sh` | memory and time of prefill and decoding at 128k for every method | the cost figures and the efficiency paragraph |
| `scripts/make_tables_figures.sh` | every table and figure of the paper from the results under `$LOFAR_OUT` (CPU) | all |

The setting of every model and method is one table, `lofar/settings.py` (`python -m lofar.settings` prints it). The candidates of
every search round are in `configs/tuning/`, the settings of the ablations in `configs/ablation/`;
[docs/TUNING.md](docs/TUNING.md) describes the search procedure.

Models of the main results: `olmo2-7b-instruct`, `llama3-8b-instruct`, `gemma2-9b-it`, `jet-nemotron-4b`, `qwen3-8b`,
`qwen3-235b-a22b`; `llama3.1-8b-instruct` is the native 128k reference row. `--model all` runs the five that fit a single node and
the reference row.

## What to expect from a rerun

A rerun follows the protocol of the paper; some numbers will not come out identical, for these reasons.

- **Rounding.** Decoding is greedy, but bf16 arithmetic depends on the GPU architecture, the kernel backend and the batch a prompt
  is generated in. Single generations can differ between machines; aggregate scores move little. Several baseline rows of the paper
  were produced with earlier versions of the engine, so they are not bit-for-bit reproducible either.
- **Judges.** LongMemEval and the LongQA and summarisation tasks of HELMET are scored by GPT-4o (`gpt-4o-2024-08-06`) through the
  API, which is not deterministic. HELMET's own scripts name `gpt-4o-2024-05-13`; `tools/helmet_judge.py --judge-model` selects it.
- **Qwen3-235B-A22B.** Its results in the paper were produced on Blackwell GPUs with the FlashAttention-4 backend. There, 4-needle
  retrieval beyond 256k has 10 items per length, the passkey test has 6 samples at 2M and 3 at 4M, the baselines were not run at
  1M tokens (their caches do not fit), and HELMET covers the first 40 test items of every dataset (`reproduce_main.sh` does the same
  by default for this model).
- **4-needle retrieval.** 20 items per length (`LOFAR_N4_N`); LoFaR on OLMo-2 at 1M has 10 in the paper.
- **The 128k random-phase table and the far-band runs to 1M** of the analysis appendix were produced with an earlier implementation,
  on other PG-19 windows and with other random seeds. `tools/static_attn` and `tools/far_bands.py` run the same experiments on the
  current engine; their numbers will differ in detail from the printed ones.
- **Hyperparameter search.** The whole-set rounds are fixed lists of the settings the paper ran, so a rerun can rank two close
  settings in the other order; Qwen3-235B-A22B was searched on Blackwell GPUs. [docs/TUNING.md](docs/TUNING.md) has the details.
- **Cost.** Times depend on the hardware; the paper's were measured on one H200 at batch size 1.

## The validation set

The hyperparameters of LoFaR, and of every baseline whose setting was searched, were chosen on a validation set that shares no
item with the test benchmarks. It is released with this repository under the same license:

- `data/tuning/lme_syn_v1/`: 250 synthetic questions over multi-session chat histories, in the format of LongMemEval-S;
- 650 RULER prompts at 128k, generated with another seed and with QA questions the test set does not use (built by
  `scripts/prepare_data.sh` for each tokenizer);
- `data/tuning/val_mini.json`: the 270-prompt subset used in the first search rounds.

[data/README.md](data/README.md) documents the format and how to run a method on it; the paper's appendix describes how the set
was built.

## Using the engine on its own

```bash
python -m lofar.cli run   --model qwen3-8b --method rerope --bench lbv2 --bench-opts '{"trunc": 120000}' --gpus 0,1
python -m lofar.cli suite --model qwen3-8b --gpus 0,1,2,3 --only ruler/,lme/        # part of a model's evaluation matrix
python -m lofar.cli report --model qwen3-8b                                         # tables of every result of a model
python -m lofar.cli verify --model qwen3-8b                                         # the engine against Hugging Face
```

[docs/USAGE.md](docs/USAGE.md) lists every command, model, method, benchmark option and environment variable, and the layout of the
result files. Adding a model is one registry line plus the checks of [docs/NEW_MODEL.md](docs/NEW_MODEL.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | installation step by step, data preparation, checks |
| [docs/USAGE.md](docs/USAGE.md) | commands, models, methods, benchmarks, result layout, environment variables |
| [docs/TUNING.md](docs/TUNING.md) | the validation set and the hyperparameter search |
| [docs/HEADS.md](docs/HEADS.md) | the head analyses |
| [docs/DESIGN.md](docs/DESIGN.md) | how the engine is built |
| [docs/KERNELS.md](docs/KERNELS.md) | the kernels, the FlashAttention fork and the backends |
| [docs/VERIFY.md](docs/VERIFY.md) | how correctness is checked; the tests |
| [docs/NEW_MODEL.md](docs/NEW_MODEL.md) | adding a model |
| [data/README.md](data/README.md) | the released validation set |

## License and citation

Copyright 2026 The LoFaR Authors. The code and the validation set are released under the [Apache License 2.0](LICENSE). Code
ported from other projects and the sources fetched at setup keep their own licenses, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
The models and benchmark datasets are downloaded from their publishers under their own terms.

If you use this code, please cite the paper:

```bibtex
@misc{tai2026lofar,
  title         = {{LoFaR}: Understanding {RoPE} and Extending Models Far Beyond Their Training Length Efficiently},
  author        = {Yintao Tai and Weixian Waylon Li and Antonio Vergari and Frank Keller},
  year          = {2026},
  eprint        = {2612.50938},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.50938}
}
```
