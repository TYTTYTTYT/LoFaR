# Third-party code and data

This repository is released under the Apache License 2.0 (`LICENSE`). Parts of it are ported from, or used together with, the
projects below; each keeps its own licence.

## Code included in this repository

| Where | From | Licence |
|---|---|---|
| `lofar/eval/ruler_tasks/` | [NVIDIA/RULER](https://github.com/NVIDIA/RULER): the task generators, ported to run in process | Apache-2.0 |
| `lofar/eval/benchmarks/longbench.py` | [THUDM/LongBench](https://github.com/THUDM/LongBench): prompts, truncation and metrics of LongBench v1 and v2 | MIT |
| `lofar/eval/benchmarks/infinitebench.py` | [OpenBMB/InfiniteBench](https://github.com/OpenBMB/InfiniteBench): prompts and scoring | MIT |
| `lofar/eval/benchmarks/lme.py` | [xiaowu0162/LongMemEval](https://github.com/xiaowu0162/LongMemEval): the judge prompts of the official evaluation | MIT |
| `lofar/eval/benchmarks/common.py` | [huggingface/transformers](https://github.com/huggingface/transformers): `clean_up_tokenization` of version 4.x | Apache-2.0 |

## Code fetched by `scripts/setup_env.sh` (not included)

| Where | From | Licence |
|---|---|---|
| `third_party/infrope_attn` | [TYTTYTTYT/infrope_attn](https://github.com/TYTTYTTYT/infrope_attn), a fork of [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) with the attention kernels of this project | BSD-3-Clause |
| `third_party/HELMET` | [princeton-nlp/HELMET](https://github.com/princeton-nlp/HELMET): the official evaluation code, run unchanged | MIT |

## Data and model files fetched by `scripts/prepare_data.sh` (not included)

Models, benchmark datasets and released files of other methods are downloaded from their publishers at the revisions pinned in
`lofar/sources.py`, under their own licences and terms: the models of the paper (some of them gated on the Hugging Face Hub),
LongMemEval, LongBench, InfiniteBench, RULER's sources (its essay haystack is rebuilt from the archived pages and repository files
listed in `data/ruler/essay_sources.tsv`; the essays are not redistributed here), PG-19, the short-task datasets, the key-dimension masks released with DPE
([LuLuLuyi/DPE](https://github.com/LuLuLuyi/DPE)) and the head patterns released with DuoAttention
([mit-han-lab/duo-attention](https://github.com/mit-han-lab/duo-attention)).

The baseline methods (YaRN, NTK-Dynamic, Self-Extend, DPE, Jet-Long, ReRoPE, DCA) are implemented in `lofar/methods/schemes.py`
from their papers and released code; the paper cites each.
