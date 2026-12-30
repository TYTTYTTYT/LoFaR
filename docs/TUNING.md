# Hyperparameter search on the validation set

Every hyperparameter of LoFaR and of the tuned baselines (Self-Extend, DPE, Jet-Long, ReRoPE, DCA) is chosen on a validation set
that shares no prompt with the test benchmarks. This page describes the set, the score, the search rule and how to run the search
again round by round.

| What | Where |
|---|---|
| the setting of every model and method | `lofar/settings.py` (`python -m lofar.settings` prints tags and options) |
| the candidates of every search round | `configs/tuning/<model>/<method>.json` ([format](../configs/tuning/README.md)) |
| running the rounds again, or ranking existing results | `scripts/reproduce_tuning.sh`, a wrapper of `tools/tune.py rounds` |
| the validation data | `data/tuning/`, described in [data/README.md](../data/README.md) |

## The validation set

900 prompts of about 128k tokens, in two parts ([data/README.md](../data/README.md) describes how they are built):

| Part | Prompts | Prepared file |
|---|---|---|
| RULER, generated with another seed than the test prompts, the QA tasks starting after the last question of the test set | 13 tasks × 50 = 650 | `$LOFAR_DATA/ruler/<family>/val/131072/<task>.jsonl`, one folder per tokenizer family |
| questions in the style of LongMemEval-S | 250 | `$LOFAR_DATA/tuning/lme_syn_v1.json` |

`python -m lofar.data prepare --models NAME` makes both for a model (steps `ruler` and `tuning`), and `python -m lofar.data verify`
checks them against `data/checksums.json`.

**The small set** (`data/tuning/val_mini.json`) is a fixed subset of 270 prompts, the same for every model: samples 0 to 14 of every
RULER task (195) and 75 of the questions, stratified by question type and abstention. `python tools/tune.py mini --model qwen3-8b
--out data/tuning/val_mini.json` rebuilds it.

## The score

Score = (RULER + LME) / 2, in points:

- RULER is the mean over the 13 tasks of the task's accuracy.
- LME is the accuracy on the LongMemEval-style questions. GPT-4o (`gpt-4o-2024-08-06`) judges every answer with one generic prompt
  for all question types, under which a refusal is always wrong. The key is read from `OPENAI_API_KEY`; the judge runs as a CPU step
  after the answers of a setting are generated, and its verdicts are stored beside them.

## The search rule

1. **Cross search on the small set.** Start from a default setting. Change one hyperparameter at a time by one step in either
   direction and score all the resulting settings. Move to the best setting and repeat while the best setting changes or lies on the
   edge of the range tried. One step doubles or halves a length (the recent field `L_c`, a window, a chunk), moves the first
   low-frequency plane `cf` by one, changes c (`logn_c`) by one, or changes δ (`pivot_delta`) so that the far field shifts by about
   0.6 nats at 128k (table below). `L_c` stays below half the period of plane `cf`.
2. **Whole set.** Every setting within 1 point of the best on the small set runs on all 900 prompts. The first place on the whole
   set is the setting of the method.
3. **Failed search.** If every setting of a round scores below 1 point, the method keeps its default setting on that model.

LoFaR is searched in two stages: first the geometry, `L_c` and `cf`, at c = 1 and δ = 0 (at c = 2 and δ = −2 on OLMo-2-7B), then c
and δ at the geometry found. The number of sink tokens is 128 throughout. A baseline is searched in one stage over its own options
(`lofar/methods/options.py`): window and group size for Self-Extend, window, key dimensions and the eight group scales for DPE, the
base window for Jet-Long, window and log-n base for ReRoPE, local window and temperature for DCA.

A baseline is not searched when a setting has been published for the model, by the authors of the method or by a later paper; it
then runs at that setting. YaRN and NTK-Dynamic take their factor from the target length of 128k and the model's training window.

**Steps of δ.** The calibration scales the far-field logits around the sink level by λ = 1 + c (ln m / ln W − 1) for a prompt of
m tokens and a training window W, and δ shifts the far field by (λ − 1) δ nats. At 128k:

| Training window | λ − 1 | δ for a shift of 0.6 nats |
|---|---|---|
| 32k | 0.133 c | 4.5 / c |
| 8k | 0.308 c | 2 / c |
| 4k | 0.417 c | 1.5 / c |

The files in `configs/tuning/` hold the candidates of every round exactly as scored. Some rounds score several steps at once, and
some use the step of δ of another c.

## Running the search

```bash
python -m lofar.data prepare --models qwen3-8b      # weights, validation RULER of the tokenizer family, the LongMemEval-style set
export OPENAI_API_KEY=...                           # the judge

scripts/reproduce_tuning.sh --model qwen3-8b --gpus 0,1,2,3                    # every search of the model
scripts/reproduce_tuning.sh --model qwen3-8b --method rerope,dpe --gpus 0,1    # some of them
scripts/reproduce_tuning.sh --model qwen3-8b --report-only                     # no runs: rankings of the results present
```

Models: `olmo2-7b-instruct`, `llama3-8b-instruct`, `qwen3-8b`, `qwen3-235b-a22b`, `gemma2-9b-it`, `jet-nemotron-4b`. Methods:
`lofar`, `selfextend`, `dpe`, `jetlong`, `rerope`, `dca`.

For every method that has a file under `configs/tuning/<model>/`, the script

1. checks that the options of every candidate give the tag the file names;
2. runs the rounds in order: each candidate's RULER and LongMemEval-style prompts of the round's set, spread over the GPUs, then
   the judge;
3. prints after every round the ranking of all candidates scored so far in that stage and set (`*` marks the candidates of the
   round), and after a small-set round the settings within 1 point of the best;
4. prints the ranking that decides, and the first place next to the tag of `lofar/settings.py`.

It ends with one line per method. A method without a file has no search on the model, and the script prints its setting. With
`--report-only` steps 1 and 2 are left out.

- **Results** go to `--root`, default `$LOFAR_OUT/tune/<model>`, one folder per tag and benchmark. Finished prompts are kept: an
  interrupted run is started again with the same command, and a setting that runs on the whole set after the small set generates
  only the 630 prompts it has not seen. `--report-only` reads the prepared validation data and the results; it needs no GPU, no
  weights and no key.
- **Whole-set rounds are fixed lists.** They name the settings of the paper's whole-set runs. Scores are not bit-reproducible
  across GPU types, kernel builds and library versions (the models run in bfloat16), so in another run a setting may land just
  inside or just outside the margin of 1 point; the line "within 1 point of the best" after each small-set round shows which
  settings the rule selects in the run at hand. Where two settings are a few tenths of a point apart on the whole set, the first
  place can change as well; the last line of a search shows the first place of the run next to the setting of `lofar/settings.py`.
- **GPUs.** A job takes one GPU, or the group of GPUs the model's weights need: Qwen3-235B-A22B needs four 141 GiB GPUs or eight
  80 GiB GPUs per job, so `--gpus` must list at least that many.
- **Qwen3-235B-A22B.** Its rounds are listed from the result folders of the paper's search, which ran on Blackwell GPUs.
- **DPE with the model's own key dimensions.** Some DPE rounds select the key dimensions with the largest query-key norms of the
  model itself. `tools/dpe_dims.py` computes these statistics on one GPU; the script runs it when the file
  `$LOFAR_DATA/dpe/<model>/qk_2_norm_selected_dim.pt` is missing.

## Settings and their source

`lofar/settings.py` holds the tag of every model and method; the suite, the tables and the figures read it. The table below gives
the source of each. **S**: first place of the search in `configs/tuning/`. **D**: searched, every setting scored below 1 point,
default kept. **P**: published for the model, not searched. **L**: from the target length of 128k. **=**: another model's setting
or the method's default, not searched.

| Method | OLMo-2-7B | Llama-3-8B | Qwen3-8B | Qwen3-235B-A22B | Gemma-2-9B | Jet-Nemotron-4B |
|---|---|---|---|---|---|---|
| LoFaR | S | S | S | S | S | S |
| YaRN | L | L | L | L | L | L |
| NTK-Dynamic | L | L | L | L | L | L |
| Self-Extend | D | P | P | S | S¹ | S |
| DPE | D | P | S | = Qwen3-8B | D | S |
| Jet-Long | D | P (for the base model) | P | S | S¹ | S |
| ReRoPE | S | P | S | S | S | S |
| DCA | S | P | P | = default | S | S |

¹ The first place of the search is the method's default setting.

A tag names the options of a setting:

| Method | Tag | Parts |
|---|---|---|
| LoFaR | `lc4096f36fs0lognpx2`, `lc768f32fs0lognpx2pd-2` | `L_c` after `lc`, `cf` after `f`, c after `lognpx`, δ after `pd` when it is not 0 |
| YaRN, NTK-Dynamic | `yarn4`, `ntk4` | the scaling factor |
| Self-Extend | `se1024g8` | neighbour window, group size |
| DPE | `dpew2048k0s2-64-4-8-8-8-4-16` | local window, number of selected key dimensions (0: all), the eight group scales; then `g` and the group bounds when the head dimension is not 128, `m` and the model when the dimensions come from its own statistics |
| Jet-Long | `jl2048` | base window |
| ReRoPE | `rerope8192ln8192` | window, log-n base when log-n scaling is on |
| DCA | `dca6144l256mc128k`, `dca24576l2048nm` | chunk, local window; `mc128k`: temperature for a target length of 128k, `nm`: no temperature |

## Other commands of `tools/tune.py`

`rounds` is built on two commands that also serve a search of one's own, for a new model or another range:

```bash
M=qwen3-8b
python tools/tune.py run --model $M --samples data/tuning/val_mini.json --grid-file grid.json --gpus 0,1,2,3     # a grid on the small set
python tools/tune.py report --model $M --samples data/tuning/val_mini.json                                       # its ranking, per task and type
python tools/tune.py run --model $M --grid-file candidates.json --gpus 0,1,2,3                                   # the candidates on the whole set
python tools/tune.py report --model $M
python tools/tune.py run --model $M --method rerope --grid '[{"sw": 4096, "rerope_logn": 8192}]' --gpus 0        # a baseline: its options
```

- A grid is a JSON list of settings. A LoFaR entry is a recipe and is merged over the model's entry in `RECIPES`
  (`lofar/methods/lofar.py`), so write all of `L_c`, `cf`, `logn_c` and `pivot_delta` when the model has an entry. A baseline
  entry holds its options.
- `report` lists every setting under `--root` whose rows cover the set, with one column per RULER task and question type, and names
  the incomplete ones.
- `python tools/val_paired.py MODEL ROOT RULER_DATA TAG_A TAG_B [...]` gives the paired bootstrap of the score difference between
  settings (prompts resampled within each RULER task and each question type). The search rule does not use it.
- `teach` runs one recipe teacher-forced: perplexity along a book stream and the passkey at three depths per length. `full` runs
  the benchmarks of the test suite for one recipe or one baseline setting given as options.
- `geometry` compares geometries by perplexity on 16 held-out PG-19 books, without calibration or at c = 1. It is a diagnostic
  and not part of the search rule above.

The validation set holds only 128k prompts. Perplexity beyond 128k, the passkey sweep and the 4-needle task at longer lengths are
part of the test suite (`scripts/reproduce_main.sh`), not of the search.
