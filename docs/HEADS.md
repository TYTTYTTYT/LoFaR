# Head analysis

Which attention heads are streaming heads (the first tokens and a recent window are enough for them) and which are retrieval heads,
how far each head looks, and what a retrieving head does when there is nothing to retrieve.  The analyses run the unmodified model
through a plain torch forward with FlexAttention (`lofar/heads/model.py`, built on the engine's weight loader and checked against
the engine in `tests/test_heads.py`); they are separate from the inference engine and change no benchmark result.

| analysis | command | writes (under `$LOFAR_OUT`) |
|---|---|---|
| DuoAttention gates, one per query head | `tools/heads.py duo --model M --per_query --tag duoq` | `heads/M/duoq/` |
| DuoAttention gates, one per key-value head | `tools/heads.py duo --model M` | `heads/M/duo/` |
| attention mass per region | `tools/heads.py mass --model M` | `heads/M/mass.json` |
| bands by head group | `tools/stream_static.py stats --model M`, `... scramble --model M` | `stream_static/stats_M.npz`, `stream_static/scramble_M.json` |
| passkey needle | `tools/heads.py needle --model M` | `heads/M/needle.npz`, `needle.json`, `needle_report.json` |
| passkey needle, finer regions | `tools/needle_fine.py --model M` | `stream_static/needle_fine_M.npz` |
| sink histogram | `tools/heads.py sinkhist --model M` | `heads/M/sink_hist.npz`, `sink_hist.json`, `sink_hist_report.json` |

`needle --report` and `sinkhist --report` redo the report from the stored arrays without a GPU.

## Requirements

* One GPU per command (`CUDA_VISIBLE_DEVICES=N python tools/...`).  Dense models of the engine with pre- or post-norm layers, no
  sliding-window layers and no attention soft cap (Qwen3, Llama-3, OLMo-2).
* Data: `python -m lofar.data prepare --only heads` (not part of the default prepare) fetches DuoAttention's BookSum haystack and its
  released head pattern; the held-out PG-19 books come with the default prepare.  A model outside the default list is fetched with
  `python -m lofar.data prepare --only models --models qwen3-4b`.
* Gate training differentiates through every layer of the student.  It keeps, per layer, the student's input and the teacher's
  attention output (2 x T x H x d values in bfloat16) next to the weights: about 28 GB for Qwen3-4B and 40 GB for Qwen3-8B at
  contexts of 32k tokens, and by the same count about 110 GB at 128k for an 8B model.

## DuoAttention gates (`lofar/heads/duo.py`, `duo_data.py`)

DuoAttention (Xiao et al., ICLR 2025) learns a gate in [0, 1] per head: the head's output is mixed between streaming attention (gate
0) and full attention (gate 1) under a penalty on the gates, so a low gate marks a head that does not need the far context.  The
official training (github.com/mit-han-lab/duo-attention at fe93c31) patches Llama and Mistral modules; `duo.py` computes the same
objective on one GPU for any model `model.py` covers.  Settings (`duo.PROTOCOL`), with their source in the official code:

* gates in bfloat16, initialised to 1, clamped to [0, 1] in place before every step (`duo_attn/train.py`);
* the two-way forward (`patch/llama.py`, `llama_duo_attention_forward_two_way`): the teacher runs with full attention and no
  gradients; the student's head output is `(1 - a) * streaming(q_s, k_s, v_s) + a * full_teacher`, where `full_teacher` is the
  teacher's full-attention output of that layer, so only the streaming branch is differentiated;
* streaming attention: the training default, Block-Sparse-Attention's block streaming with 128-token blocks (sink 128 and recent 256
  tokens = 1 sink block and 2 local blocks including the query's own; checked against the library's reference mask in
  `tests/test_heads.py`); `--streaming token` is the official `sdpa` variant (exactly 128 + 256 tokens);
* loss: the mean over label positions of the mean over hidden dimensions of (teacher - student)^2 of the final-normed last hidden
  states, plus 0.05 x mean |a|;
* AdamW, learning rate 0.02, weight decay 0; warm-up and decay over a fifth of the steps each with a floor of 0.1; 2000 steps of
  batch 1; seed 42;
* data (`duo_data.py`, a port of `duo_attn/data.py`, `MultiplePasskeyRetrievalDataset`): a BookSum haystack, 50 context lengths
  evenly spaced in [1000, 32000], ten needles of 32 NATO words at sorted depths drawn from 1000 depths in [0.05, 0.95], all ten
  passkeys asked at the end; the labels are every question-and-answer token.  The official details are kept: the needle's spelling
  "Remeber", the `<|im_start|>` of the book prompt, and the pad to a multiple of 16 whose condition always holds (1 to 16 haystack
  tokens appended);
* gates saved every 50 steps as `full_attention_heads.tsv` (layers x heads, tab-separated, the official format), with `config.json`
  (the settings of the run), `log.jsonl` (one line per step) and `state.pt` (a rerun of the same command resumes from it).

What differs from the official run: the random numbers (one seeded generator instead of the global generator of four loader
workers); the text of the haystack after its trim to the longest context, which is decoded by the installed transformers
(version 5 does not clean up tokenization spaces); and the haystack file: the official `togethercomputer/Long-Data-Collections` is
not publicly served, so `duo_data.py` reads the first shard of `emozilla/Long-Data-Collections-Fine-Tune` (pinned in
`lofar/sources.py`), a mirror with the same `text` column and row order.

**Per-query gates.**  The official gate is shared by the query heads of a key-value head (which is what lets DuoAttention drop that
head's cache).  `--per_query` trains one gate per query head instead: `full_attention_heads.tsv` is then layers x query heads.  The
paper's analyses use these gates, under the tag `duoq`.  The retrieval heads are the half of the heads with the larger gates by the
official binarisation (`duo.sparsify(gates, 0.5)`: the `sparsity` quantile of the gates is the threshold, ties broken by noise
below 1e-6), the streaming heads the other half; `tools/stream_static.py` and `tools/static_attn` build their layer-balanced sets
(in every layer equally many heads from the two ends of the gates) on that split.

**Context range.**  The lengths are drawn from [1000, 32000], the range of the released 32k patterns, which fits Qwen3's window of
32,768 tokens.  For a model with a shorter window pass `--ctx_max`: Llama-3-8B-Instruct (window 8,192) is trained with
`--ctx_max 7500`, every other setting unchanged.

    python -m lofar.data prepare --only heads
    CUDA_VISIBLE_DEVICES=0 python tools/heads.py duo --model qwen3-8b --per_query --tag duoq
    CUDA_VISIBLE_DEVICES=0 python tools/heads.py duo --model qwen3-4b --per_query --tag duoq
    CUDA_VISIBLE_DEVICES=0 python tools/heads.py duo --model llama3-8b-instruct --per_query --tag duoq --ctx_max 7500

**Check against a released pattern.**  `--released_ctx` takes the context range of the official release of the model
(Llama-3.1-8B-Instruct: [1000, 128000]); `release` then compares the trained gates with the released ones (Spearman's rho, and the
agreement of the binarised heads against chance):

    CUDA_VISIBLE_DEVICES=0 python tools/heads.py duo --model llama3.1-8b-instruct --released_ctx
    python tools/heads.py release --model llama3.1-8b-instruct

## Attention mass per region (`lofar/heads/mass.py`, `tools/heads.py mass`)

For a query i and a region R of keys, the mass is exp(lse_R(i) - lse_causal(i)), from two FlexAttention log-sum-exps of the same
scores.  Regions: the keys within d = 128, 256, ..., 16384 positions of the query, the first 128 keys (sinks), and DuoAttention's
token and block streaming masks.  A head's number is the mean over the queries for which R is not the whole causal row, over the 16
held-out PG-19 books (`pg19_heldout16`, one book per window of `--T` tokens, default 32768).  `mass.json` holds, per region, a
layers x heads table and the number of queries.

## Bands by head group (`tools/stream_static.py`)

Both commands run the unmodified model on 16 held-out PG-19 windows of 8192 tokens and need the per-query gates (`duoq`).  Rotary
planes are grouped as high-frequency (`fast`: period under 256 tokens), low-frequency (`slow`: from plane 38 on Qwen3, 33 on
Llama-3) and `mid` in between.

* `stats`: per head, the scores of the 256 nearest keys of every query split by band group: the mean score per distance (the
  distance profile) and the share of the score variance it explains, the mean attention per distance and each query's total
  variation from it, the mass on the 256 nearest keys, and the per-plane product of the mean un-rotated query and key (the closed
  form of the profile).  `python analysis/stream_static.py [model ...]` prints the summary by gate group; the table generator
  `analysis/paper_tables.py` reads the same file through it.
* `scramble`: perplexity (positions from `--skip`, default 1024) when one band group of every key gets a random phase in a set of
  heads only: all heads, the streaming or the retrieval half, the heads with gate 0 or gate 1, random heads with the same number
  per layer, and the layer-balanced sets.  The JSON has one entry `"<band> | <set>"` with the number of heads, the per-window
  losses and the perplexity; a rerun skips the entries it finds.

## Passkey needle (`lofar/heads/needle.py`, `tools/heads.py needle`, `tools/needle_fine.py`)

The passkey prompt of `lofar/eval/benchmarks/passkey.py` at 32768 tokens, once with the needle and once with the needle's tokens
replaced by filler of the same length, so every other token keeps its position; 10 keys at each of five depths (the needle ends
1024, T/4, T/2, 3T/4 and T - 4096 tokens before the end of the prompt).  The query is the position that predicts the key's first
digit; answer tokens before that digit are teacher forced in both conditions.  For that one row, computed densely in float32
(`tests/test_needle.py` checks it against FlexAttention's log-sum-exps), every head's attention is split into regions:

* `needle`: `sink_1`, `sink_128` (the first key, the first 128 keys), `needle` (the same span in the control), `recent_128` (the
  question) and `rest` (the filler).  The report takes the depths beyond 4096 tokens: retrieval heads are the heads with needle mass
  above `--thr` (0.1) when the needle is present; for all heads and for the retrieval heads it gives the needle mass lost when the
  needle is removed and the shares of it that move to the sinks, the question and the filler, and for the 20 heads with the most
  needle mass every region's mass with and without the needle.
* `tools/needle_fine.py`: the same prompts with the regions `first` (the first token), `instruction`, `sink_rest` (the other keys
  among the first 128), `needle`, `question`, `recent` (the other keys among the last 128) and `rest`; the array
  `mass[condition, depth, key, region, layer, head]` (condition 0 = with the needle) is what the paper's sink table is made from.

## Sink histogram (`lofar/heads/mass.py`, `tools/heads.py sinkhist`)

A head's mean sink mass does not say whether the head is a switch (on the sink for most queries, off it for the others) or keeps a
constant share there.  On the windows of `mass`, for every query from position 4224 (4096 + 128, where the sinks and the keys
within 4096 of the query share no key), `sinkhist` records the sink mass s of every head: a 20-bin histogram, its sum and sum of
squares, and by state (on the sink: s >= 0.5; off it) the mass on the query's last 128 keys, on keys 129 to 4096 back, and on
farther keys that are not sinks.  For 256 evenly spaced queries per window the whole row is computed in float32: the largest
non-sink probability, its share of the non-sink mass, the effective number of non-sink keys (exp of the entropy) and the distance
class of the largest key (`tests/test_sinkhist.py`).  The report gives, per set of heads (all, sink-dominated = mean above 0.5, the
others, and the passkey retrieval heads when `needle.npz` exists), the shares of queries below 0.1 and above 0.9, the switch index
Var(s) / (mean (1 - mean)) (1 for a pure switch, 0 for a constant share) and the numbers of the two states.

## Tests (one GPU each, `--model qwen3-4b` by default)

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python tests/test_heads.py       # masks, log-sum-exp, the forward against the engine, gates, data
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python tests/test_needle.py      # the dense query row against FlexAttention, the control prompt
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python tests/test_sinkhist.py    # the per-query accumulators against each other and the mean
