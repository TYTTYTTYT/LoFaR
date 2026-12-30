# Design of the engine and the evaluation harness

`lofar` is an inference engine for decoder language models with rotary position embeddings, and a harness that runs benchmarks on
it. Every position method (the native model, YaRN, NTK, Self-Extend, ReRoPE, DCA, DPE, Jet-Long, LoFaR) runs on the same kernels,
the same layer program and the same benchmark pipeline. Related documents: [SETUP.md](SETUP.md) (installation),
[USAGE.md](USAGE.md) (commands, methods, benchmarks, result layout),
[KERNELS.md](KERNELS.md) (GPU kernels and attention backends), [NEW_MODEL.md](NEW_MODEL.md) (adding a model),
[VERIFY.md](VERIFY.md) (correctness checks), [TUNING.md](TUNING.md) (hyperparameter search), [HEADS.md](HEADS.md) (head analysis),
and the [README](../README.md).

## Layers

Lower layers never import upper ones.

| Layer | Package | Holds | Depends on |
|---|---|---|---|
| kernels | `lofar.kernels` | fused CUDA layer kernels, the attention backends behind `attn()`, their PyTorch fallbacks | torch |
| model | `lofar.model` | registry of models, architecture read from `config.json` and the weight names, packed weights, plane frequencies | no kernel |
| methods | `lofar.methods` | position schemes as pure definitions, testable on CPU | torch |
| engine | `lofar.engine` | arena, layer program, prefill, decode, scheduling, capacity model, the LoFaR runtime | kernels, model, methods |
| eval | `lofar.eval` | benchmarks (data, prompts, scoring; no torch), pipeline, GPU workers, suite, report | the engine only through `Generator` |

A benchmark never touches a GPU. A method never touches a kernel. The engine never sees a dataset.

Beside the layers: `lofar/paths.py` (the roots outside the package: data, results, Hugging Face cache), `lofar/sources.py` (every
external source, pinned to a revision or commit), `lofar/data.py` (data preparation), `lofar/settings.py` (the paper's setting of
every model and method, read by the suite and the table generators), `lofar/cli.py` (the commands), `lofar/verify.py` (the engine
against Hugging Face) and `lofar/heads` (head analysis, [HEADS.md](HEADS.md)).

## Model

- **Architecture** (`model/spec.py`): `read_arch` builds an `Arch` from `config.json` and the weight names. Every supported family is
  one decoder block with switches: where the norms sit (pre, post, sandwich), QK norm (none, per head, over the whole projection),
  head counts, a dense gated MLP or a mixture of experts, sliding-window layers, keyless recurrent layers (Gated DeltaNet,
  JetBlocks). A block shape it does not know raises there. `model/registry.py` names the models ([NEW_MODEL.md](NEW_MODEL.md)).
- **Weights** (`model/weights.py`): read directly from the safetensors files and packed for the fused layer: q, k, v as one matrix,
  gate and up as one matrix, so a layer needs fewer matrix products.
- **Plane frequencies** (`model/rope.py`): taken from transformers' own rotary module, so YaRN and scaled tables are the
  reference's.

## Methods

A method is a `Scheme` (`methods/schemes.py`): an ordered list of passes. A pass is a key set per query row (a band of lags, or a
block of keys), a table that rotates the query and a key layout. Every pass is one attention call, and the passes of a row form one
softmax through a log-sum-exp merge. A method's relative position factorizes on each key set into a query part and a key part, so
the scores are the method's scores exactly.

- A method needs a second pass only where a key set needs other query and key operands. Rows inside a method's window read one pass.
- `graph_plan()` maps every decode pass to static buffers: a pass whose keys start at row 0 reads the store through a key count; a
  pass whose window moves reads a ring (row n at slot n mod period).
- `identical_to_base()` says when a generation stays inside the region where the method is the model itself. The harness then
  takes the native run's row for it (rows marked `"reused": "plain"`).
- DPE's far field differs per query head: its keys carry one layout per query head, the values stay per key head (`v_head_div`), in
  one attention call.
- `methods/options.py` fills every option a run does not set, from the model's training length alone, calibrated for 128k tokens.
- LoFaR (`methods/lofar.py`) has a runtime of its own, `engine/pin.py`, because its far pass depends on values computed on the way
  (the sink reference). Per layer it runs a near pass (exact RoPE within lag L_c), a sink pass (the first 128 keys: fast planes at
  the true lag, slow planes at lag L_c) and a far pass (the slow planes only, in a compact layout of 64 elements per head), merged
  into one softmax with the calibration on the far scores. `RECIPES` holds the recipe of each of the paper's six models.

## Engine

**Arena** (`engine/arena.py`). All key, value and row buffers of a process come from one block of GPU memory per GPU, allocated at
start. A session carves views out of it, so starting a session costs nothing and a captured CUDA graph keeps valid addresses from
one prompt to the next.

**Layer program** (`engine/engine.py`). Prefill and decode share it. One layer of a decode step:

    combine (h += z, norm)  ->  GEMM packed QKV  ->  qkv (QK norm, rotations, cache writes)
    ->  attention pass(es)  ->  merge  ->  GEMM o  ->  combine  ->  GEMM gate|up  ->  gate  ->  GEMM down

`combine`, `qkv`, `merge` and `gate` are fused kernels ([KERNELS.md](KERNELS.md)): one launch each instead of a chain of tensor
kernels. A mixture of experts computes the router and its top-k as Hugging Face does, then the expert products as grouped matrix
products over the token-expert pairs sorted by expert (`Engine.moe`): fixed shapes, no host synchronization.

**Prefill** (`engine/prefill.py`). Keys are written while the rows go through a layer, so a chunk needs only what its own
attention reads.
- One prompt runs in chunks of `cq` rows (32768 by default), its keys written directly into the decoder's store.
- Several prompts run right-padded as one chunk. Every pass is causal or reads strictly earlier rows, so real rows never read
  padded ones.
- A shared prefix is prefilled once; the prompts of a batch continue from it.
- The prefill runs eagerly. The chunk size (`cq` in the run spec) changes the tiles of the causal diagonal, and with them the
  rounding, so runs that are compared use the same chunk size.

**Decode** (`engine/decode.py`). One captured CUDA graph per GPU holds a whole step of all slots. Every position-dependent quantity
reaches the graph through device tensors (rows, tokens, key counts) that the host updates before each replay. The keys of a pass
are the first `count` rows of a static buffer, so nothing in the graph depends on Python values. With a PyTorch fallback backend
there are no graphs and the step runs eagerly.

**Scheduling** (`engine/generate.py`). `Generator` takes requests and returns tokens.
- Long prompts run one at a time on a single-slot decoder whose store the prefill writes directly.
- Short prompts share a continuous batch: finished slots are refilled from the queue. Sorting the prompts by content puts common
  prefixes (few-shot headers, chat preambles) next to each other.
- `forward()` is the teacher-forced pass (perplexity, passkey): no decoder, any length.
- All of this keeps the decisions of a plain greedy loop: end at EOS, at the budget, or at a stop string.
- LoFaR decodes one prompt at a time: its calibration is per slot. As for every method, a generation whose rows all stay where the
  method is the model itself (for LoFaR: inside the recent field) runs as the native model, batched.
- Models with sliding-window or keyless recurrent layers do not use the shared-prefix prefill.

## Numerics

- **Rounding.** The kernels compute in bf16 and round wherever the reference's tensor operations round. Sums over a million keys
  are sensitive to where the rounding happens, so this is part of the definition of a kernel, not an optimization detail.
- **RMSNorm** rounds twice in Llama and Qwen (`weight * x.to(bf16)`) and once in the families of `SINGLE_ROUND_NORM` in
  `model/spec.py`, OLMo-2 and Gemma 2 among them (`(weight * x).to(bf16)`); the switch is `Arch.norm_single`.
- **A new family** must pass `tests/test_bits.py`, which compares every operation of a layer with the reference's own tensor
  operations, bit by bit.
- **Comparing two paths.** Near-tied greedy tokens flip on any change of path (another batch size, another kernel, another GPU
  model). Two paths are therefore compared by NLL and by the log-odds of the reference's top two tokens on real text
  (`python -m lofar.cli verify`, `tests/test_decode.py`), not by the accuracy of a generation task.

## A model spread over GPUs

An engine over several GPUs cuts the model into shards of consecutive layers. A shard's weights, keys, values and working buffers
live on its GPU; only the hidden state of the rows crosses between shards, once per pass through the model. A prefill hands all
rows over (2 D bytes per token); a decode step replays one graph per GPU and hands over one vector per slot. The arithmetic is the
same on the same numbers: `tests/test_shards.py` requires bit-identical logits on one and on several GPUs, for every method,
prefill, decode, batch and shared prefix.

**Routing.** `engine/capacity.py` computes what a prompt needs without loading anything; each shard is charged its own weights
(the embedding on the first, the head on the last). The runner (`eval/runner.py`) works with GPU groups:
- a group is one GPU, or the k GPUs a model needs for its weights alone; with 8 GPUs and k = 4, two groups work side by side;
- prompts that fit one group go to one worker process per group;
- prompts that need more run last, with the model spread over as many GPUs as they need;
- a model whose weights do not fit the GPUs given is refused at the start; prompts that no number of the GPUs holds are named at
  the start, left out, and the run ends with an error after everything else is stored.

**Prefill pipeline.** A prefill of one prompt over several shards runs as a pipeline when every layer has key buffers of its own:
the shards take the chunks in a wavefront, shard s chunk c − s while shard 0 takes chunk c, without a host synchronization, so the
GPUs work at once. Each (layer, chunk) step is the step of the sequential order, so the results are bit-identical
(`tests/test_shards.py`).
- The decoder's own buffers are per layer (native model, YaRN, NTK, a prefix store).
- The scratch of the other paths is per layer when it fits next to what the prompt already holds (`pipeline_room` in
  `engine/generate.py`): the extra key layouts of ReRoPE, DCA, Self-Extend, Jet-Long and DPE, the standard keys of the LoFaR
  runtime, and the buffers of a teacher-forced pass.
- Otherwise the shards run one after the other: also for a batched prefill of several prompts and for models with sliding-window
  layers.
- `LOFAR_PIPELINE=0` turns the pipeline off.

**Decode pipeline.** A batched decode step over S shards can run the slots as S micro-batches through the shards in a wavefront.
A cost model weighs the bytes a shard reads per step: its weights (for a mixture of experts, the experts the slots' tokens hit),
read once per micro-batch, against the keys and values of its layers. A step predicted below 0.8 of the sequential one is
pipelined. The matrix products of a micro-batch have fewer rows, so the values differ from those of one batch at the bf16 level and
near ties can flip. `LOFAR_DECODE_PIPELINE=auto|1|0` (`auto`: the cost model; `1`: always; `0`: never).

## Memory

All sizes follow from the architecture (`Arch` in `model/spec.py`); `engine/capacity.py` holds the formulas, and
`capacity.gpus_needed(method, arch, rows)` returns the number of GPUs a prompt takes.

| What | Size |
|---|---|
| weights | bf16: 2 bytes per parameter |
| keys and values of a generation, native model | 2 × layers × key heads × head dim × 2 bytes per token (`Arch.kv_bytes_per_token`) |
| the same under LoFaR | (head dim + 64) × key heads × 2 bytes per token and layer, plus the recent ring and the sinks: three quarters of the native store at head dim 128 |
| the same under a method with a second key layout at bounded lag | the native store plus a ring of that window |
| the same under DPE | the native store plus, when the plane mask differs inside a key head, one key layout per further query head of a key head |
| sliding-window layer | a ring of its window, under every method |
| reserve outside the arena | about 6 GiB plus 5 KB per row (`capacity.heap_gb`; `LOFAR_HEAP_SCALE` scales it) |

Examples: with 8 key heads of dimension 128, a model of 32 layers stores 128 KiB per token (16 GiB at 128k tokens, 128 GiB at 1M);
with 32 key heads (no key-head sharing) and 32 layers, 512 KiB per token (64 GiB at 128k).

**A teacher-forced pass** holds much less: only the layer being computed holds keys. A key layout read at bounded lag (the near
field of ReRoPE, Jet-Long, Self-Extend) is kept as a window of lag + chunk rows, so a pass of T rows holds the hidden state of the
rows, one full key layout and the values. With D = 4096 and 32 key heads of dimension 128 that is 24 KiB per row: 96 GiB at 4M rows.
This is why perplexity and passkey run to 4M tokens on one large GPU, while generation at 1M tokens can need the model spread over
several.

## Evaluation

    plan (items, done, reuse)  ->  tokenize pool  ->  GPU workers  ->  scoring pool  ->  writer  ->  report

Each stage runs on its own, so the GPU never waits for tokenization or scoring (`eval/pipeline.py`).

- **Benchmark contract** (`eval/core.py`). A benchmark describes data, prompts, stopping and scoring: `encode(item, tok)` and
  `gen(item, tok)` run in a tokenizer process, `score(item, text, info)` in a scoring process. It never imports torch.
- **Plan.** The items of a benchmark, minus what the results file holds, minus what native rows settle for this method.
- **Tokenize.** A pool of CPU workers tokenizes at run time; token ids are never stored.
- **GPU workers.** One process per GPU group, each with its own engine (`eval/runner.py`).
- **Score and write.** A pool decodes, extracts and scores; the main process appends rows to the results file. A crash loses only
  the items in flight, and a rerun of the same command resumes.
- **Suite** (`eval/suite.py`). The paper's matrix for one model as data: jobs with dependencies (the native run before the methods
  that reuse its rows) and a GPU count each, started greedily on whatever GPU is free, resumable from the result files. A model of
  the paper runs every method at its setting in `lofar/settings.py`; any other model runs the methods' defaults.
- **Teacher-forced jobs** (`eval/teacher.py`): perplexity along a book stream, passkey retrieval and the passkey length sweep.

The commands, the result layout and the report are described in [USAGE.md](USAGE.md).
