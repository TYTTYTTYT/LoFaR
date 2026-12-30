"""The models under evaluation.  train: the length the model was trained at.  A new model of a supported family: one line."""
import dataclasses

from lofar.model.spec import Arch, read_arch


@dataclasses.dataclass(frozen=True)
class Entry:
    name: str
    repo: str
    train: int
    tokens_of: str = ""          # model with the same tokenizer whose token-level benchmark data this one shares
    tok: str = ""                # repo whose tokenizer files the model's snapshot lacks (python -m lofar.data prepare links them in)
    chat: str = ""               # repo whose chat template a base model borrows (linked in the same way; Olmo Hybrid takes
                                 # Olmo-3-7B-Instruct's)
    raw: bool = False            # base-model protocol: every benchmark with a raw option runs its plain-text prompt
                                 # (no chat template) unless raw=False is passed explicitly; results go to the *_raw folders


ENTRIES = {e.name: e for e in (
    Entry("qwen3-0.6b", "Qwen/Qwen3-0.6B", 32768, "qwen3-8b"),
    Entry("qwen3-4b", "Qwen/Qwen3-4B", 32768, "qwen3-8b"),
    Entry("qwen3-8b", "Qwen/Qwen3-8B", 32768),
    # a QK-norm model trained on long contexts (262k window, rope_theta 5e6, no scaling), for the far band-drop test
    # (tools/band_drop.py); same tokenizer as Qwen3-8B, template without <think>
    Entry("qwen3-4b-instruct", "Qwen/Qwen3-4B-Instruct-2507", 262144, "qwen3-8b"),
    Entry("qwen3-14b", "Qwen/Qwen3-14B", 32768, "qwen3-8b"),
    Entry("qwen3-32b", "Qwen/Qwen3-32B", 32768, "qwen3-8b"),
    Entry("qwen3-30b-a3b", "Qwen/Qwen3-30B-A3B", 32768, "qwen3-8b"),           # MoE (qwen3_moe), 32k native as Qwen3-8B
    Entry("qwen3-235b-a22b", "Qwen/Qwen3-235B-A22B", 32768, "qwen3-8b"),
    Entry("llama3-8b", "meta-llama/Meta-Llama-3-8B", 8192),
    Entry("llama3-8b-instruct", "meta-llama/Meta-Llama-3-8B-Instruct", 8192),
    Entry("llama3.1-8b-instruct", "meta-llama/Llama-3.1-8B-Instruct", 131072, "llama3-8b"),
    Entry("olmo2-7b-instruct", "allenai/OLMo-2-1124-7B-Instruct", 4096),
    Entry("gemma2-2b-it", "google/gemma-2-2b-it", 8192),                       # sliding-window hybrid: every other layer has
    Entry("gemma2-9b-it", "google/gemma-2-9b-it", 8192, "gemma2-2b-it"),       # sliding-window attention (spec.py, Arch.sliding)
    # Olmo Hybrid 7B (Gated DeltaNet : attention 3:1): the checkpoint after mid-training (RoPE, 8k window) is the model LoFaR extends;
    # the released one (main, after the long-context stage: RoPE dropped, trained on long text to 64k) is its long-context reference.
    # Neither snapshot carries tokenizer files; the repo's fix branch copies Olmo 3's.  Both are base models: they borrow the chat template
    # of Olmo-3-7B-Instruct (same vocabulary; its turns end with <|im_end|>, which eos_ids stops on).
    Entry("olmo-hybrid-7b-s2", "allenai/Olmo-Hybrid-7B@stage2-ingredient1+2-step23842", 8192, tok="allenai/Olmo-3-1025-7B", raw=True,
          chat="allenai/Olmo-3-7B-Instruct"),
    Entry("olmo-hybrid-7b", "allenai/Olmo-Hybrid-7B@main", 65536, "olmo-hybrid-7b-s2", tok="allenai/Olmo-3-1025-7B", chat="allenai/Olmo-3-7B-Instruct", raw=True),
    # Jet-Nemotron-4B (NVIDIA): 26 JetBlocks (gated delta rule + dynamic convolution, no position), 7 sliding-window and 3
    # full-attention layers (RoPE 1e6, qkv bias); a base model, 32k by its config
    Entry("jet-nemotron-4b", "jet-ai/Jet-Nemotron-4B", 32768, "qwen3-8b", raw=True),   # Qwen2.5 tokenizer = Qwen3 encoding
)}


def entry(name) -> Entry:
    return ENTRIES[name]


def arch(name) -> Arch:
    return read_arch(ENTRIES[name].repo)
