# Ported from NVIDIA/RULER scripts/data/tokenizer.py (HF branch only).  Apache-2.0.
from typing import List


class HFTokenizer:
    """Tokenizer from HF models (token COUNTS are what the generators use)."""

    def __init__(self, model_path) -> None:
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def text_to_tokens(self, text: str) -> List[int]:
        # same count as tokenizer.tokenize(text) (no special tokens), much faster on 100k-token texts
        return self.tokenizer.encode(text, add_special_tokens=False)

    def tokens_to_text(self, tokens: List[int]) -> str:
        return self.tokenizer.decode(tokens)


def select_tokenizer(tokenizer_type, tokenizer_path):
    if tokenizer_type == 'hf':
        return HFTokenizer(model_path=tokenizer_path)
    raise ValueError(f"Unknown tokenizer_type {tokenizer_type} (only 'hf' is vendored)")
