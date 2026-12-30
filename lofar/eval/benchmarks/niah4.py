"""4-needle NIAH of STRING / DPE (the Llama 3 "multi-needle" setting).  Prompts need the
tokenizer: the haystack is a token window of the essays, so encode() builds them; items hold only the keys and depths."""
import json
import os

import numpy as np

from lofar.eval.benchmarks.common import BenchRuns, THINK_BUDGET, chat_ids
from lofar.eval.core import Gen
from lofar.paths import RULER_CACHE


def found(keys, pred):
    p = pred.lower()
    return sum(k.lower() in p for k in keys)


def answer_text(response, think):
    """Thinking mode: only the text after </think> counts (the needles copied into the reasoning are not an answer;
    a response that never closes its reasoning has no answer)."""
    if not think:
        return response
    return response.split("</think>")[-1] if "</think>" in response else ""


class Niah4Stop:
    """All four numbers are out: the score can no longer change."""

    def __init__(self, keys, think=False):
        self.keys, self.think = keys, think

    def __call__(self, text):
        return found(self.keys, answer_text(text, self.think)) == 4


class Niah4(BenchRuns):
    """4-needle NIAH of STRING / DPE (the Llama 3 "multi-needle" setting): Paul Graham essays as the haystack, four
    6-digit "magic numbers" at random depths (one per quarter of the document), greedy 128 tokens, a sample passes when
    at least 2 of the 4 numbers appear in the output.  Items are built on the fly from (length, seed) with the model's
    tokenizer, so the same ids give the same needles and depths for every model."""
    name, max_new = "niah4", 128
    report_keys = ("T",)
    TASK = ("There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. I will quiz you "
            "about the important information there.\n")
    QUESTION = "\n\nWhat are the magic numbers mentioned in the provided text?\n"
    HINT = ("The magic numbers appear only in sentences of the form \"One of the magic number is: <number>.\"; "
            "ignore any other numbers in the text.\n")
    prefix = "The numbers are"
    ESSAYS = f"{RULER_CACHE}/PaulGrahamEssays.json"
    LENS = {"qwen3-8b": [32768, 65536, 131072, 262144, 524288, 1048576],
            "llama3-8b": [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]}

    def __init__(self, model="qwen3-8b", hint=False, think=False, think_budget=THINK_BUDGET, lens=None, raw=False):
        """hint: tell the model the needle sentence pattern.  think: Qwen thinking mode, no answer prefix, 1024 new tokens, still
        greedy.  think_budget does nothing here but names the run directory.  lens: other lengths than
        the model's list (same run directory and item ids "L<T>_s<i>": e.g. [8192, 16384] adds the lengths below a 32k window)."""
        super().__init__(model)
        self.raw = bool(raw)                    # base model: plain text, no chat template (as RULER's base template)
        self.hint, self.think, self.think_budget, self._ids = hint, think, think_budget, {}
        if think:
            self.prefix, self.max_new = "", 1024              # the model thinks first, then answers; no forced prefix
        self.lens = list(lens) if lens else self.LENS["qwen3-8b" if model.startswith("qwen") else "llama3-8b"]   # 8k-window models (Llama-3, OLMo 2) start at 8k
        # LOFAR_N4_LENS adds lengths to the model's list in the same run directory (set by tools/niah_topup.py and tools/short_cells.py); item ids are
        # per length, so the stored rows stay valid and nothing else changes
        more = [int(x) for x in os.environ.get("LOFAR_N4_LENS", "").split(",") if x.strip()]
        if more and not lens:
            self.lens = sorted(set(self.lens) | set(more))

    @staticmethod
    def N(T):
        # items per length, the same at every length.  LOFAR_N4_N raises it; seeds 0..N-1 are fixed per (length, index), so the
        # first 20 items stay the same and every method gets the same items
        return int(os.environ.get("LOFAR_N4_N", 20))

    def load(self):
        items = []
        for T in self.lens:
            for i in range(self.N(T)):
                rng = np.random.default_rng([T, i, 4])
                keys = [str(int(rng.integers(100000, 1000000))) for _ in range(4)]
                depths = [float((k + rng.uniform(0, 1)) / 4 * 0.99) for k in range(4)]
                items.append({"id": f"L{T}_s{i}", "T": T, "seed": i, "keys": keys, "depths": depths, "answer": keys,
                              "offset": int(rng.integers(0, 10**9))})
        return items

    def essay_ids(self, tok):
        k = getattr(tok, "name_or_path", "")
        if k not in self._ids:
            text = json.load(open(self.ESSAYS))["text"]
            self._ids[k] = tok(text, add_special_tokens=False).input_ids
        return self._ids[k]

    def prompt(self, it, tok):
        overhead = len(tok(self.TASK + self.QUESTION + self.prefix).input_ids) + 40 + self.max_new   # template, needles, generation room
        budget = it["T"] - overhead
        ids = self.essay_ids(tok)
        start = it["offset"] % len(ids)
        hay = [ids[(start + j) % len(ids)] for j in range(budget)]
        text = tok.decode(hay)
        needles = [f" One of the magic number is: {k}. " for k in it["keys"]]
        for d, nd in sorted(zip(it["depths"], needles), reverse=True):   # insert from the back so earlier offsets stay valid
            pos = text.find(". ", int(d * len(text)))
            pos = len(text) if pos < 0 else pos + 1
            text = text[:pos] + nd + text[pos:]
        return self.TASK + text + self.QUESTION + (self.HINT if self.hint else "")

    def encode(self, it, tok):
        if self.raw:
            return tok(self.prompt(it, tok) + "\n" + self.prefix).input_ids
        return chat_ids(tok, self.prompt(it, tok), self.think, self.prefix)

    def gen(self, it, tok):
        return Gen(max_new=self.max_new, stop_text=Niah4Stop(it["keys"], self.think))

    def grade(self, it, pred):
        n = found(it["keys"], answer_text(pred, self.think))
        return n, bool(n >= 2)

    def meta(self, it):
        return {"T": it["T"], "depths": [round(d, 3) for d in it["depths"]]}

    def aggregate(self, rows):
        """Pass rate in %, overall and per length ("T<length>"), mean needles found per length ("found_T<length>"), samples ("n_T<length>")."""
        rows = list({r["id"]: r for r in rows}.values())
        out = {"overall": 100 * sum(r["correct"] for r in rows) / len(rows)} if rows else {}
        for T in sorted({r["T"] for r in rows}):
            g = [r for r in rows if r["T"] == T]
            out.update({f"T{T}": 100 * sum(r["correct"] for r in g) / len(g), f"found_T{T}": float(np.mean([r["extracted"] for r in g])), f"n_T{T}": len(g)})
        return out

    def report_more(self, rows):
        print("   needles found (mean of 4) by T: " + "   ".join(
            f"{T} {np.mean([r['extracted'] for r in rows if r['T'] == T]):.2f}" for T in sorted({r['T'] for r in rows})))
