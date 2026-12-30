"""DuoAttention's training data (duo_attn/data.py, MultiplePasskeyRetrievalDataset, github.com/mit-han-lab/duo-attention at fe93c31),
ported line for line; only the random numbers come from a seeded torch.Generator instead of the global generator of four loader workers.

A haystack of BookSum chapters (sources.BOOKSUM, the `text` column in file order, concatenated until it holds context_length_max tokens);
each sample takes its first L tokens (L from 50 lengths evenly spaced in [context_length_min, context_length_max]), inserts 10 needles
"Remeber this sequence of words, it's the <ordinal> passkey to the vault: <32 NATO words>" (the official typo kept) at sorted depths
drawn from 1000 depths in [0.05, 0.95], then asks for all ten passkeys in order.  The labels are every question-and-answer token; the
rest (the book prompt) is -100.  The official length pad to a multiple of 16 is kept with its operator-precedence slip: its condition
`a + b + c % 16 != 0` always holds, so 1 to 16 tokens from the end of the haystack are appended (16 when the length is already a
multiple of 16)."""
import torch

from lofar import sources
from lofar.paths import hf_snapshot

PASSKEY_ALPHABET = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliett", "kilo", "lima", "mike",
                    "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee",
                    "zulu"]
ORDINAL_NUMBERS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth",
                   "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth"]
NEEDLE = "Remeber this sequence of words, it's the {ordinal_number} passkey to the vault: "
QUESTION = "Based on the content of the book, what is the {ordinal_number} passkey to the vault?\nPasskey: "
PROMPT1 = "<|im_start|> This is a very long story book: <book> "
PROMPT2 = " </book>.\n\n"
SEPARATOR = "\n\n"


def booksum_texts():
    """The haystack source in file order (an iterator of strings)."""
    import pyarrow.parquet as pq
    repo, rev, name = sources.BOOKSUM
    f = pq.ParquetFile(hf_snapshot(repo, "dataset", rev).rstrip("/") + "/" + name)
    for batch in f.iter_batches(batch_size=16, columns=["text"]):
        yield from batch.column(0).to_pylist()


class MultiPasskey:
    def __init__(self, tokenizer, context_length_min=1000, context_length_max=32000, context_lengths_num_intervals=50,
                 depth_ratio_num_intervals=1000, min_depth_ratio=0.05, max_depth_ratio=0.95, num_passkeys=10, passkey_length=32,
                 buffer_size=300, seed=42, texts=None):
        self.tok = tokenizer
        self.gen = torch.Generator().manual_seed(seed)
        self.num_passkeys, self.passkey_length = num_passkeys, passkey_length
        self.depth_ratio_num_intervals = depth_ratio_num_intervals
        self.context_length_intervals = torch.linspace(context_length_min, context_length_max, context_lengths_num_intervals,
                                                       dtype=torch.int)
        self.depth_ratio_intervals = torch.linspace(min_depth_ratio, max_depth_ratio, depth_ratio_num_intervals)

        haystack = ""
        for sample in (texts if texts is not None else booksum_texts()):
            if len(self.encode(haystack, True)) >= context_length_max:
                break
            haystack += sample
        haystack = self._trim(haystack, context_length_max)

        self.needle_tokens_list = [self.encode(NEEDLE.format(ordinal_number=o)) for o in ORDINAL_NUMBERS[:num_passkeys]]
        self.retrieval_question_tokens_list = [self.encode(QUESTION.format(ordinal_number=o)) for o in ORDINAL_NUMBERS[:num_passkeys]]
        self.haystack_tokens = self.encode(haystack)
        self.seperator_tokens = self.encode(SEPARATOR)
        self.prompt1_tokens = self.encode(PROMPT1, True)
        self.prompt2_tokens = self.encode(PROMPT2)

        passkey_tokens = self.encode(self._generate_passkey())
        needle_tokens = self.needle_tokens_list[0] + passkey_tokens
        other_input_len = (len(self.prompt1_tokens) + len(self.prompt2_tokens)
                           + (len(self.seperator_tokens) + len(needle_tokens) + len(self.seperator_tokens)
                              + len(self.retrieval_question_tokens_list[0]) + len(passkey_tokens)) * num_passkeys)
        if len(self.haystack_tokens) + other_input_len > context_length_max - buffer_size:
            self.haystack_tokens = self.haystack_tokens[: context_length_max - buffer_size - other_input_len]

    def encode(self, text, special=False):
        return self.tok.encode(text, add_special_tokens=special)

    def _trim(self, context, context_length):
        tokens = self.encode(context)
        return self.tok.decode(tokens[:context_length]) if len(tokens) > context_length else context

    def _generate_passkey(self):
        return " ".join(PASSKEY_ALPHABET[i] for i in torch.randint(0, len(PASSKEY_ALPHABET), (self.passkey_length,), generator=self.gen))

    def __len__(self):
        return len(self.context_length_intervals)

    def __getitem__(self, i):
        """dict(input_ids: list of ints, labels: list of ints, -100 outside the question-and-answer part)."""
        context_length = int(self.context_length_intervals[i])
        perm = torch.randperm(self.depth_ratio_num_intervals, generator=self.gen)[: self.num_passkeys]
        depth_ratios = self.depth_ratio_intervals[perm].sort().values
        passkey_tokens_list = [self.encode(self._generate_passkey()) for _ in range(self.num_passkeys)]
        context = self._insert_needle(context_length, depth_ratios, passkey_tokens_list)
        return self._construct_input(context, passkey_tokens_list)

    def _insert_needle(self, context_length, depth_ratios, passkey_tokens_list):
        haystack_tokens = self.haystack_tokens[:context_length]
        context, last = [], 0
        for i, (depth_ratio, passkey_tokens) in enumerate(zip(depth_ratios, passkey_tokens_list)):
            point = int(len(haystack_tokens) * depth_ratio)
            context += (haystack_tokens[last:point] + self.seperator_tokens + self.needle_tokens_list[i] + passkey_tokens
                        + self.seperator_tokens)
            last = point
        return context + haystack_tokens[last:]

    def _construct_input(self, context_tokens, passkey_tokens_list):
        qa_tokens = []
        for passkey_tokens, question_tokens in zip(passkey_tokens_list, self.retrieval_question_tokens_list):
            qa_tokens += question_tokens + passkey_tokens + self.seperator_tokens
        context_tokens = self.prompt1_tokens + context_tokens
        if len(context_tokens) + len(qa_tokens) + len(self.prompt2_tokens) % 16 != 0:        # sic (official precedence)
            pad_len = 16 - (len(context_tokens) + len(qa_tokens) + len(self.prompt2_tokens)) % 16
            context_tokens += self.haystack_tokens[-pad_len:]
        context_tokens += self.prompt2_tokens
        input_ids = context_tokens + qa_tokens
        assert len(input_ids) % 16 == 0
        return dict(input_ids=input_ids, labels=[-100] * len(context_tokens) + qa_tokens)

    def batches(self, steps):
        """`steps` samples in the order of a shuffled loader (a new permutation of the lengths every epoch, batch size 1)."""
        n = 0
        while True:
            for i in torch.randperm(len(self), generator=self.gen).tolist():
                if n == steps:
                    return
                yield self[i]
                n += 1
