"""What the benchmark modules share: paths and model names, the chat / decode helpers, the layouts of the
result files.  No torch here, and nothing above the contract in eval/core.py.

Three things a resumable harness needs beyond the contract live on Base, because the layouts differ:
  row_id(row)                       item id of a stored row (RULER and LongMemEval rows have no "id" field)
  row_path(root, model, tag, row)   file a new row is appended to (RULER keeps one file per task)
  read_rows(root, model, tag)       the stored rows of a run, one per item, last wins
`root` of results_path is the outputs folder, OUTPUTS below.  Gen.eos = None means eos_ids(tok)."""
import glob
import hashlib
import json
import os

from lofar.eval.core import Benchmark
from lofar.model.registry import ENTRIES
from lofar.paths import HF, OUTPUTS, REPO

R = REPO
REPOS = {e.name: e.repo for e in ENTRIES.values()}
BUCKETS = [(0, 32768, "<=32k"), (32768, 131072, "32k-128k"), (131072, 262144, "128k-262k"), (262144, 800000, "262k-800k"), (800000, 10**9, ">800k")]
ROPE_OUT = {"qwen3-8b": "rope_qwen", "llama3-8b": "rope_llama3", "llama3-8b-instruct": "rope_llama3i", "llama3.1-8b-instruct": "rope_llama31i",
            "olmo2-7b-instruct": "rope_olmo2i"}     # <root>/<folder>/long: passkey and perplexity files of a model; others: rope_<name>
RESULTS = "results_lofar.jsonl"              # the file new rows go to; every reader globs results_*.jsonl
THINK_BUDGET = 16384


def rope_dir(root, model):
    return f"{root}/{ROPE_OUT.get(model, 'rope_' + model.replace('-', ''))}/long"


def model_suffix(model):
    """Folder suffix of a model; Qwen3-8B, the default model, has none."""
    return "" if model == "qwen3-8b" else "_" + model.replace("-", "")


def chat_template(tok, messages, **kw):
    """tok.apply_chat_template(messages, tokenize=False, ...), with a system turn folded into the first user turn (system text, blank
    line, user text) for a template without a system role (Gemma 2 raises on one), as Gemma's own documentation suggests."""
    if messages and messages[0]["role"] == "system":
        try:
            return tok.apply_chat_template(messages, tokenize=False, **kw)
        except Exception as e:                      # noqa: BLE001  (jinja's TemplateError: "System role not supported")
            if "system" not in str(e).lower():
                raise
        rest = [dict(m) for m in messages[1:]]
        rest[0]["content"] = messages[0]["content"] + "\n\n" + rest[0]["content"]
        messages = rest
    return tok.apply_chat_template(messages, tokenize=False, **kw)


def chat_ids(tok, text, think=False, prefix=""):
    """One user turn through the model's chat template (add_generation_prompt, Qwen3 enable_thinking=think), tokenized
    without extra special tokens (the template carries the BOS), plus an optional answer prefix after the assistant header."""
    chat = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, enable_thinking=bool(think))
    return tok(chat + prefix, add_special_tokens=False).input_ids


def clean_up_tokenization(s):
    """transformers 4.x PreTrainedTokenizerBase.clean_up_tokenization, verbatim."""
    return (s.replace(" .", ".").replace(" ?", "?").replace(" !", "!").replace(" ,", ",").replace(" ' ", "'")
            .replace(" n't", "n't").replace(" 'm", "'m").replace(" 's", "'s").replace(" 've", "'ve").replace(" 're", "'re"))


def hf4_cleanup(tok):
    """Whether transformers 4.x cleans up decoded text for this tokenizer: its config's clean_up_tokenization_spaces
    (Llama-3: true, Qwen3: false).  transformers 5 ignores the flag for BPE tokenizers."""
    v = (getattr(tok, "init_kwargs", None) or {}).get("clean_up_tokenization_spaces")
    return bool(getattr(tok, "clean_up_tokenization_spaces", False) if v is None else v)


def hf4_decode(tok, ids):
    """tok.decode(ids, skip_special_tokens=True) as transformers 4.x returns it (the official LongBench pipelines and the
    published Llama-3 numbers): clean_up_tokenization applied when the tokenizer config asks for it."""
    s = tok.decode(ids, skip_special_tokens=True)
    return clean_up_tokenization(s) if hf4_cleanup(tok) else s


_CLEANUP = {}


def model_cleanup(model):
    """hf4_cleanup of a model's tokenizer, read from its tokenizer_config.json: score() runs in a process without a tokenizer."""
    if model not in _CLEANUP:
        from lofar.model.spec import snapshot
        f = snapshot(REPOS[model]) + "tokenizer_config.json"
        _CLEANUP[model] = bool(json.load(open(f)).get("clean_up_tokenization_spaces", False))
    return _CLEANUP[model]


def eos_ids(tok):
    """What Gen.eos = None means: the tokenizer's EOS plus the chat and document ends in its vocabulary."""
    eos = {tok.eos_token_id} | {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<end_of_turn>")}
    return {e for e in eos if isinstance(e, int) and 0 <= e < len(tok) and e != tok.unk_token_id}


def item_seed(item_id):
    """Sampling seed of an item (sampled modes are reproducible per item)."""
    return int(hashlib.md5(item_id.encode()).hexdigest()[:8], 16)


def rounded(info, digits):
    return {k: (round(v, digits) if isinstance(v, float) else v) for k, v in info.items()}


def read_jsonl(path):
    """Rows of a results file; a line cut by a crash is skipped, its item simply runs again."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def sample_extra(presence_penalty=0.0, repetition_penalty=1.0, no_repeat_ngram=0):
    """Repetition-handling sampler options (thinking mode only), {} when none."""
    e = {}
    if presence_penalty:
        e["presence_penalty"] = float(presence_penalty)
    if repetition_penalty != 1.0:
        e["repetition_penalty"] = float(repetition_penalty)
    if no_repeat_ngram:
        e["no_repeat_ngram"] = int(no_repeat_ngram)
    return e


def sample_suffix(e):
    return "".join(f"_{k}{e[v]:g}" for k, v in (("pp", "presence_penalty"), ("rp", "repetition_penalty"), ("nng", "no_repeat_ngram")) if v in e)


class Base(Benchmark):
    def __init__(self, model="qwen3-8b"):
        self.model = model

    def row_id(self, row):
        return row["id"]

    def row_path(self, root, model, tag, row):
        return self.results_path(root, model, tag)

    def result_files(self, root, model, tag):
        """Every file that may hold rows of this run."""
        return [self.results_path(root, model, tag)]

    def read_rows(self, root, model, tag):
        rows = {}
        for f in self.result_files(root, model, tag):
            if os.path.exists(f):
                for r in read_jsonl(f):
                    rows[self.row_id(r)] = r
        return list(rows.values())

    def report(self, rows, where=""):
        """Text report of a run: one line of the aggregate; a family with its own report overrides this."""
        print(f"== {self.name} / {os.path.basename(where)}: " + "  ".join(f"{k} {v:.2f}" for k, v in self.aggregate(rows).items()))


class BenchRuns(Base):
    """The layout and the row format of the runs under bench/: <root>/bench/<out root>/<tag>[_tr<N>]/results_*.jsonl, one row per
    item.  A subclass gives grade(item, pred) -> (extracted, correct) and meta(item).  The variant tag comes
    from the method; only the _tr<N> of a truncated run is the benchmark's."""
    graded = False                                 # True: per-item score in [0, 1], stored as both "correct" and "score"
    path_options = ("hint", "think", "think_budget", "lb_prompt", "trunc", "per_task", "tasks", "presence_penalty", "repetition_penalty", "no_repeat_ngram", "raw")
    hint, think, think_budget, lb_prompt, trunc, per_task = False, False, THINK_BUDGET, "official", 0, 0
    raw = False                                    # base-model protocol: the benchmark's plain-text prompt, no chat template
    sample_extra = {}
    report_keys = ()

    def set_sample_extra(self, e):
        if e:
            if not self.think:
                raise ValueError("presence_penalty / repetition_penalty / no_repeat_ngram apply to the sampled thinking mode (lbv2 / ib think=True)")
            self.sample_extra = e

    def run_root(self, root, model):
        """<root>/bench/<name><model suffix><option suffixes>: the folder of the runs of one benchmark setting."""
        return (f"{root}/bench/{self.name}" + model_suffix(model) + ("_raw" if self.raw else "")
                + ("_hint" if self.hint else "") + ("_think" if self.think else "")
                + (f"{self.think_budget}" if self.think and self.think_budget != THINK_BUDGET else "")
                + sample_suffix(self.sample_extra)
                + {"order": "_order", "order_cond": "_ordercond", "order_v3": "_orderv3"}.get(self.lb_prompt, "" if self.lb_prompt == "official" else "_" + self.lb_prompt))

    def out_dir(self, root, model, tag):
        return f"{self.run_root(root, model)}/{tag}" + (f"_tr{self.trunc}" if self.trunc else "")       # truncated runs get their own directory

    def results_path(self, root, model, tag):
        return f"{self.out_dir(root, model, tag)}/{RESULTS}"

    def result_files(self, root, model, tag):
        return glob.glob(f"{self.out_dir(root, model, tag)}/results_*.jsonl")      # unsorted: glob order decides which duplicate row wins

    def check_run_meta(self, root, model, tag):
        """--per-task is not in the tag: record it, refuse a different cap in the same directory (the report would silently mix
        subsets)."""
        if self.per_task:
            d = self.out_dir(root, model, tag)
            os.makedirs(d, exist_ok=True)
            mf = f"{d}/run_meta.json"
            meta = json.load(open(mf)) if os.path.exists(mf) else {}
            if meta.get("per_task", self.per_task) != self.per_task:
                raise ValueError(f"{d} holds a per_task {meta['per_task']} run; this call asks for {self.per_task}")
            json.dump(dict(meta, per_task=self.per_task), open(mf, "w"))

    def first_per_task(self, items):
        """The first per_task items of every task (ids "<task>/<id>")."""
        if not self.per_task:
            return items
        seen = {}
        return [x for x in items if seen.setdefault(x["id"].split("/")[0], []).append(x["id"]) or len(seen[x["id"].split("/")[0]]) <= self.per_task]

    def postprocess(self, text):
        return text

    def meta(self, item):
        return {}

    def grade(self, item, pred):
        raise NotImplementedError

    def score(self, item, text, info):
        pred = self.postprocess(text)
        err = None
        try:
            ext, ok = self.grade(item, pred)
        except (ValueError, TypeError, OverflowError) as e:     # an official metric that cannot parse a legal output: the item is wrong, not missing
            ext, ok, err = None, 0.0, repr(e)[:200]
        row = {"id": item["id"], "pred": pred, **({"pred_raw": text} if text != pred else {}), "extracted": ext, "answer": item["answer"], "correct": ok,
               **({"score": ok} if self.graded else {}), **self.meta(item), **rounded(info, 2), **({"score_error": err} if err else {})}
        row.setdefault("peak_gb", [])                   # memory, when the worker reports it
        row.setdefault("error", None)
        return row

    def report(self, rows, where=""):
        """Accuracy overall, by prompt length and by each of report_keys, then report_more."""
        if not rows:
            return
        acc = lambda rs: f"{100 * sum(r['correct'] for r in rs) / len(rs):5.1f}% (n={len(rs)})"
        print(f"== {self.name} / {os.path.basename(where)}: overall {acc(rows)}; no answer extracted {sum(r['extracted'] is None for r in rows)}")
        print("   by tokens:     " + "   ".join(f"{lab} {acc(rs)}" for a, b, lab in BUCKETS if (rs := [r for r in rows if a < r['prompt_len'] <= b])))
        for key in self.report_keys:
            if key in rows[0]:
                print(f"   by {key}: " + "   ".join(f"{v} {acc([r for r in rows if r[key] == v])}" for v in sorted({r[key] for r in rows})))
        self.report_more(rows)

    def report_more(self, rows):
        pass
