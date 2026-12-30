"""RULER, official protocol.  The samples are the jsonl files built by lofar.eval.ruler_tasks for each tokenizer (tools/ruler_prepare.py);
constants and the official string match live there.

Rows: <root>/ruler/long<model suffix>/<length>/<tag>/<task>.jsonl, one file per task, so results_path is the run directory and
row_path the file of a row.  Generation stops at EOS, at the task budget, or once every reference string has appeared (any
one for qa): the score can no longer change."""
from lofar.eval.benchmarks.common import Base, model_suffix, read_jsonl, rounded
from lofar.paths import RULER_DATA
from lofar.eval.core import Gen
from lofar.model.registry import ENTRIES


def constants():
    """ruler_tasks.constants (SYNTHETIC, TASKS, TASK_ORDER, sample_score).  Imported on first use: the package pulls in its task generators."""
    from lofar.eval.ruler_tasks import constants as c
    return c


# One set of prompts per tokenizer family (RULER cuts the haystack to the token budget): the tokenizer that builds them
FAMILIES = {"qwen3": "Qwen/Qwen3-8B", "llama3": "meta-llama/Meta-Llama-3-8B-Instruct", "olmo2": "allenai/OLMo-2-1124-7B-Instruct", "gemma2": "google/gemma-2-2b-it"}
_FAMILY = {"qwen3-8b": "qwen3", "llama3-8b": "llama3", "llama3-8b-instruct": "llama3", "olmo2-7b-instruct": "olmo2", "gemma2-2b-it": "gemma2",
           "olmo-hybrid-7b-s2": "olmo2"}    # Olmo Hybrid reads Olmo 3's tokenizer: OLMo-2's vocabulary and encoding
# split -> (seed, first QA question): test = RULER's own seed; val = the validation set (docs/TUNING.md), unseen QA questions
SPLITS = {"test": (42, 0), "val": (2026, 1000)}


def family(model):
    """The tokenizer family whose prompts a model reads: -instruct models share the base model's, other sizes their reference size's."""
    return _FAMILY[ENTRIES[model].tokens_of or model]


def data_dir(model, split="test"):
    """$LOFAR_DATA/ruler/<family>/<split>/<length>/<task>.jsonl (python -m lofar.data prepare)."""
    return f"{RULER_DATA}/{family(model)}/{split}"


class RulerStop:
    """Stop once every reference string has appeared (any one for qa), or at a blank line with stop_blank."""

    def __init__(self, refs, qa, stop_blank=False):
        self.refs, self.qa, self.stop_blank = refs, qa, stop_blank

    def __call__(self, text):
        tl = text.lower()
        hits = [r.lower() in tl for r in self.refs]
        return (any(hits) if self.qa else all(hits)) or (self.stop_blank and "\n\n" in text)


class Ruler(Base):
    """length: sequence length (data folder).  tasks: "all" or a comma list.  n: samples per task.  chat: wrap the prompt in
    the chat template, always on for -instruct models.  max_new: cap on the task budget (0 = none).  stop_blank: also stop at
    a blank line (off: answers often open with ':\\n\\n').  data: the data folder, default data_dir(model).  Options outside
    (length, tasks, n, data) change prompts or stopping but not the run directory."""
    name = "ruler"
    path_options = ("length", "tasks", "n")

    def __init__(self, model="qwen3-8b", length=32768, tasks="all", n=50, chat=False, max_new=0, stop_blank=False, data=None):
        super().__init__(model)
        self.length, self.n, self.max_new, self.stop_blank = length, n, max_new, stop_blank
        self.tasks = list(constants().TASK_ORDER) if tasks == "all" else tasks.split(",")
        self.chat = chat or model.endswith("-instruct")
        self.data = data or data_dir(model)

    def load(self):
        data = {t: read_jsonl(f"{self.data}/{self.length}/{t}.jsonl")[: self.n] for t in self.tasks}
        return [{**data[t][i], "id": f"{t}/{i}", "task": t, "i": i} for i in range(self.n) for t in self.tasks if i < len(data[t])]

    def encode(self, item, tok):
        if self.chat:                               # RULER model template: the task in one user turn, answer prefix after the assistant header
            text = tok.apply_chat_template([{"role": "user", "content": item["input"]}], add_generation_prompt=True, tokenize=False)
            return tok(text + item.get("answer_prefix", ""), add_special_tokens=False).input_ids
        return tok(item["input"] + item.get("answer_prefix", "")).input_ids   # BOS where the model has one

    def gen(self, item, tok):
        c = constants()
        kind = c.SYNTHETIC[item["task"]]["task"]
        max_new = c.TASKS[kind]["tokens_to_generate"]
        if self.max_new:
            max_new = min(max_new, self.max_new)
        return Gen(max_new=max_new, stop_text=RulerStop(item["outputs"], kind == "qa", self.stop_blank))

    def score(self, item, text, info):
        t, refs = item["task"], item["outputs"]
        return {"task": t, "index": item["i"], "data_index": item["index"], "score": constants().sample_score(t, text, refs), "pred": text[:300], "outputs": refs,
                **rounded(info, 3)}

    def results_path(self, root, model, tag):
        return f"{root}/ruler/long{model_suffix(model)}/{self.length}/{tag}"

    def row_id(self, row):
        return f"{row['task']}/{row['index']}"

    def row_path(self, root, model, tag, row):
        return f"{self.results_path(root, model, tag)}/{row['task']}.jsonl"

    def result_files(self, root, model, tag):
        return [f"{self.results_path(root, model, tag)}/{t}.jsonl" for t in self.tasks]

    def aggregate(self, rows):
        """Per task the official score (mean of the sample scores x 100), then the groups: avg over the tasks,
        NIAH (8), Agg (cwe, fwe), QA (qa_1, qa_2), and n, the fewest samples of a task."""
        by = {}
        for r in rows:
            by.setdefault(r["task"], {})[r["index"]] = r["score"]
        sc = {t: 100 * sum(v.values()) / len(v) for t, v in by.items()}
        out = dict(sc)
        mean = lambda v: sum(v) / len(v)
        if sc:
            out["avg"] = mean(list(sc.values()))
            out["n"] = min(len(v) for v in by.values())
        for key, ts in (("niah", [t for t in sc if t.startswith("niah")]), ("agg", [t for t in ("cwe", "fwe") if t in sc]), ("qa", [t for t in ("qa_1", "qa_2") if t in sc])):
            if ts:
                out[key] = mean([sc[t] for t in ts])
        return out
