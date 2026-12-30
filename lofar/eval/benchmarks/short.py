"""Short standard benchmarks (the UltraLong paper's set, arXiv 2504.06214 Table 2), to check that a
context-extension variant keeps short-context ability.  One task per class, identical for every model and variant; greedy decoding.

Protocols:
  mmlu      5-shot (dev split), Hendrycks format "...\\nAnswer: X", no chat template; prediction = argmax of the next-token
            logits over " A" " B" " C" " D" after the test "Answer:"; accuracy over all 14042 questions (micro) and the
            macro average over the 57 subjects.
  mmlu_pro  5-shot CoT, TIGER-Lab's prompt (category header, 5 validation examples with their CoT, "Answer: Let's think
            step by step."), no chat template, 2048 new tokens, stops at the next "Question:"; answer = TIGER-Lab's
            extract_answer cascade ("answer is (X)", "Answer: X", last letter); per_category N subsamples (first N).
  gsm8k     8-shot CoT, the Wei et al. exemplars as in lm-eval gsm8k_cot ("Q: ...\\nA: ... The answer is N."), no chat
            template, 512 new tokens, stops at the next "Q:"; answer = the number after "The answer is", else the last number.
  math500   0-shot, chat template, "Please reason step by step, and put your final answer within \\boxed{}.", 3072 new
            tokens; answer = last \\boxed{...}; match after minerva-style normalisation (exact string or numeric equality).
  humaneval 0-shot pass@1, chat template, "Complete the following Python function ..."; the first ```python block (the
            prompt is prepended when the block lacks the function header) is run with the official test in a subprocess
            (10 s timeout, throw-away directory).
Qwen3 chat: enable_thinking=False.  Rows: <root>/std/<model>/<variant tag>/<task>.jsonl, one per item.
Copying the native rows into a method's file while a generation stays inside its window (rows marked "reused") is the
plan stage's business and needs the method, so it is not here.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from lofar.eval.benchmarks.common import Base
from lofar.eval.core import Gen


def snap(repo):
    """The pinned snapshot of a dataset of lofar/sources.py, by its repo name."""
    from lofar.sources import HF_DATASETS, hf_dataset
    return hf_dataset(next(k for k, v in HF_DATASETS.items() if v[0] == repo))


def chat(tok, text):
    msgs = [{"role": "user", "content": text}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)


# ---------------------------------------------------------------------------------------------------------------- MMLU
def mmlu_items():
    d = snap("cais/mmlu")
    test, dev = pd.read_parquet(d + "all/test-00000-of-00001.parquet"), pd.read_parquet(d + "all/dev-00000-of-00001.parquet")
    fmt = lambda r, ans=True: (r["question"].strip() + "\n" + "".join(f"{L}. {c}\n" for L, c in zip("ABCD", r["choices"]))
                               + "Answer:" + (f" {'ABCD'[r['answer']]}\n\n" if ans else ""))
    shots = {s: "".join(fmt(r) for _, r in g.head(5).iterrows()) for s, g in dev.groupby("subject")}
    items = []
    for k, r in test.iterrows():
        s = r["subject"]
        head = f"The following are multiple choice questions (with answers) about {s.replace('_', ' ')}.\n\n"
        items.append({"id": f"{s}/{k}", "subject": s, "prompt": head + shots[s] + fmt(r, False), "answer": "ABCD"[r["answer"]]})
    return items


# ------------------------------------------------------------------------------------------------------------- MMLU-Pro
def mmlu_pro_items(per_category=0):
    d = snap("TIGER-Lab/MMLU-Pro")
    test, val = pd.read_parquet(d + "data/test-00000-of-00001.parquet"), pd.read_parquet(d + "data/validation-00000-of-00001.parquet")
    L = "ABCDEFGHIJ"
    def q(r):
        return "Question:\n" + r["question"] + "\nOptions:\n" + "".join(f"{L[i]}. {o}\n" for i, o in enumerate(r["options"]))
    shots = {}
    for c, g in val.groupby("category"):
        s = ""
        for _, r in g.head(5).iterrows():
            cot = r["cot_content"].replace("A: Let's think step by step.", "Answer: Let's think step by step.")
            s += q(r) + cot + "\n\n"
        shots[c] = s
    items = []
    for c, g in test.groupby("category"):
        g = g.head(per_category) if per_category else g
        head = (f"The following are multiple choice questions (with answers) about {c}. Think step by step and then finish "
                f"your answer with \"the answer is (X)\" where X is the correct letter choice.\n\n\n")
        for _, r in g.iterrows():
            items.append({"id": f"{c}/{r['question_id']}", "category": c, "prompt": head + shots[c] + q(r) + "Answer: Let's think step by step.",
                          "answer": r["answer"]})
    return items


def mmlu_pro_extract(text):
    """extract_answer / extract_again / extract_final of TIGER-Lab's evaluate_from_local.py."""
    m = re.search(r"answer is \(?([A-J])\)?", text)
    if m:
        return m.group(1)
    m = re.search(r".*[aA]nswer:\s*([A-J])", text)
    if m:
        return m.group(1)
    m = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    return m.group(0) if m else None


# ---------------------------------------------------------------------------------------------------------------- GSM8K
GSM8K_SHOTS = [  # Wei et al. (2022) chain-of-thought exemplars, as in lm-eval's gsm8k_cot
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8."),
]


def gsm8k_items():
    test = pd.read_parquet(snap("openai/gsm8k") + "main/test-00000-of-00001.parquet")
    shots = "".join(f"Q: {q}\nA: {a}\n\n" for q, a in GSM8K_SHOTS)
    return [{"id": f"gsm8k/{k}", "prompt": shots + f"Q: {r['question']}\nA:", "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
            for k, r in test.iterrows()]


def gsm8k_extract(text):
    text = text.split("\nQ:")[0]
    m = re.search(r"The answer is \$?(-?[\d,]*\.?\d+)", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = re.findall(r"-?[\d,]*\.?\d+", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def num_equal(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except Exception:
        return False


# ------------------------------------------------------------------------------------------------------------- MATH-500
MATH_PROMPT = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def math500_items():
    rows = [json.loads(l) for l in open(snap("HuggingFaceH4/MATH-500") + "test.jsonl") if l.strip()]
    return [{"id": r["unique_id"], "prompt": MATH_PROMPT.format(problem=r["problem"]), "answer": r["answer"], "level": r["level"],
             "subject": r["subject"], "chat": True} for r in rows]


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


SUBS = [("an ", ""), ("a ", ""), (".$", "$"), ("\\$", ""), (r"\ ", ""), (" ", ""), ("mbox", "text"), (",\\text{and}", ","),
        ("\\text{and}", ","), ("\\text{m}", "\\text{}")]
REMOVED = ["square", "ways", "integers", "dollars", "mph", "inches", "ft", "hours", "km", "units", "\\ldots", "sue", "points", "feet",
           "minutes", "digits", "cents", "degrees", "cm", "gm", "pounds", "meters", "meals", "edges", "students", "childrentickets",
           "multiples", "\\text{s}", "\\text{.}", "\\text{\ns}", "\\text{}^2", "\\text{}^3", "\\text{\n}", "\\text{}", r"\mathrm{th}",
           r"^\circ", r"^{\circ}", r"\;", r",\!", "{,}", '"', "\\dots"]


def normalize_final_answer(a):
    """lm-eval minerva_math normalize_final_answer (Lewkowycz et al. 2022), plus \\left / \\right / \\dfrac cleanup."""
    a = a.split("=")[-1]
    a = a.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")   # before the
    for before, after in SUBS:                                                                       # unit removal ("ft" would eat "\\left")
        a = a.replace(before, after)
    for expr in REMOVED:
        a = a.replace(expr, "")
    a = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", a)
    a = re.sub(r"(\\text\{)(.*?)(\})", "\\2", a)
    a = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", a)
    a = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", a)
    a = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", a)
    a = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", a)
    a = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", a)
    a = a.replace("$", "")
    if a.replace(",", "").isdigit():
        a = a.replace(",", "")
    return a.strip()


def math_equal(pred, gold):
    if pred is None:
        return False
    p, g = normalize_final_answer(pred), normalize_final_answer(gold)
    return p == g or num_equal(p, g)


# ------------------------------------------------------------------------------------------------------------ HumanEval
HE_PROMPT = ("Complete the following Python function. Respond with the complete function (including the signature) in a single "
             "```python code block.\n\n```python\n{prompt}```")


def humaneval_items():
    df = pd.read_parquet(snap("openai/openai_humaneval") + "openai_humaneval/test-00000-of-00001.parquet")
    return [{"id": r["task_id"], "prompt": HE_PROMPT.format(prompt=r["prompt"]), "code_prompt": r["prompt"], "test": r["test"],
             "entry_point": r["entry_point"], "answer": "pass", "chat": True} for _, r in df.iterrows()]


def humaneval_check(it, text):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.DOTALL)
    code = m[0] if m else text
    if f"def {it['entry_point']}" not in code:
        code = it["code_prompt"] + code
    else:                                                     # keep the prompt's imports and helper functions (HumanEval/38, /50 call a
        cp = it["code_prompt"]                                # helper defined above the target), then the model's code
        code = cp[:cp.index(f"def {it['entry_point']}")] + "\n" + code
    prog = code + "\n\n" + it["test"] + f"\n\ncheck({it['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "prog.py")
        open(f, "w").write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", f], cwd=d, capture_output=True, timeout=10, env={"PATH": "/usr/bin:/bin"})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


# ---------------------------------------------------------------------------------------------------------------- tasks
class Short(Base):
    max_new, stop, expected = 0, (), 0

    def encode(self, item, tok):
        text = chat(tok, item["prompt"]) if item.get("chat") else item["prompt"]
        return tok(text, add_special_tokens=not item.get("chat")).input_ids

    def gen(self, item, tok):
        return Gen(max_new=self.max_new, stop=self.stop)

    def grade(self, item, text):
        """(extracted answer, correct)."""
        raise NotImplementedError

    def score(self, item, text, info):
        ext, ok = self.grade(item, text)
        return {"id": item["id"], "pred": text[:4000], "extracted": ext, "answer": item["answer"], "correct": bool(ok),
                **{k: item[k] for k in ("subject", "category", "level") if k in item}, "prompt_len": info["prompt_len"], "n_gen": info["n_gen"]}

    def results_path(self, root, model, tag):
        return f"{root}/std/{model}/{tag}/{self.name}.jsonl"

    def aggregate(self, rows):
        rows = list({r["id"]: r for r in rows}.values())     # dedupe by id (last wins)
        return {"accuracy": 100 * float(np.mean([r["correct"] for r in rows])), "n": len(rows)}

    def report(self, rows, where=""):
        """One report line: accuracy and n (mmlu: also the macro average over the subjects); `where` is the results file."""
        rows = list({r["id"]: r for r in rows}.values())
        if not rows:
            return
        task = self.name
        if len(rows) < self.expected:
            print(f"  {task:10s} INCOMPLETE {len(rows)}/{self.expected}   [{where.split('/std/')[-1]}]")
        acc = 100 * np.mean([r["correct"] for r in rows])
        extra = ""
        if task == "mmlu":
            by = {}
            for r in rows:
                by.setdefault(r["subject"], []).append(r["correct"])
            extra = f"  macro over {len(by)} subjects {100 * np.mean([np.mean(v) for v in by.values()]):.2f}"
        if task == "mmlu_pro":
            by = {}
            for r in rows:
                by.setdefault(r["category"], []).append(r["correct"])
            extra = f"  ({len(by)} categories)"
        print(f"  {task:10s} {acc:6.2f}  n={len(rows)}{extra}   [{where.split('/std/')[-1]}]")


class Mmlu(Short):
    name, choice, expected = "mmlu", True, 14042

    def load(self):
        return mmlu_items()

    def letters(self, tok):
        return [tok.encode(f" {L}", add_special_tokens=False)[-1] for L in "ABCD"]

    def choose(self, item, logits, tok):
        return "ABCD"[int(np.asarray(logits)[self.letters(tok)].argmax())]

    def grade(self, item, text):
        return text, text == item["answer"]

    def aggregate(self, rows):
        rows = list({r["id"]: r for r in rows}.values())
        by = {}
        for r in rows:
            by.setdefault(r["subject"], []).append(r["correct"])
        return {**super().aggregate(rows), "macro": 100 * float(np.mean([np.mean(v) for v in by.values()])), "subjects": len(by)}


class MmluPro(Short):
    """per_category: first N test questions per category (0 = all 12032)."""
    name, max_new, stop, expected = "mmlu_pro", 2048, ("\nQuestion:",), 1400

    def __init__(self, model="qwen3-8b", per_category=100):
        super().__init__(model)
        self.per_category = per_category

    def load(self):
        return mmlu_pro_items(self.per_category)

    def grade(self, item, text):
        ext = mmlu_pro_extract(text)
        return ext, ext == item["answer"]

    def aggregate(self, rows):
        rows = list({r["id"]: r for r in rows}.values())
        return {**super().aggregate(rows), "categories": len({r["category"] for r in rows})}


class Gsm8k(Short):
    name, max_new, stop, expected = "gsm8k", 512, ("\nQ:", "\n\n\n"), 1319

    def load(self):
        return gsm8k_items()

    def grade(self, item, text):
        ext = gsm8k_extract(text)
        return ext, ext is not None and num_equal(ext, item["answer"])


class Math500(Short):
    name, max_new, expected = "math500", 3072, 500

    def load(self):
        return math500_items()

    def grade(self, item, text):
        ext = last_boxed(text)
        return ext, math_equal(ext, item["answer"])


class HumanEval(Short):
    name, max_new, expected = "humaneval", 1024, 164

    def load(self):
        return humaneval_items()

    def grade(self, item, text):
        return None, humaneval_check(item, text)
