"""OpenBMB/InfiniteBench (main): the adapter, report and row format, with src/prompt.py's gpt4 templates and
src/compute_scores.py verbatim.  evaluate.load("rouge") stays lazy: importing evaluate pulls in torch, and only longbook_sum_eng
needs it."""
import json
import os
import re
import string
from collections import Counter

import numpy as np

from lofar.eval.benchmarks.common import BUCKETS, BenchRuns, THINK_BUDGET, chat_template, hf4_decode, item_seed, sample_extra
from lofar.eval.core import Gen


# ---- src/prompt.py ------------------------------------------------------------------------------------------------------
gpt4_templates = {
    "passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. I will quiz you about the important information there.\n\n{context}\n\n{input}",  # noqa
    "number_string": "There is an important info hidden inside a lot of irrelevant text. Find it. I will quiz you about the important information there.\n\n{context}\n\n{input}",  # noqa
    "kv_retrieval": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",  # noqa
    # "longbook_sum_eng": "Summarize the book below:\n\n{context}",  # noqa
    "longbook_qa_eng": "Read the book below and answer a question.\n\n{context}\n\nQuestion: {question}\n\nBe very concise.",  # noqa
    "longbook_choice_eng": "Read the book and answer the question.\n\n{context}\n\nQuestion: {question}\n\nOnly one of the following options is correct, tell me the answer using one single letter (A, B, C, or D). Don't say anything else.\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}",  # noqa
    "longbook_sum_eng": "Summarize the following book.\n\n{context}",  # noqa
    "longbook_qa_chn": "请根据以下书籍回答我的问题。\n\n{context}\n\n问题：{question}\n请尽量简短地回答。",  # noqa
    "math_find": "{prefix}\n\n{context}\n\n{input}",
    "math_calc": "Compute the intermediate values in the following long expression.\n\n{context}",  # noqa
    "code_run": "Following is a set of Python functions. There is a function called named {func}.\n\n{context}\n\nPlease give me the exact number of the return value of {func_call}. Be concise. Your response must end with the final returned value.",  # noqa
    "code_debug": "There is ONLY ONE function in the large project that is deliberately made to include an obvious error. Please find the function that contains the most obvious errors. I will give you four options to narrow your scope. You can inspect the options and think. Eventually, tell me the answer using one single letter (A, B, C, or D).\n\n{context}\n\nWhich funtion has deliberate error?\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nYou should first find the functions in the options. Repeat their content, inspect through code, and at last give me your answer for the function that has the deliberate and obvious error in A, B, C, or D.",  # noqa
    "longdialogue_qa_eng": "Below is a dialogue script where one random occurrence of a character name is replaced with \"$$MASK$$\", and you should try to guess who that character is.\n\nThe dialogue:\n\n---\n\n{context}\n\n---\n\nEnd of dialogue.\n\nWhich character is most likely \"$$MASK$$\"? Just say the name used by the scriptwriter (before the colon marks) of one single character and nothing else.",  # noqa
}

# OpenBMB/InfiniteBench src/prompt.py, verbatim: the templates of the base model it evaluates (YaRN-Mistral), used with raw=True
yarn_mistral_templates = {
    "passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. I will quiz you about the important information.\n\n{context}\n\n{input}\n\nThe pass key is",  # noqa
    "number_string": "There is an important info hidden inside a lot of irrelevant text. Find it. I will quiz you about the important information there.\n\n{context}\n\n{input}\n\nThe sequence of digits is",  # noqa
    "kv_retrieval": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",  # noqa
    "longbook_sum_eng": "Summarize the book below.\n\n{context}\n\nSummary:",  # noqa
    "longbook_choice_eng": "Read the book and answer the question.\n\n{context}\n\nQuestion: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe letter of the correct answer is",  # noqa
    "longbook_qa_eng": "Read the book and answer the question. Be very concise in your answer.\n\n{context}\n\nQuestion: {question}\nAnswer:",  # noqa
    "longbook_qa_chn": "阅读以下书籍然后回答问题。\n\n{context}\n\n问题：{question}\n答案：",  # noqa
    "math_find": "{prefix}\n\n{context}\n\n{input}",
    "math_calc": "Let us calculate the intermediate values of an expression.\n\nExpression: 1 + 3 + 4\nValues: [1, 4, 8]\n\nExpression: 8 - 3 + 2 - 4\nValues: [8, 5, 7, 3]\n\nExpression: {context}\nValues:",  # noqa
    "code_run": "There is a function called {func} in the following Python code.\n\n{context}\n\nPlease compute the exact value of {func_call}. The value of {func_call} is",  # noqa
    "code_debug": "Following is a Python code where exactly one of the functions/methods has a deliberate error that makes it crash.\n\n{context}\n\nOptions:\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe correct option is:",  # noqa
    "longdialogue_qa_eng": "Below is a dialogue script where one random occurrence of a character name is replaced with \"$$MASK$$\", and you should try to guess who that character is.\n\n{context}\n\nThe name that has been replaced with $$MASK$$ is likely",  # noqa
}


# ---- src/compute_scores.py ----------------------------------------------------------------------------------------------
class _LazyRouge:                                   # evaluate.load("rouge") on first use (not at import)
    _m = None

    def compute(self, **kw):
        if _LazyRouge._m is None:
            import evaluate
            _LazyRouge._m = evaluate.load("rouge")
        return _LazyRouge._m.compute(**kw)


ROUGE_SCORER = _LazyRouge()


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def normalize_zh_answer(s: str) -> str:
    """Chinese version. Lower text and remove punctuation, extra whitespace."""

    def white_space_fix(text):
        return "".join(text.split())

    def remove_punc(text):
        cn_punctuation = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."  # noqa
        all_punctuation = set(string.punctuation + cn_punctuation)
        return "".join(ch for ch in text if ch not in all_punctuation)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_punc(lower(s)))


def f1_score(prediction, ground_truth) -> tuple[float, float, float]:
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0, 0, 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def qa_f1_score(pred: str, ground_truths) -> float:
    """Computes the F1, recall, and precision."""
    f1 = 0
    prec = 0
    recall = 0
    for ground_truth in ground_truths:
        normalized_prediction = normalize_answer(pred)
        normalized_ground_truth = normalize_answer(ground_truth)

        prediction_tokens = normalized_prediction.split()
        ground_truth_tokens = normalized_ground_truth.split()
        scores = f1_score(prediction_tokens, ground_truth_tokens)
        this_f1, this_prec, this_recall = scores
        f1 = max(f1, this_f1)
        prec = max(prec, this_prec)
        recall = max(recall, this_recall)
    return f1


def qa_f1_score_zh(pred: str, ground_truths: list[str]) -> float:
    """
    QA F1 score for chinese.
    """
    f1 = 0
    prec = 0
    recall = 0
    for ground_truth in ground_truths:
        norm_pred = normalize_zh_answer(pred)
        norm_label = normalize_zh_answer(ground_truth)

        # One character one token.
        pred_tokens = list(norm_pred)
        label_tokens = list(norm_label)
        scores = f1_score(pred_tokens, label_tokens)
        this_f1, this_prec, this_recall = scores
        f1 = max(f1, this_f1)
        prec = max(prec, this_prec)
        recall = max(recall, this_recall)
    return f1


def load_json(fname):
    return json.load(open(fname))


def iter_jsonl(fname, cnt=None):
    i = 0
    with open(fname, "r", encoding="utf8") as fin:
        for line in fin:
            if line.strip() == "":  # Skip empty lines
                continue
            if i == cnt:
                break
            if line.strip() == "":  # Skip empty lines
                continue
            yield json.loads(line)
            i += 1


def first_int_match(prediction):
    pred_list = re.split("[^0-9]", prediction)
    pred_value = ""
    for item in pred_list:
        if item != "":
            pred_value = item
            break
    return pred_value


def split_retrieval_answer(pred: str):
    for c in ["\n", ":", '"', "'", ".", ",", "?", "!", "{", "}"]:
        pred = pred.replace(c, " ")
    words = pred.split()
    return words


def get_score_one_kv_retrieval(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        label = label[0]
    for c in ['\n', ':', '\"', '\'', '.', ',', '?', '!', '{', '}']:
        pred = pred.replace(c, ' ')
    words = pred.split()
    return label in words


def get_score_one_passkey(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        label = label[0]
    return label == first_int_match(pred)


def get_score_one_number_string(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        label = label[0]
    return label == first_int_match(pred)


def get_score_one_code_run(pred, label, model_name: str) -> bool:
    """
    Returns the score of one example in Code.Run.
    """
    if isinstance(label, list):
        label = label[0]
    pred = pred.strip()
    for c in ["\n", ".", "`", "'", '"', ":"]:
        pred = pred.replace(c, " ")
    words = pred.split()
    if len(words) == 0:
        return False
    try:
        pred = int(words[-1])
        return label == pred
    except Exception:
        return False


def get_score_one_code_debug(pred, label, model_name: str) -> bool:
    """
    Returns the score of one example in Code.Debug.
    """
    pred = pred.strip()
    label_c = label[1]
    fn_name = label[0]
    pattern = r"\b[A-J]\b(?!.*\b[A-J]\b)"
    match = re.search(pattern, pred)
    if match:
        extracted_pred = match.group(0)
        if extracted_pred == label_c:
            return True
    ans_prefixes = [
        "answer is:",
        # "answer is",
        # "error is",
        "is:",
        "answer:",
        "correct option is:"
    ]
    pred = pred.strip()
    for c in ["\n", "`", "'", '"', "-", "*", "Option", "option"]:
        pred = pred.replace(c, " ")
    while "  " in pred:
        pred = pred.replace("  ", " ")
    if pred.startswith(label_c) or pred.startswith(fn_name):
        return True
    for prefix in ans_prefixes:
        idx = pred.find(prefix)
        if idx == -1:
            continue
        # The prediction ends with this prefix
        if len(pred) < idx + len(prefix) + 1:
            return False
        pred = pred[idx + len(prefix) + 1 :]
        for s in [label_c, fn_name]:
            if pred.startswith(s):
                return True
        return False
    return False


def get_score_one_math_find(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        # In math_find, there is always only one label.
        label = label[0]
    if isinstance(label, int):
        # Find first int or float
        first_num = re.search(r"\d+\.\d+|\d+", pred)
        if first_num is None:
            return False
        first_num = first_num.group(0).strip()
        return int(first_num) == label
    elif isinstance(label, float):
        # Find first float or int
        first_float = re.search(r"\d+\.\d+|\d+", pred)
        if first_float is None:
            return False
        first_float = first_float.group(0).strip()
        return float(first_float) == label
    else:
        raise TypeError(f"Expected int or float, got {type(label)}")


def get_score_one_longdialogue_qa_eng(pred, label, model_name: str) -> bool:
    pred = pred.strip()
    pred = pred.upper()
    for item in label:
        if item.upper() in pred:
            return 1
    return 0


def get_score_one_longbook_choice_eng(pred, label, model_name: str) -> bool:
    # Just use the first letter as the prediction
    pred = pred.strip()
    pattern = r"\b[A-D]\b(?!.*\b[A-D]\b)"

    match = re.search(pattern, pred)
    if match:
        extracted_pred = match.group(0)
        if extracted_pred in label:
            return True
    if pred == "":
        return False
    if pred[0] in "ABCD":
        return pred[0] in label
    if pred in label:
        return True
    # Find a answer prefix
    for c in ["\n", '"', "'", ".", ",", "?", "!", "{", "}"]:
        pred = pred.replace(c, " ")
    while "  " in pred:
        pred = pred.replace("  ", " ")
    ans_prefixes = [
        "answer is:",
        "answer:",
        "answer is",
        "option is",
    ]
    for prefix in ans_prefixes:
        idx = pred.find(prefix)
        if idx == -1:
            continue
        # The prediction ends with this prefix
        if len(pred) < idx + len(prefix) + 1:
            return False
        after_prefix = pred[idx + len(prefix) + 1 :]
        for s in label:
            if after_prefix.startswith(s):
                return True
        return False

    # Finally, just find the first occurrence of A, B, C, or D.
    words = pred.split()
    for word in words:
        if word in "ABCD":
            return word in label
    return False


def get_score_one_longbook_qa_eng(pred, label, model_name: str) -> float:
    return qa_f1_score(pred, label)


def get_score_one_longbook_sum_eng(
    pred: str, label: str, model_name: str
) -> float:

    score = ROUGE_SCORER.compute(
        predictions=[pred], references=[label], use_aggregator=False
    )
    return score["rougeLsum"][0]  # type: ignore


def get_score_one_longbook_qa_chn(pred, label, model_name: str) -> float:
    return qa_f1_score_zh(pred, label)


def get_score_one_math_calc(pred, label, model_name: str) -> float:
    assert isinstance(label, list), f"Expected list, got {type(label)}"
    # assert isinstance(pred, list), f"Expected list, got {type(pred)}"
    if isinstance(label[0], list):
        label = label[0]
    pred_nums = []
    pred_list = re.split("[^0-9]", pred)
    for item in pred_list:
        if item != "":
            pred_nums.append(int(item))

    # Our prompts makes GPT4 always output the first number as the first value
    # in the predicted answer.
    if model_name == "gpt4":
        pred_nums = pred_nums[1:]

    cnt = 0
    for i in range(len(label)):
        if i >= len(pred_nums):
            break
        if label[i] == pred_nums[i]:
            cnt += 1
        else:
            break
    return cnt / len(label)


def get_score_one(
    pred: str, label: str, task_name: str, model_name: str
) -> float:
    """
    Computes the score for one prediction.
    Returns one float (zero and one for boolean values).
    """
    NAME_TO_SCORE_GETTER = {
        # Retrieve
        "kv_retrieval": get_score_one_kv_retrieval,
        "kv_retrieval_prefix": get_score_one_kv_retrieval,
        "kv_retrieval_both": get_score_one_kv_retrieval,

        "passkey": get_score_one_passkey,
        "number_string": get_score_one_number_string,
        # Code
        "code_run": get_score_one_code_run,
        "code_debug": get_score_one_code_debug,
        # Longbook
        "longdialogue_qa_eng": get_score_one_longdialogue_qa_eng,
        "longbook_qa_eng": get_score_one_longbook_qa_eng,
        "longbook_sum_eng": get_score_one_longbook_sum_eng,
        "longbook_choice_eng": get_score_one_longbook_choice_eng,
        "longbook_qa_chn": get_score_one_longbook_qa_chn,
        # Math
        "math_find": get_score_one_math_find,
        "math_calc": get_score_one_math_calc,
    }
    assert task_name in NAME_TO_SCORE_GETTER, f"Invalid task name: {task_name}"
    score = NAME_TO_SCORE_GETTER[task_name](pred, label, model_name)
    return float(score)


# ---- the benchmark ------------------------------------------------------------------------------------------------------
class InfiniteBench(BenchRuns):
    """OpenBMB/InfiniteBench (main): prompts = create_prompt with the chat-model ("gpt4") templates of src/prompt.py,
    messages = create_msgs (system "You are a helpful assistant" + the prompt as one user turn, through the model's chat
    template; Qwen3 enable_thinking=False), max new tokens = DATA_NAME_TO_MAX_NEW_TOKENS, greedy, stop at EOS, labels =
    get_answer, score = get_score_one of src/compute_scores.py (verbatim).  Truncation
    only with --trunc N: truncate_input's middle cut of the prompt's tokens (official: 128_000 - 1000 = 127000 for the
    128k models), encoded without special tokens (the official tokenizer.encode would carry Llama's BOS into the decoded
    text) and decoded as transformers 4.x (hf4_decode).  Data: the local xinrongzhang2022/InfiniteBench snapshot."""
    name, max_new, graded = "ib", 40, True
    DIR = "infinitebench"                               # a dataset of lofar/sources.py
    MAX_NEW = {"passkey": 6, "number_string": 12, "kv_retrieval": 50, "longbook_sum_eng": 1200, "longbook_choice_eng": 40,
               "longbook_qa_eng": 40, "longbook_qa_chn": 40, "longdialogue_qa_eng": 40, "math_find": 3, "math_calc": 30000,
               "code_run": 5, "code_debug": 5}
    PRESETS = {"en7": ["longbook_choice_eng", "longbook_qa_eng", "longbook_sum_eng", "longdialogue_qa_eng", "code_debug",
                       "math_find", "kv_retrieval"],
               "retr": ["passkey", "number_string", "kv_retrieval"]}
    PRESETS["all10"] = PRESETS["en7"] + ["passkey", "number_string", "code_run"]
    LABEL = {"longbook_choice_eng": "En.MC", "longbook_qa_eng": "En.QA", "longbook_sum_eng": "En.Sum", "longdialogue_qa_eng": "En.Dia",
             "code_debug": "Code.Debug", "math_find": "Math.Find", "kv_retrieval": "Retr.KV", "passkey": "Retr.PassKey",
             "number_string": "Retr.Number", "code_run": "Code.Run", "longbook_qa_chn": "Zh.QA", "math_calc": "Math.Calc"}
    SYSTEM = "You are a helpful assistant"

    def __init__(self, model="qwen3-8b", tasks="en7", think=False, think_budget=THINK_BUDGET, trunc=0, per_task=0,
                 presence_penalty=0.0, repetition_penalty=1.0, no_repeat_ngram=0, raw=False):
        """think: Qwen3 thinking mode (enable_thinking=True, sampled at Qwen3's recommended thinking settings); the answer is
        the text after </think>, scored by the official scorer; generation may use up to think_budget tokens (thinking + answer).
        trunc: truncate_input's middle cut, the run goes to <tag>_tr<N>.  per_task: only the first N items of every task
        (recorded in run_meta.json, see check_run_meta)."""
        super().__init__(model)
        self.tasks = self.parse_tasks(tasks or "en7")
        self.think, self.think_budget, self.trunc, self.per_task = bool(think), int(think_budget), trunc, per_task
        self.raw = bool(raw)                            # base model: the official yarn-mistral templates, plain text (eval_yarn_mistral.py)
        if self.raw and self.think:
            raise ValueError("raw (base-model prompts) and think exclude each other")
        self.set_sample_extra(sample_extra(presence_penalty, repetition_penalty, no_repeat_ngram))

    def sampling(self, it):
        if not self.think:
            return None
        return {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": item_seed(it["id"]), **self.sample_extra}

    def answer_text(self, response):
        """Thinking mode: the text after </think>, with markdown emphasis removed (the thinking model bolds its answer,
        and the official word-split scorers would keep the asterisks attached to it)."""
        if not self.think:
            return response
        return response.split("</think>")[-1].replace("*", "") if "</think>" in response else ""

    @classmethod
    def parse_tasks(cls, spec):
        out = []
        for s in spec.split(","):
            for t in cls.PRESETS.get(s, [s]):
                if t not in cls.MAX_NEW:
                    raise ValueError(f"unknown InfiniteBench task {t}")
                if t not in out:
                    out.append(t)
        return out

    def load(self):
        from lofar.sources import hf_dataset
        d0 = hf_dataset(self.DIR)
        items = []
        for t in self.tasks:
            with open(f"{d0}{t}.jsonl", encoding="utf8") as fh:
                for line in fh:
                    if line.strip():
                        eg = json.loads(line)
                        eg.update(task=t, ib_id=eg["id"], id=f"{t}/{eg['id']}")
                        items.append(eg)
        return self.first_per_task(items)

    def prompt(self, it):
        eg, data_name, template = it, it["task"], (yarn_mistral_templates if self.raw else gpt4_templates)[it["task"]]
        # create_prompt of src/eval_utils.py (model_name "gpt4"), verbatim for the tasks used here
        if data_name == "code_run":
            find_result = re.findall(r"func_[0-9]+\(\-?[0-9]+\)", eg['input'])
            func_call = find_result[0]
            func = func_call.split("(")[0]
            return template.format(func=func, func_call=func_call, context=eg["context"])
        elif data_name in ["code_debug", "code_debug_qa"]:
            code = eg["context"]
            if data_name == "code_debug":
                return template.format(context=code, OPTION_A=eg["options"][0], OPTION_B=eg["options"][1],
                                       OPTION_C=eg["options"][2], OPTION_D=eg["options"][3])
            return template.format(context=code)
        elif data_name == "longdialogue_qa_eng":
            return template.format(context=eg["context"])
        elif data_name in ["longbook_choice_eng", "longbook_qa_eng", "longbook_sum_eng", "longbook_qa_chn"]:
            book = eg["context"]
            if data_name == "longbook_choice_eng":
                return template.format(question=eg["input"], context=book, OPTION_A=eg["options"][0], OPTION_B=eg["options"][1],
                                       OPTION_C=eg["options"][2], OPTION_D=eg["options"][3])
            elif data_name == "longbook_qa_eng":
                return template.format(question=eg["input"], context=book)
            elif data_name == "longbook_sum_eng":
                return template.format(context=book)
            elif data_name == "longbook_qa_chn":
                return template.format(question=eg["input"], context=book)
        elif data_name == "math_calc":
            return template.format(context=eg["context"])
        elif data_name == "math_find":
            prompt = eg['input']
            context = eg['context']
            find_result = re.findall(r"The .+ of", prompt)
            assert find_result, f"Cannot find the target number in {prompt}"
            target_number = find_result[0].lower()[:-3]
            prefix = f"What is {target_number} in the following list?"
            return template.format(prefix=prefix, context=context, input=prompt)
        return template.format(context=eg["context"], input=eg["input"])

    @staticmethod
    def truncate(prompt, tok, max_length):
        """truncate_input(tokens, max_length, manner="middle") of src/eval_utils.py; 0 = no truncation."""
        if not max_length:
            return prompt
        tokens = tok.encode(prompt, add_special_tokens=False)
        if len(tokens) <= max_length:
            return prompt
        return hf4_decode(tok, tokens[0: max_length // 2] + tokens[-max_length // 2:])

    def text(self, it, tok, trunc=0):
        p = self.truncate(self.prompt(it), tok, trunc)
        if self.raw:
            return p
        msgs = [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": p}]
        return chat_template(tok, msgs, add_generation_prompt=True, enable_thinking=self.think)

    def encode(self, it, tok):
        return tok(self.text(it, tok, self.trunc), add_special_tokens=self.raw).input_ids      # raw: tokenizer(input) as eval_yarn_mistral.py

    def gen(self, it, tok):
        """Generate to EOS / max new tokens."""
        return Gen(max_new=self.think_budget if self.think else self.MAX_NEW[it["task"]], sampling=self.sampling(it))

    @staticmethod
    def label(it):
        """get_answer of src/eval_utils.py."""
        eg, data_name = it, it["task"]
        if data_name in ["code_debug", "longbook_choice_eng"]:
            OPTIONS = "ABCD"
            if isinstance(eg["answer"], str):
                ret = [eg["answer"], OPTIONS[eg['options'].index(eg["answer"])]]
            elif isinstance(eg["answer"], list):
                if len(eg["answer"]) == 1:
                    ret = [eg["answer"][0], OPTIONS[eg['options'].index(eg["answer"][0])]]
                elif len(eg["answer"]) == 2 and eg["answer"][1] in ['A', 'B', 'C', 'D']:
                    ret = eg['answer']
                else:
                    raise ValueError
            else:
                raise ValueError
            return ret
        return eg["answer"]

    def grade(self, it, pred):
        a = self.answer_text(pred)
        return a.strip()[:200], float(get_score_one(a, self.label(it), it["task"], "gpt4"))

    def meta(self, it):
        return {"task": it["task"]}

    def aggregate(self, rows):
        """Task scores x 100 under the labels of the report (En.MC, ...), their "avg", and "n", the fewest items of a task."""
        by = {}
        for r in {r["id"]: r for r in rows}.values():
            by.setdefault(r["task"], []).append(r["correct"])
        sc = {t: 100 * float(np.mean(by[t])) for t in self.LABEL if t in by}
        out = {self.LABEL[t]: v for t, v in sc.items()}
        if sc:
            out["avg"] = float(np.mean(list(sc.values())))
            out["n"] = min(len(v) for v in by.values())
        return out

    def report(self, rows, where="", tasks=None):
        """Score per task, their average, and the mean item score by prompt length; `where` is the run directory (its run_meta.json
        holds the per-task cap)."""
        if not rows:
            return
        out_dir = where
        by = {}
        for r in rows:
            by.setdefault(r["task"], []).append(r["correct"])
        tasks = tasks or [t for t in self.LABEL if t in by]
        mf = f"{out_dir}/run_meta.json"
        cap = json.load(open(mf)).get("per_task") if os.path.exists(mf) else None
        print(f"== ib / {os.path.basename(out_dir)}: {len(rows)} items, {len(by)} tasks, per-task cap {cap or 'unrecorded'}   (score = compute_scores.get_score_one x100)")
        sc, short = {}, []
        for t in tasks:
            v = by.get(t, [])
            if v:
                sc[t] = 100 * float(np.mean(v))
            if cap and len(v) < cap:
                short.append(self.LABEL[t])
            print(f"   {self.LABEL[t]:12s} {t:22s} " + (f"{sc[t]:6.2f}" if v else "     -") + f"   n {len(v)}" + (f" / {cap}" if cap else ""))
        if sc:
            print(f"   Avg over {len(sc)} tasks: {np.mean(list(sc.values())):.2f}  (" + ", ".join(self.LABEL[t] for t in sc) + ")"
                  + (f"   INCOMPLETE: {', '.join(short)}" if short else ""))
        print("   by prompt tokens (mean item score x100, tasks pooled): " + "   ".join(
            f"{lab} {100 * np.mean([r['correct'] for r in rows if a < r['prompt_len'] <= b]):.2f} (n={sum(1 for r in rows if a < r['prompt_len'] <= b)})"
            for a, b, lab in BUCKETS if any(a < r['prompt_len'] <= b for r in rows)))
