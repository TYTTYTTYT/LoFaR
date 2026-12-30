"""LongBench v2 and v1, official protocols: the adapters, reports and row format.  The metrics are LongBench/metrics.py
at commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e verbatim, except that jieba, fuzzywuzzy and rouge are
imported where they are used.

score() takes the plain tok.decode(..., skip_special_tokens=True) of the generated tokens; v1 applies the transformers 4.x cleanup itself."""
import difflib
import json
import os
import re
import string
import sys
import zipfile
from collections import Counter

import numpy as np

from lofar.eval.benchmarks.common import BenchRuns, THINK_BUDGET, chat_ids, clean_up_tokenization, hf4_decode, item_seed, model_cleanup, sample_extra
from lofar.eval.core import Gen


# ---- LongBench/metrics.py ---------------------------------------------------------------------------------------------
def normalize_answer(s):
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


def normalize_zh_answer(s):
    """Lower text and remove punctuation, extra whitespace."""

    def white_space_fix(text):
        return "".join(text.split())

    def remove_punc(text):
        cn_punctuation = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
        all_punctuation = set(string.punctuation + cn_punctuation)
        return "".join(ch for ch in text if ch not in all_punctuation)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_punc(lower(s)))

def count_score(prediction, ground_truth, **kwargs):
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)

def retrieval_score(prediction, ground_truth, **kwargs):
    pattern = r'Paragraph (\d+)'
    matches = re.findall(pattern, ground_truth)
    ground_truth_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth_id):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)

def retrieval_zh_score(prediction, ground_truth, **kwargs):
    pattern = r'段落(\d+)'
    matches = re.findall(pattern, ground_truth)
    ground_truth_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth_id):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)

def code_sim_score(prediction, ground_truth, **kwargs):
    from fuzzywuzzy import fuzz
    fuzz.SequenceMatcher = difflib.SequenceMatcher         # fuzz.ratio's backend: difflib, as requirements.txt gives
    all_lines = prediction.lstrip('\n').split('\n')
    prediction = ""
    for line in all_lines:
        if ('`' not in line) and ('#' not in line) and ('//' not in line):
            prediction = line
            break
    return (fuzz.ratio(prediction, ground_truth) / 100)

def classification_score(prediction, ground_truth, **kwargs):
    em_match_list = []
    all_classes = kwargs["all_classes"]
    for class_name in all_classes:
        if class_name in prediction:
            em_match_list.append(class_name)
    for match_term in em_match_list:
        if match_term in ground_truth and match_term != ground_truth:
            em_match_list.remove(match_term)
    if ground_truth in em_match_list:
        score = (1.0 / len(em_match_list))
    else:
        score = 0.0
    return score
    
def rouge_score(prediction, ground_truth, **kwargs):
    from rouge import Rouge
    rouge = Rouge()
    try:
        scores = rouge.get_scores([prediction], [ground_truth], avg=True)
    except:
        return 0.0
    return scores["rouge-l"]["f"]

def rouge_zh_score(prediction, ground_truth, **kwargs):
    import jieba
    prediction = " ".join(list(jieba.cut(prediction, cut_all=False)))
    ground_truth = " ".join(list(jieba.cut(ground_truth, cut_all=False))) 
    score = rouge_score(prediction, ground_truth)
    return score

def f1_score(prediction, ground_truth, **kwargs):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def qa_f1_score(prediction, ground_truth, **kwargs):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    return f1_score(prediction_tokens, ground_truth_tokens)


def qa_f1_zh_score(prediction, ground_truth, **kwargs):
    import jieba
    prediction_tokens = list(jieba.cut(prediction, cut_all=False))
    ground_truth_tokens = list(jieba.cut(ground_truth, cut_all=False))
    prediction_tokens = [normalize_zh_answer(token) for token in prediction_tokens]
    ground_truth_tokens = [normalize_zh_answer(token) for token in ground_truth_tokens]
    prediction_tokens = [token for token in prediction_tokens if len(token) > 0]
    ground_truth_tokens = [token for token in ground_truth_tokens if len(token) > 0]
    return f1_score(prediction_tokens, ground_truth_tokens)


# ---- LongBench v2 -------------------------------------------------------------------------------------------------------
class Lbv2Stop:
    """Stop on the parenthesised answer only: extract_answer prefers it anywhere in the response and it has a
    fixed length, so its first match in a prefix is the one found in the full output.  A bare "The correct answer is X" does not
    stop generation (a later "(Y)" would win in pred.py).  loops: the order prompts also stop a repetition loop (it never
    reaches an answer)."""

    def __init__(self, think=False, loops=False):
        self.think, self.loops = think, loops

    def __call__(self, text):
        if self.think:
            return "</think>" in text and LongBenchV2.STOP.search(text.split("</think>")[-1].replace("*", "")) is not None
        if self.loops:
            return LongBenchV2.STOP.search(text.replace("*", "")) is not None or LongBenchV2.looping(text)
        return LongBenchV2.STOP.search(text.replace("*", "")) is not None


class LongBenchV2(BenchRuns):
    """THUDM/LongBench v2, zero-shot setting: prompts/0shot.txt and extract_answer of pred.py at commit
    2e00731f8d0bff23dc4325161044d0ed8af94c1e (max_new_tokens 128).  No context truncation unless --trunc N (official:
    120000 for the 128k models), which applies query_llm's middle cut to the user prompt before the chat template, the
    cut text decoded as transformers 4.x does (hf4_decode).  Generation stops once "The correct answer is (X)" appears
    (Lbv2Stop), otherwise at EOS / 128 tokens; the extracted letter is the one pred.py gets from the full output."""
    name, max_new = "lbv2", 128
    report_keys = ("domain", "difficulty")
    STOP = re.compile(r"The correct answer is \(([A-D])\)")
    ORDER_PROMPTS = ("order", "order_cond", "order_v3")

    ORDER_TAIL = ('Before answering, first review the text from its beginning to its end and write down, in the order in which '
                  'they happen (earliest first), every event or piece of information that is relevant to the question, noting for '
                  'each where or when it happens (for example a date, time, session, turn, step, chapter or section). Do not choose '
                  'or state an answer during this review. Only after the review is complete, use it to work out the answer, and end '
                  'your response with: "The correct answer is (insert answer here)".')
    ORDER_COND_TAIL = ('First decide whether answering this question depends on the order or timing of events in the text (for example '
                       'what happened first or last, before or after something, how something changed over time, or the sequence of '
                       'steps, turns or sessions). Begin your response with "Order needed: yes" or "Order needed: no". If yes, review '
                       'the text from its beginning to its end and write down, in the order in which they happen (earliest first), '
                       'every event or piece of information that is relevant to the question, noting for each where or when it '
                       'happens (for example a date, time, session, turn, step, chapter or section); do not choose or state an answer '
                       'during this review, and only after it is complete work out the answer. If no, answer directly. In both cases '
                       'end your response with: "The correct answer is (insert answer here)".')
    ORDER_V3_TAIL = ('First decide whether answering this question depends on the order, timing or accumulation of events or records '
                     'in the text (for example what happened first or last, before or after something, how something changed over '
                     'time, or totals over rounds, turns, sessions or rows). Begin your response with "Order needed: yes" or "Order '
                     'needed: no". If yes: for each choice, find the sentences in the text that bear on it and copy each of them '
                     'exactly as it appears in the text, word for word inside quotation marks, together with the chapter, section, '
                     'date, session, turn or round heading that comes before it in the text (if there is one). List these quotations '
                     'in the order in which they appear in the text, at most 15 in total. If the question needs a count or total '
                     'over many records, keep a running total only for the entities named in the choices instead of copying every '
                     'record. Then check each choice against the quotations and eliminate the ones they contradict. If no: answer '
                     'directly. In both cases end your response with: "The correct answer is (insert answer here)".')
    OFFICIAL_TAIL = 'Format your response as follows: "The correct answer is (insert answer here)".'
    # Thinking-mode instructions against copy / repetition loops: inserted before the official format line, which
    # stays as is.
    NOCOPY = ("While reasoning, do not copy long passages from the text. Quote at most one short sentence at a time; otherwise "
              "refer to the text in your own words.")
    NOLOOP = ("If you notice that you are repeating the same words, sentences or list items, stop reasoning immediately and give "
              "your best answer.")
    CONCISE = ("Reason efficiently: identify only the parts of the text that matter for this question, note the key facts briefly "
               "in your own words, check each choice against them, and then answer. Do not go through the text item by item.")
    ANTILOOP = {"nocopy": NOCOPY, "noloop": NOLOOP, "nocopy_noloop": NOCOPY + " " + NOLOOP, "concise": CONCISE,
                "concise_all": CONCISE + " " + NOCOPY + " " + NOLOOP}

    def __init__(self, model="qwen3-8b", think=False, think_budget=THINK_BUDGET, lb_prompt="official", order_budget=4096, trunc=0,
                 presence_penalty=0.0, repetition_penalty=1.0, no_repeat_ngram=0, raw=False):
        """think: Qwen3 thinking mode (enable_thinking=True, as the leaderboard's Qwen3 "w/ CoT" rows): the answer is read
        only from the text after </think>, generation may use up to think_budget new tokens (thinking + answer).
        lb_prompt="order": the official prompt's last line is replaced by ORDER_TAIL (list the relevant events in their order
        first, then answer), non-thinking, greedy, up to `order_budget` new tokens; the answer is extracted as usual.
        trunc: query_llm's middle cut to N tokens, the run goes to <tag>_tr<N>."""
        self.raw = bool(raw)                    # base model: plain prompt + "The correct answer is (", the next letter is the answer
        if self.raw and (think or lb_prompt != "official"):
            raise ValueError("raw (base-model prompts) takes the official prompt without thinking")
        super().__init__(model)
        self.think, self.think_budget, self.lb_prompt, self.trunc = bool(think), think_budget, lb_prompt, trunc
        if self.think:
            self.max_new = int(think_budget)
        if lb_prompt in self.ORDER_PROMPTS:
            self.max_new = int(order_budget)
        self.set_sample_extra(sample_extra(presence_penalty, repetition_penalty, no_repeat_ngram))

    def sampling(self, it):
        """Thinking mode decodes with Qwen3's recommended thinking settings (temperature 0.6, top-p 0.95, top-k 20; greedy
        thinking loops until the budget), seeded per item; non-thinking stays greedy."""
        seed = item_seed(it["id"])
        if self.think:
            return {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed, **self.sample_extra}
        if self.lb_prompt in self.ORDER_PROMPTS:                  # long free-form review: Qwen3's non-thinking settings
            return {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": seed}
        return None

    def answer_text(self, response):
        """The part of the response the answer is read from: everything (non-thinking) or the text after </think>
        (thinking; None when the model never closed its thinking within the budget)."""
        if not self.think:
            return response
        return response.split("</think>")[-1] if "</think>" in response else None

    TEMPLATE = ('Please read the following text and answer the question below.\n\n<text>\n$DOC$\n</text>\n\n'
                'What is the correct answer to this question: $Q$\nChoices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n'
                'Format your response as follows: "The correct answer is (insert answer here)".')

    def load(self):
        from lofar.sources import hf_dataset
        f = hf_dataset("longbench_v2") + "data.json"
        data = json.load(open(f))
        for d in data:
            d["id"] = d["_id"]
        return data

    def prompt(self, it):
        tail = {"order": self.ORDER_TAIL, "order_cond": self.ORDER_COND_TAIL, "order_v3": self.ORDER_V3_TAIL}.get(self.lb_prompt)
        if self.lb_prompt in self.ANTILOOP:
            tail = self.ANTILOOP[self.lb_prompt] + "\n\n" + self.OFFICIAL_TAIL
        tpl = self.TEMPLATE if tail is None else self.TEMPLATE.replace(self.OFFICIAL_TAIL, tail)
        return (tpl.replace("$DOC$", it["context"].strip()).replace("$Q$", it["question"].strip())
                .replace("$C_A$", it["choice_A"].strip()).replace("$C_B$", it["choice_B"].strip())
                .replace("$C_C$", it["choice_C"].strip()).replace("$C_D$", it["choice_D"].strip()))

    @staticmethod
    def truncate(prompt, tok, max_len):
        """query_llm of pred.py (HF-tokenizer branch), verbatim apart from max_len = 0 meaning no truncation and the
        decode as transformers 4.x (hf4_decode)."""
        if not max_len:
            return prompt
        input_ids = tok.encode(prompt)
        if len(input_ids) > max_len:
            input_ids = input_ids[:max_len//2] + input_ids[-max_len//2:]
            prompt = hf4_decode(tok, input_ids)
        return prompt

    def encode(self, it, tok):
        """pred.py's vLLM chat request (one user message, add_generation_prompt, no extra specials) on the prompt
        after the optional official truncation."""
        if self.raw:
            return tok(self.truncate(self.prompt(it), tok, self.trunc) + self.RAW_PREFIX).input_ids
        return chat_ids(tok, self.truncate(self.prompt(it), tok, self.trunc), self.think)

    RAW_PREFIX = "\n\nThe correct answer is ("

    def gen(self, it, tok):
        if self.raw:
            return Gen(max_new=3, stop=(")",))
        return Gen(max_new=self.max_new, stop_text=Lbv2Stop(self.think, self.lb_prompt in self.ORDER_PROMPTS), sampling=self.sampling(it))

    @staticmethod
    def extract(response):
        response = response.replace("*", "")
        m = re.search(r"The correct answer is \(([A-D])\)", response) or re.search(r"The correct answer is ([A-D])", response)
        return m.group(1) if m else None

    @staticmethod
    def looping(text, span=400, times=6):
        """The last `span` characters already occur `times` times: the output is cycling."""
        return len(text) > 4000 and text.count(text[-span:]) >= times

    def grade(self, it, pred):
        if self.raw:                            # the continuation of "The correct answer is (": its first non-space character
            s = pred.strip()
            e = s[0] if s and s[0] in "ABCD" else None
            return e, bool(e == it["answer"])
        a = self.answer_text(pred)
        e = self.extract(a) if a is not None else None
        return e, bool(e == it["answer"])

    def meta(self, it):
        return {"domain": it["domain"], "difficulty": it["difficulty"], "length_group": it["length"]}

    def aggregate(self, rows):
        """Overall accuracy and the groups of result.py (compensated=False), in %."""
        rows = list({r["id"]: r for r in rows}.values())
        pct = lambda g: 100 * sum(int(r["correct"]) for r in g) / len(g) if g else float("nan")
        return {"overall": pct(rows), "easy": pct([r for r in rows if r["difficulty"] == "easy"]), "hard": pct([r for r in rows if r["difficulty"] != "easy"]),
                "short": pct([r for r in rows if r["length_group"] == "short"]), "medium": pct([r for r in rows if r["length_group"] == "medium"]),
                "long": pct([r for r in rows if r["length_group"] not in ("short", "medium")]), "n": len(rows),
                "no_answer": sum(r["extracted"] is None for r in rows)}

    def report_more(self, rows):
        if all("length_group" in r and "difficulty" in r for r in rows):
            empty = [r for r in rows if r["pred"] == ""]
            print(f"   official (result.py): {lbv2_official(rows)}   (n={len(rows)})")
            if empty:                                             # pred.py skips an empty output (retried on a later run)
                print(f"   official without the {len(empty)} empty outputs: {lbv2_official([r for r in rows if r['pred'] != ''])}")


def lbv2_official(rows):
    """LongBench v2 result.py (compensated=False): Overall, Easy, Hard, Short, Medium, Long in %, 1 decimal."""
    groups = [("Overall", rows), ("Easy", [r for r in rows if r["difficulty"] == "easy"]), ("Hard", [r for r in rows if r["difficulty"] != "easy"]),
              ("Short", [r for r in rows if r["length_group"] == "short"]), ("Medium", [r for r in rows if r["length_group"] == "medium"]),
              ("Long", [r for r in rows if r["length_group"] not in ("short", "medium")])]
    return "  ".join(f"{k} {round(100 * sum(int(r['correct']) for r in g) / len(g), 1) if g else '-'}" for k, g in groups)


# ---- LongBench v1 -------------------------------------------------------------------------------------------------------
class LongBenchV1(BenchRuns):
    """THUDM/LongBench (v1): LongBench/pred.py, eval.py and metrics.py at commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e
    (metrics.py verbatim, above).
    - data: data/<task>.jsonl of the THUDM/LongBench data.zip, ids "<task>/<_id>"; tasks = en16 (default: the 16
      English tasks reported by the extension / KV-cache papers), zh5, all21 (= the 21 tasks of the paper), e (the 13
      LongBench-E files, <task>_e), or a comma list of these and task names.
    - prompt: dataset2prompt[task].format(**record); --trunc N = pred.py's middle truncation of this raw prompt to N tokens
      (model2maxlen: 3500 / 7500 / 15500 / 31500 for 4k / 8k / 16k / 32k windows); without --trunc the full context.
    - chat: pred.py's build_chat has no Llama-3 / Qwen branch (it would return the raw prompt).  As usual for instruct
      models (KVCache-Factory run_longbench) the model's chat template wraps the (truncated) prompt, Qwen3 with
      enable_thinking=False, except for trec, triviaqa, samsum, lsht, lcc and repobench-p, which pred.py keeps as raw text
      tokenized with the tokenizer's default special tokens; a tokenizer without a chat template (llama3-8b base) gets
      the raw prompt for every task, as build_chat.
    - decode: as transformers 4.x (hf4_decode): Llama-3's tokenizer config sets clean_up_tokenization_spaces, so 4.x
      removes the space before . , ? ! and in 's / n't etc. from both halves of a truncated prompt and from the
      prediction; transformers 5 does not, so it is applied here.  Qwen3 (flag false) is unaffected.  The row keeps the
      raw decode as "pred_raw" when the cleanup changed it, and "hf4_cleanup".
    - generation: greedy, max_new = dataset2maxlen[task], stop on the model's EOS (generation config); samsum:
      eos_token_id = [tokenizer EOS, id of "\\n"] and min_length = prompt + 1 (neither may be the first new token).
    - score: eval.py: first line of the prediction for trec / triviaqa / samsum / lsht, max over the gold answers of
      dataset2metric[task] with all_classes; per item in [0, 1], stored as the row fields "correct" and "score".
      fuzz.ratio (lcc, repobench-p) runs on difflib.SequenceMatcher, the backend of the official requirements.txt
      (fuzzywuzzy without python-Levenshtein, which scores differently), recorded as the row field "fuzz".
      The recursion limit gives rouge-L's recursive LCS the stack headroom of `python eval.py` (see grade)."""
    name, max_new, graded = "lbv1", 512, True
    FUZZ = "difflib"
    ZIP = "longbench"                                   # a dataset of lofar/sources.py: <snapshot>/data.zip
    EN16 = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "gov_report", "qmsum", "multi_news",
            "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    ZH5 = ["multifieldqa_zh", "dureader", "vcsum", "lsht", "passage_retrieval_zh"]
    E13 = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news", "trec", "triviaqa", "samsum",
           "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    N = {**{t: 200 for t in EN16 + ZH5}, "multifieldqa_en": 150, "lcc": 500, "repobench-p": 500,
         **{t + "_e": 300 for t in E13}, "qasper_e": 224, "multifieldqa_en_e": 150, "multi_news_e": 294}   # items per file
    CATEGORIES = [("Single-Doc QA", ["narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh"]),
                  ("Multi-Doc QA", ["hotpotqa", "2wikimqa", "musique", "dureader"]),
                  ("Summarization", ["gov_report", "qmsum", "multi_news", "vcsum"]),
                  ("Few-shot", ["trec", "triviaqa", "samsum", "lsht"]),
                  ("Synthetic", ["passage_count", "passage_retrieval_en", "passage_retrieval_zh"]),
                  ("Code", ["lcc", "repobench-p"])]
    NO_CHAT = ("trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p")    # pred.py: raw prompt for these
    FIRST_LINE = ("trec", "triviaqa", "samsum", "lsht")                       # eval.py: first line of the prediction
    # config/dataset2prompt.json and config/dataset2maxlen.json, verbatim
    PROMPT = {
        "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
        "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
        "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        "multifieldqa_zh": "阅读以下文字并用中文简短回答：\n\n{context}\n\n现在请基于上面的文章回答下面的问题，只告诉我答案，不要输出任何其他字词。\n\n问题：{input}\n回答：",
        "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        "dureader": "请基于给定的文章回答下述问题。\n\n文章：{context}\n\n请基于上述文章回答下面的问题。\n\n问题：{input}\n回答：",
        "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
        "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
        "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
        "vcsum": "下面有一段会议记录，请你阅读后，写一段总结，总结会议的内容。\n会议记录：\n{context}\n\n会议总结：",
        "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
        "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
        "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
        "lsht": "请判断给定新闻的类别，下面是一些例子。\n\n{context}\n{input}",
        "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
        "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
        "passage_retrieval_zh": "以下是若干段落文字，以及其中一个段落的摘要。请确定给定的摘要出自哪一段。\n\n{context}\n\n下面是一个摘要\n\n{input}\n\n请输入摘要所属段落的编号。答案格式必须是\"段落1\"，\"段落2\"等格式\n\n答案是：",
        "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
        "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n",
    }
    MAXLEN = {"narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64, "multifieldqa_zh": 64, "hotpotqa": 32, "2wikimqa": 32,
              "musique": 32, "dureader": 128, "gov_report": 512, "qmsum": 512, "multi_news": 512, "vcsum": 512, "trec": 64,
              "triviaqa": 32, "samsum": 128, "lsht": 64, "passage_count": 32, "passage_retrieval_en": 32,
              "passage_retrieval_zh": 32, "lcc": 64, "repobench-p": 64}
    # eval.py dataset2metric (function names of the metrics above)
    METRIC = {"narrativeqa": "qa_f1_score", "qasper": "qa_f1_score", "multifieldqa_en": "qa_f1_score",
              "multifieldqa_zh": "qa_f1_zh_score", "hotpotqa": "qa_f1_score", "2wikimqa": "qa_f1_score", "musique": "qa_f1_score",
              "dureader": "rouge_zh_score", "gov_report": "rouge_score", "qmsum": "rouge_score", "multi_news": "rouge_score",
              "vcsum": "rouge_zh_score", "trec": "classification_score", "triviaqa": "qa_f1_score", "samsum": "rouge_score",
              "lsht": "classification_score", "passage_retrieval_en": "retrieval_score", "passage_count": "count_score",
              "passage_retrieval_zh": "retrieval_zh_score", "lcc": "code_sim_score", "repobench-p": "code_sim_score"}

    def __init__(self, model="qwen3-8b", tasks="en16", trunc=0, per_task=0, raw=False):
        """trunc: pred.py's middle cut to N tokens, the run goes to <tag>_tr<N>.  per_task: only the first N items of every task.
        raw: the raw prompt for every task even when the tokenizer has a chat template (a base model with a borrowed one)."""
        super().__init__(model)
        self.tasks, self.trunc, self.per_task, self.raw = self.parse_tasks(tasks), trunc, per_task, bool(raw)

    @classmethod
    def parse_tasks(cls, spec):
        groups = {"en16": cls.EN16, "zh5": cls.ZH5, "all21": cls.EN16 + cls.ZH5, "e": [t + "_e" for t in cls.E13]}
        out = []
        for s in (spec or "en16").split(","):
            for t in groups.get(s.strip(), [s.strip()]):
                if t not in cls.N:
                    raise ValueError(f"unknown LongBench task {t!r}; groups {sorted(groups)}, tasks {sorted(cls.N)}")
                if t not in out:
                    out.append(t)
        return out

    @staticmethod
    def base(it):
        return it["task"].removesuffix("_e")                   # LongBench-E files use the prompt / metric of their task

    @classmethod
    def lang(cls, task):
        return "zh" if task.removesuffix("_e") in cls.ZH5 else "en"

    @classmethod
    def category(cls, task):
        return next(c for c, ts in cls.CATEGORIES if task.removesuffix("_e") in ts)

    def load(self):
        from lofar.sources import hf_dataset
        z = zipfile.ZipFile(hf_dataset(self.ZIP) + "data.zip")
        items = []
        for t in self.tasks:
            for line in z.read(f"data/{t}.jsonl").decode("utf-8").split("\n"):   # not splitlines(): U+2028 inside records
                if line.strip():
                    d = json.loads(line)
                    d.update(id=f"{t}/{d['_id']}", task=t, answer=d["answers"])
                    items.append(d)
        return self.first_per_task(items)

    def prompt(self, it):
        return self.PROMPT[self.base(it)].format(**it)

    @staticmethod
    def truncate(prompt, tok, max_length):
        """pred.py's middle truncation, verbatim apart from max_length = 0 meaning none and the decode of each half as
        transformers 4.x (hf4_decode)."""
        if not max_length:
            return prompt
        tokenized_prompt = tok(prompt, truncation=False).input_ids
        if len(tokenized_prompt) > max_length:
            half = int(max_length/2)
            prompt = hf4_decode(tok, tokenized_prompt[:half])+hf4_decode(tok, tokenized_prompt[-half:])
        return prompt

    def text(self, it, tok, trunc=0):
        """(text for the tokenizer, add_special_tokens): the truncated prompt, chat-wrapped unless the task is in NO_CHAT
        or the tokenizer has no chat template (pred.py's build_chat returns the raw prompt for a model it does not know)."""
        p = self.truncate(self.prompt(it), tok, trunc)
        if self.raw or self.base(it) in self.NO_CHAT or not getattr(tok, "chat_template", None):
            return p, True
        return tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False, enable_thinking=False), False

    def encode(self, it, tok):
        text, special = self.text(it, tok, self.trunc)
        return tok(text, add_special_tokens=special).input_ids

    def gen(self, it, tok):
        """Generate to EOS / max_new, as pred.py.  samsum: eos_token_id = [tokenizer EOS, id of "\\n"], and neither may be the first
        new token (min_length = prompt + 1)."""
        if self.base(it) == "samsum":
            eos = frozenset({tok.eos_token_id, tok.encode("\n", add_special_tokens=False)[-1]})
            return Gen(max_new=self.MAXLEN["samsum"], eos=eos, ban_first=tuple(sorted(eos)))
        return Gen(max_new=self.MAXLEN[self.base(it)])

    def postprocess(self, text):
        """pred.py's tokenizer.decode(output) under transformers 4.x, from the worker's plain decode."""
        return clean_up_tokenization(text) if model_cleanup(self.model) else text

    def grade(self, it, pred):
        base = self.base(it)
        prediction = pred.lstrip('\n').split('\n')[0] if base in self.FIRST_LINE else pred
        metric = globals()[self.METRIC[base]]
        f, depth = sys._getframe(), 0
        while f is not None:
            depth, f = depth + 1, f.f_back
        limit = sys.getrecursionlimit()
        # eval.py runs at Python's default limit 1000 and calls the metric from scorer() at frame depth 2 (<module> ->
        # scorer); beyond it rouge's recursive LCS raises and the metric returns 0.0.  Same headroom from this depth:
        sys.setrecursionlimit(1000 + depth - 2)
        try:
            score = 0.
            for ground_truth in it["answers"]:
                score = max(score, metric(prediction, ground_truth, all_classes=it["all_classes"]))
        finally:
            sys.setrecursionlimit(limit)
        return prediction, float(score)

    def meta(self, it):
        return {"task": it["task"], "length": it["length"], "all_classes": it["all_classes"], "fuzz": self.FUZZ, "hf4_cleanup": model_cleanup(self.model)}

    @classmethod
    def category_scores(cls, sc):
        """sc: task -> eval.py score (0-100).  Per language ("en", "zh", "all"; code counts for both languages): category
        averages = mean of the category's task scores, and their macro average (README "Avg" / paper "Overall")."""
        out = {}
        for lang in ("en", "zh", "all"):
            cats = {}
            for cat, ts in cls.CATEGORIES:
                v = [sc[t] for t in ts if t in sc and (lang == "all" or cat == "Code" or cls.lang(t) == lang)]
                if v:
                    cats[cat] = float(np.mean(v))
            out[lang] = (cats, float(np.mean(list(cats.values()))) if cats else float("nan"))
        return out

    def aggregate(self, rows):
        """Task scores of eval.py (0-100, 2 decimals), the category averages and macro overall per language ("<lang>/<category>",
        "<lang>/overall"), "avg_en" and "avg" as the report prints them and "avg_tasks", the mean of the unrounded task means."""
        rows = list({r["id"]: r for r in rows}.values())
        by = {}
        for r in rows:
            by.setdefault(r["task"], []).append(r["correct"])
        sc = {t: round(100 * sum(v) / len(v), 2) for t, v in by.items()}
        out = dict(sc)
        main = {t: s for t, s in sc.items() if not t.endswith("_e")}
        if main:
            for lang, (cats, overall) in self.category_scores(main).items():
                out.update({f"{lang}/{c}": v for c, v in cats.items()})
                out[f"{lang}/overall"] = overall
            en = [main[t] for t in self.EN16 if t in main]
            if en:
                out["avg_en"] = float(np.mean(en))
            out["avg"] = float(np.mean(list(main.values())))
        if by:
            out["avg_tasks"] = 100 * float(np.mean([np.mean(v) for v in by.values()]))
        e = [sc[t] for t in sc if t.endswith("_e")]
        if e:
            out["avg_e"] = float(np.mean(e))
        return out

    def report(self, rows, where="", tasks=None):
        """eval.py per task (round(100 * mean, 2)); category averages and overall numbers of the paper / README (LongBench-E:
        scorer_e buckets of the record's length field, 0-4k / 4-8k / 8k+ words, characters for Chinese).  Expected tasks =
        `tasks` (the run's list) plus every task of a group (en16, zh5, LongBench-E) with rows; a missing or partly done task
        is listed with '*', and so is every average that does not cover its complete task set."""
        C = self
        if not rows:
            return
        by = {}
        for r in rows:
            by.setdefault(r["task"], []).append(r)
        sc = {t: round(100 * sum(r["correct"] for r in rs) / len(rs), 2) for t, rs in by.items()}
        E = [t + "_e" for t in C.E13]
        exp = set(tasks or ()) | set(by)
        for grp in (C.EN16, C.ZH5, E):
            if any(t in by for t in grp):
                exp |= set(grp)
        order = [t for t in C.EN16 + C.ZH5 + E if t in exp]
        full = lambda t: len(by.get(t, ())) == C.N[t]
        star = lambda ts: "" if all(full(t) for t in ts) else "*"
        env = sorted({f"fuzz {r.get('fuzz', '?')}, 4.x decode cleanup {r.get('hf4_cleanup', '?')}" for r in rows})
        print(f"== lbv1 / {os.path.basename(where)}: {len(rows)} items, {len(by)} tasks   (score = eval.py, n = done / in the file)")
        print(f"   scoring: {' | '.join(env)}" + ("   <- MIXED settings in this directory" if len(env) > 1 else ""))
        for t in order:
            rs = by.get(t, [])
            if not rs:
                print(f"   {t:22s} {C.category(t):14s} {C.lang(t)}  {'-':>6s}   n {0:3d}/{C.N[t]}*")
                continue
            line = (f"   {t:22s} {C.category(t):14s} {C.lang(t)}  {sc[t]:6.2f}   n {len(rs):3d}/{C.N[t]}{star([t])}"
                    f"   prompt tokens mean {np.mean([r['prompt_len'] for r in rs]):6.0f} max {max(r['prompt_len'] for r in rs):6d}")
            if t.endswith("_e"):
                bk = [("0-4k", [r for r in rs if r["length"] < 4000]), ("4-8k", [r for r in rs if 4000 <= r["length"] < 8000]),
                      ("8k+", [r for r in rs if r["length"] >= 8000])]
                line += "   " + "  ".join(f"{k} {round(100 * float(np.mean([r['correct'] for r in g])), 2):.2f}" if g else f"{k} -" for k, g in bk)
            print(line)
        if star(order):
            print("   * missing or incomplete: a task score covers the items done so far; an average marked * covers only the "
                  "tasks with rows (not comparable to published numbers)")
        main = {t: s for t, s in sc.items() if not t.endswith("_e")}
        if main:
            agg = C.category_scores(main)
            langs = (["en"] if any(t in main for t in C.EN16) else []) + (["zh", "all"] if any(t in main for t in C.ZH5) else [])
            for lang in langs:
                need = [t for t in C.EN16 + C.ZH5 if lang == "all" or C.category(t) == "Code" or C.lang(t) == lang]
                in_cat = lambda c: [t for t in need if C.category(t) == c]
                cats, overall = agg[lang]
                n_cat = sum(not star(in_cat(c)) for c, _ in C.CATEGORIES)
                note = "" if not star(need) else f"*  ({n_cat}/6 categories, {sum(full(t) for t in need)}/{len(need)} tasks complete)"
                print(f"   categories ({lang.upper():3s}): " + "  ".join(f"{c} {v:.2f}{star(in_cat(c))}" for c, v in cats.items())
                      + f"   | Overall (macro over categories) {overall:.2f}{note}")
            en = [main[t] for t in C.EN16 if t in main]
            if en:
                print(f"   Avg over the English tasks {np.mean(en):.2f}{star(C.EN16)} ({sum(full(t) for t in C.EN16)}/16 tasks complete)"
                      + (f"   | Avg over all {len(main)} tasks {np.mean(list(main.values())):.2f}{star(C.EN16 + C.ZH5)}" if len(main) > len(en) else ""))
            pool = [r for r in rows if not r["task"].endswith("_e")]
            lb = [(0, 8192, "<=8k"), (8192, 16384, "8k-16k"), (16384, 32768, "16k-32k"), (32768, 10**9, ">32k")]
            print("   by prompt tokens (mean item score x100, tasks pooled): " + "   ".join(
                f"{lab} {100 * np.mean([r['correct'] for r in g]):.2f} (n={len(g)})" for a, b, lab in lb if (g := [r for r in pool if a < r["prompt_len"] <= b])))
        e = [t for t in E if t in by]
        if e:
            print(f"   LongBench-E: Avg over {len(e)} tasks {np.mean([sc[t] for t in e]):.2f}{star(E)} ({sum(full(t) for t in E)}/13 tasks complete)")
