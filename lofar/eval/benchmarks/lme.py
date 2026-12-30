"""LongMemEval-S: the prompt, the generation task and the judge.

Generation rows go to <root>/lme<model suffix>/<tag>/results.jsonl.  The answers are graded afterwards by a GPT judge over the
network, not in the scoring stage: judge(run_dir) reads results.jsonl and writes judged.jsonl and metrics.json next to it."""
import json
import os
import re
import time

import numpy as np

from lofar.eval.benchmarks.common import Base, chat_template, model_suffix, read_jsonl, rounded
from lofar.paths import TUNING
from lofar.eval.core import Gen

LME_SYN = f"{TUNING}/lme_syn_v1.json"         # the synthetic LongMemEval-style set of the validation set (python -m lofar.data prepare)


def lme_s():
    """LongMemEval-S, the pinned release (lofar/sources.py)."""
    from lofar.sources import hf_dataset
    return hf_dataset("longmemeval") + "longmemeval_s"


LME_SYSTEM = ("You are a precise answer extractor. Output ONLY a brief, direct answer to the user's question, based on the chat "
              "history provided. Do not show reasoning, do not repeat the question, do not explain — just the answer.")
JUDGE_PROMPT = """You are evaluating whether a model's answer correctly responds to a user's question, given a known gold answer.

Question: {question}

Gold answer: {gold}

Model's answer: {pred}

Is the model's answer essentially correct? Some flexibility is allowed:
- Surface wording can differ (e.g., "Business Administration" vs "a degree in Business Administration")
- Extra unrelated info is OK as long as the gold information is present
- Numerical answers should match (allow rounding)
- Empty / refusal / "I don't know" → INCORRECT

Output ONLY "YES" or "NO" — no explanation."""


def lme_prompt(sample):
    """The prompt of one sample: the sessions in order, each under a header with its number, date and id, then the question."""
    parts = []
    for i, (date, sid, sess) in enumerate(zip(sample["haystack_dates"], sample["haystack_session_ids"], sample["haystack_sessions"])):
        lines = [f"### Session {i + 1} ({date}) [id={sid}]"]
        for turn in sess:
            lines.append(f"{turn.get('role', '?').capitalize()}: {turn.get('content', '').strip()}")
        parts.append("\n".join(lines))
    history = "\n\n".join(parts)
    return ("Below is your past chat history with the user, organized as multiple sessions in chronological order. Read it "
            "carefully and answer the user's final question based ONLY on what you can find in the history.\n\n"
            f"<chat_history>\n{history}\n</chat_history>\n\n"
            f"Question (asked on {sample['question_date']}): {sample['question']}\nAnswer:")


class LongMemEval(Base):
    """n: questions.  max_new: 0 = 128."""
    name = "lme"

    def __init__(self, model="qwen3-8b", n=500, max_new=0, data=None, raw=False):
        super().__init__(model)
        self.n, self.max_new, self.data = n, max_new, data      # data: another file in the LongMemEval-S format (a tuning set)
        self.raw = bool(raw)        # base model: the same text without a chat template, the answer ends at a newline

    def load(self):
        return [{**s, "id": s["question_id"]} for s in json.load(open(self.data or lme_s()))[: self.n]]

    def encode(self, item, tok):
        if self.raw:                # the instruction, a blank line, the prompt (it ends with "Answer:"); the tokenizer's specials
            return tok(LME_SYSTEM + "\n\n" + lme_prompt(item)).input_ids
        messages = [{"role": "system", "content": LME_SYSTEM}, {"role": "user", "content": lme_prompt(item)}]
        chat = chat_template(tok, messages, add_generation_prompt=True, enable_thinking=False)
        return tok(chat, add_special_tokens=False).input_ids

    def gen(self, item, tok):
        if self.raw:                # a short answer: stop at the first newline, which may not be the first token
            nl = tuple(sorted({t for s in ("\n", "\n\n", " \n") for t in tok(s, add_special_tokens=False).input_ids[-1:]}))
            return Gen(max_new=self.max_new or 128, stop=("\n",), ban_first=nl)
        return Gen(max_new=self.max_new or 128)

    def score(self, item, text, info):
        return {"question_id": item["question_id"], "question_type": item["question_type"], "question": item["question"],
                "answer": item["answer"], "prediction": text, **rounded(info, 3)}

    def results_path(self, root, model, tag):
        return f"{self.run_dir(root, model, tag)}/results.jsonl"

    def run_dir(self, root, model, tag):
        extra = "_" + os.path.splitext(os.path.basename(self.data))[0] if self.data else ""
        return f"{root}/lme{model_suffix(model)}{'_raw' if self.raw else ''}{extra}/{tag}"

    def row_id(self, row):
        return row["question_id"]

    def aggregate(self, rows):
        """Judged rows (read_judged): the accuracies of metrics.json in percent."""
        return {k: 100 * v["mean"] for k, v in metrics(rows).items()}

    def read_judged(self, root, model, tag):
        f = f"{self.run_dir(root, model, tag)}/judged.jsonl"
        return list({r["question_id"]: r for r in read_jsonl(f)}.values()) if os.path.exists(f) else []


# ---- the official judge --------------------------------------------------------------------------------------------------------
# Prompts copied verbatim from get_anscheck_prompt of the official evaluation (LongMemEval repository, src/evaluation/evaluate_qa.py):
# one prompt per question type, and one for the abstention items (question ids with "_abs"), on which a model
# is right when it says that the question cannot be answered.  The official judge is gpt-4o-2024-08-06 at temperature 0 with 10
# output tokens, and an answer counts as correct when the reply contains "yes".
OFFICIAL_PLAIN = 'I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.'
OFFICIAL_TEMPORAL = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
OFFICIAL_UPDATE = 'I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.'
OFFICIAL_PREFERENCE = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
OFFICIAL_ABSTENTION = 'I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only.'
OFFICIAL = {"single-session-user": OFFICIAL_PLAIN, "single-session-assistant": OFFICIAL_PLAIN, "multi-session": OFFICIAL_PLAIN,
            "temporal-reasoning": OFFICIAL_TEMPORAL, "knowledge-update": OFFICIAL_UPDATE, "single-session-preference": OFFICIAL_PREFERENCE}


def official_prompt(row):
    """The official judge prompt of one result row (question_id, question_type, question, answer, prediction)."""
    template = OFFICIAL_ABSTENTION if "_abs" in row["question_id"] else OFFICIAL[row["question_type"]]
    return template.format(row["question"], row["answer"], row["prediction"])


def judge_verdict(raw):
    """The judge's score from its raw reply."""
    m = re.match(r"^(yes|no)\b", raw, re.IGNORECASE)
    return 1.0 if (m and m.group(1).lower() == "yes") else 0.0


def metrics(rows):
    """metrics.json: {key: {"n", "mean"}} for each question type, overall, overall_no_abstention, abstention."""
    by = {}
    for r in rows:
        if r.get("score") is None:                      # not judged, or a failed call
            continue
        for key in (r["question_type"], "overall", "overall_no_abstention" if "_abs" not in r["question_id"] else "abstention"):
            by.setdefault(key, []).append(r["score"])
    return {k: {"n": len(v), "mean": float(np.mean(v))} for k, v in sorted(by.items())}


def judge_client(judge_model):
    """(client, model): an OpenAI client with the key of $OPENAI_API_KEY (and the endpoint of $OPENAI_BASE_URL when that is set)."""
    from openai import OpenAI
    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "")), judge_model


def judge(run_dir, judge_model="gpt-4o-2024-08-06", threads=8, client=None, protocol="generic"):
    """GPT-4o judge over results.jsonl; returns the metrics.  Resumable; failed calls are redone by the next run.  client: an
    OpenAI-style client, default judge_client.
    protocol "generic": one prompt for every question (JUDGE_PROMPT; a refusal is always wrong), writes
    judged.jsonl + metrics.json.
    protocol "official": the prompts and the verdict rule of the official evaluation (official_prompt), writes
    judged_official.jsonl + metrics_official.json; the generic files are left as they are."""
    assert protocol in ("generic", "official"), protocol
    sfx = "_official" if protocol == "official" else ""
    from concurrent.futures import ThreadPoolExecutor
    if client is None:
        client, judge_model = judge_client(judge_model)
    rows = read_jsonl(f"{run_dir}/results.jsonl")
    jp = f"{run_dir}/judged{sfx}.jsonl"
    judged = {r["question_id"]: r for r in read_jsonl(jp)} if os.path.exists(jp) else {}
    judged = {k: v for k, v in judged.items() if v.get("score") is not None}        # earlier failed calls are redone
    todo = [r for r in rows if r["question_id"] not in judged]

    def one(r):
        prompt = official_prompt(r) if protocol == "official" else JUDGE_PROMPT.format(question=r["question"], gold=r["answer"], pred=r["prediction"][:8000])
        for attempt in range(6):
            try:
                resp = client.chat.completions.create(model=judge_model, messages=[{"role": "user", "content": prompt}],
                                                      temperature=0.0, max_tokens=10)
                raw = resp.choices[0].message.content.strip()
                score = float("yes" in raw.lower()) if protocol == "official" else judge_verdict(raw)
                return {**r, "score": score, "judge_raw": raw}
            except Exception as e:                                                   # rate limits etc.
                err = str(e)
                if type(e).__name__ in ("AuthenticationError", "PermissionDeniedError") or "401" in err[:20]:
                    raise RuntimeError(f"[lme-judge] the judge API rejected the key ({type(e).__name__}); nothing written, fix the key and rerun") from None
                time.sleep(min(2 ** attempt, 30))
        return {**r, "score": None, "judge_raw": f"ERROR {err[:100]}"}
    print(f"[lme-judge] {protocol} {run_dir}: {len(todo)} to judge ({len(judged)} done)", flush=True)
    if todo:
        one(todo[0])                                    # fail fast (and before any thread starts) if the key is rejected
    with ThreadPoolExecutor(threads) as ex, open(jp, "a", encoding="utf-8") as f:
        for k, out in enumerate(ex.map(one, todo)):
            if out["score"] is None:                    # a failed call is not a judgment: leave it for the next run
                continue
            judged[out["question_id"]] = out
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(todo)}", flush=True)
    m = metrics(judged.values())
    json.dump(m, open(f"{run_dir}/metrics{sfx}.json", "w"), indent=1)
    for k, v in m.items():
        print(f"  {k:28s} n={v['n']:3d}  acc {v['mean']:.3f}")
    return m
