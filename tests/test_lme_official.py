"""The official LongMemEval judge prompts (lofar.eval.benchmarks.lme.official_prompt): the right template for every question type
and for the abstention items.  No GPU, no network.   python tests/test_lme_official.py"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib.util
spec = importlib.util.spec_from_file_location("lme_src", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lofar/eval/benchmarks/lme.py"))


def load():
    try:
        from lofar.eval.benchmarks import lme
        return lme
    except Exception:                       # the package imports the kernels (GPU); the prompts need none of it
        src = open(spec.origin).read()
        ns = {}
        a = src.index("OFFICIAL_PLAIN = "); b = src.index("def judge_verdict")
        exec(src[a:b], ns)
        return type("L", (), ns)


def main():
    L = load()
    row = dict(question_id="q1", question="Q?", answer="A", prediction="P")
    marks = {"single-session-user": None, "single-session-assistant": None, "multi-session": None, "temporal-reasoning": "off-by-one",
             "knowledge-update": "updated answer", "single-session-preference": "Rubric: A"}
    special = [m for m in marks.values() if m]
    for qt, mark in marks.items():
        p = L.official_prompt({**row, "question_type": qt})
        assert "Question: Q?" in p and "Model Response: P" in p and p.endswith("Answer yes or no only."), qt
        assert all((m in p) == (m == mark) for m in special), qt
        assert ("Correct Answer: A" in p) == (qt != "single-session-preference"), qt
        pa = L.official_prompt({**row, "question_type": qt, "question_id": "q1_abs"})
        assert pa.startswith("I will give you an unanswerable question") and "Explanation: A" in pa, qt
    print("official LongMemEval judge prompts: ok")


if __name__ == "__main__":
    main()
