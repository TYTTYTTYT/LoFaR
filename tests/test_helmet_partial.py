"""Partial HELMET runs (lofar/eval/helmet.py --first / --reuse): the row selection and the cache copy, on made-up data (CPU, no
HELMET data needed).  That --first gives the first items of the official sets is checked on the real data by a dry run:

    python -m lofar.eval.helmet --backend dry --model qwen3-8b --col lofar --configs recall,rag,rerank,longqa,summ,icl --first 3 --gpus ""
    python tools/helmet_lengths.py check $LOFAR_OUT/helmet_dry_first3/qwen3-8b/<tag> tools/helmet_ref/qwen3_input_len.json

    python tests/test_helmet_partial.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lofar.eval import helmet as H


def test_rows():
    assert H.first_rows(None, 100, 20) == list(range(20))
    assert H.first_rows(None, 7, 20) == list(range(7))
    keys = [q for q in "abcde" for _ in range(6)]                     # KILT: a question's six depths lie together
    assert H.first_rows(keys, len(keys), 2) == list(range(12))
    keys = list("abcabc")                                             # not together: every row of the first two questions
    assert H.first_rows(keys, 6, 2) == [0, 1, 3, 4]
    assert H.first_rows([{"q": 1}, {"q": 1}, {"q": 2}], 3, 1) == [0, 1]
    assert H.unit_key("kilt_nq", ["question", "ctxs"]) == "question"
    assert H.unit_key("kilt_popqa_3", ["id", "question"]) == "id"
    assert H.unit_key("kilt_hotpotqa", ["question"]) == "question"
    assert H.unit_key("msmarco_rerank_psg", ["qid", "query"]) == "qid"
    for name in ("json_kv", "narrativeqa_130772", "ruler_niah_mk_2", "alce_asqa_700", "icl_banking77_5900shot_balance",
                 "infbench_qa_eng_130862", "multi_lexsum_130372"):
        assert H.unit_key(name, ["id", "question", "qid"]) is None, name


def test_keep_first():
    def fake():
        class Eval:
            @staticmethod
            def load_data(args, dataset, path=None, demo_path=None):
                if dataset == "kilt_nq":
                    return {"data": [dict(question=f"q{i // 6}", depth=i % 6) for i in range(600)]}
                if dataset == "mixed_nq":
                    return {"data": [dict(question=f"q{i % 3}") for i in range(6)]}
                return {"data": [dict(question="same", i=i) for i in range(100)]}
        return Eval
    ev = fake()
    H.keep_first(ev, 20)
    assert len(ev.load_data(None, "kilt_nq")["data"]) == 120
    assert [x["i"] for x in ev.load_data(None, "json_kv")["data"]] == list(range(20))
    assert len(ev.load_data(None, "mixed_nq")["data"]) == 6          # fewer questions than asked for: all of them
    ev = fake()
    H.keep_first(ev, 2)
    try:
        ev.load_data(None, "mixed_nq")
    except RuntimeError as e:
        assert "not its first" in str(e)
    else:
        raise AssertionError("rows of one question apart must stop the run")


def test_reuse():
    meta = dict(model="m", backend="engine", tag="t", spec=dict(model="m", arena_gb=10), helmet="abc", extra=[], first=None,
                max_test_samples=None)
    with tempfile.TemporaryDirectory() as tmp:
        a, b, c = (os.path.join(tmp, x) for x in "abc")
        for d in (a, b, c):
            os.makedirs(d)
        json.dump({**meta, "first": 20, "spec": dict(model="m", arena_gb=99), "extra": ["--overwrite"]}, open(os.path.join(a, "run_meta.json"), "w"))
        with open(os.path.join(a, "engine_cache.jsonl"), "w") as f:
            f.write(json.dumps(dict(key="k1", tokens=[1], info={})) + "\n" + json.dumps(dict(key="k2", tokens=[2], info={})) + "\n" + '{"key": "cut')
        with open(os.path.join(b, "engine_cache.jsonl"), "w") as f:   # this run's own cache, its last line cut by a crash
            f.write(json.dumps(dict(key="k2", tokens=[2], info={})) + "\n" + '{"key": "k9", "tok')
        H.reuse_caches(b, [a, b], meta)
        rows = []
        for line in open(os.path.join(b, "engine_cache.jsonl")):
            try:
                rows.append(json.loads(line)["key"])
            except json.JSONDecodeError:
                pass
        assert rows == ["k2", "k1"], rows
        json.dump({**meta, "tag": "other"}, open(os.path.join(c, "run_meta.json"), "w"))
        try:
            H.reuse_caches(b, [c], meta)
        except SystemExit as e:
            assert "other tag" in str(e)
        else:
            raise AssertionError("another method's cache must be refused")


if __name__ == "__main__":
    test_rows()
    test_keep_first()
    test_reuse()
    print("helmet partial-run tests: ok")
