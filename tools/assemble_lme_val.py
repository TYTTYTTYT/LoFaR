"""Assemble the synthetic LongMemEval-style validation set into the LongMemEval-S format.

data/tuning/lme_syn_v1 holds, per item, the question, the answer and the evidence sessions (items/), and a structural spec
(slots.json) that names one real LongMemEval-S item as its template.  The haystack of an item takes the template's number of
sessions, its dates and its evidence positions; the evidence sessions are the item's own; every other session is a filler drawn from
the real set's sessions that are evidence for no question, of about the size of the template's filler at that place and never one of
the template's own sessions.  The result reads like LongMemEval-S (same fields) and runs through the `lme` benchmark with
`--bench-opts '{"data": ...}'`.

    python tools/assemble_lme_val.py data/tuning/lme_syn_v1 --out $LOFAR_DATA/tuning/lme_syn_v1.json

Usually run through `python -m lofar.data prepare` (step `tuning`), which checks the output against data/checksums.json.
"""
import argparse
import bisect
import datetime as dt
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lofar.eval.benchmarks.lme import lme_s  # noqa: E402


def fmt_date(d):
    return d.strftime("%Y/%m/%d (%a) %H:%M")


def parse_date(s):
    return dt.datetime.strptime(s[:10] + s[-6:], "%Y/%m/%d %H:%M")


def load_slots(d):
    return {s["question_id"]: s for s in json.load(open(f"{d}/slots.json"))}


def load_items(d):
    out = {}
    for f in sorted(glob.glob(f"{d}/items/*.json")):
        it = json.load(open(f))
        out[it.get("question_id", os.path.basename(f)[:-5])] = it
    return out


def assemble(src, out_path, seed=20261103, accepted=None):
    """Write the items of `src` named in the id list `accepted` (default: src/accepted.txt) as one LongMemEval-S style file."""
    real = json.load(open(lme_s()))
    by_id = {q["question_id"]: q for q in real}
    evidence = {s for q in real for s in q["answer_session_ids"]}
    pool = {}                                              # filler pool: real sessions that are evidence for no real question
    for q in real:
        for sid, s in zip(q["haystack_session_ids"], q["haystack_sessions"]):
            if sid not in evidence:
                pool[sid] = s
    size = sorted((sum(len(t["content"]) for t in s), sid) for sid, s in pool.items())
    sizes = [x for x, _ in size]
    slots, items = load_slots(src), load_items(src)
    acc = set(open(accepted or f"{src}/accepted.txt").read().split())
    out = []
    for qid in sorted(acc):
        rng = random.Random(f"{seed}-{qid}")               # per item: a haystack does not depend on the other items
        sl, it, tq = slots[qid], items[qid], by_id[slots[qid]["template"]]
        evpos = {e["position"]: k for k, e in enumerate(sl["evidence"])}
        used = set(tq["haystack_session_ids"])
        ids, sess, dates = [], [], []
        for i, (sid, s, dd) in enumerate(zip(tq["haystack_session_ids"], tq["haystack_sessions"], tq["haystack_dates"])):
            if i in evpos:                                 # an evidence position of the template: the item's own session
                e = it["evidence_sessions"][evpos[i]]
                ids.append(f"{qid}_e{evpos[i] + 1}")
                sess.append([{k: t[k] for k in ("role", "content", "has_answer") if k in t} for t in e["turns"]])
                dates.append(fmt_date(parse_date(e["date"])))
                continue
            n = sum(len(t["content"]) for t in s)          # a filler of about the template filler's size, never one of the template's
            j = bisect.bisect_left(sizes, n)
            for k in range(200):
                c = size[min(len(size) - 1, max(0, j + rng.randint(-40, 40)))][1]
                if c not in used:
                    break
            used.add(c)
            ids.append(c)
            sess.append(pool[c])
            dates.append(dd)
        out.append(dict(question_id=qid, question_type=sl["question_type"], question=it["question"], answer=it["answer"],
                        question_date=sl["question_date"], haystack_dates=dates, haystack_session_ids=ids, haystack_sessions=sess,
                        answer_session_ids=[f"{qid}_e{k + 1}" for k in range(len(sl["evidence"]))]))
    json.dump(out, open(out_path, "w"))
    print(f"{len(out)} items -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dir", help="the item folder (data/tuning/lme_syn_v1)")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=20261103)
    p.add_argument("--accepted", default="", help="a file of question ids to include (default: DIR/accepted.txt)")
    a = p.parse_args()
    assemble(a.dir, a.out, a.seed, a.accepted or None)
