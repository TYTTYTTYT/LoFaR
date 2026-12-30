"""Paired bootstrap of the validation score difference between recipes on the whole validation set (or any rows they share).
score = (RULER mean over tasks of task means + LME mean) / 2; items are resampled within each RULER task and each LME question type.
    python tools/val_paired.py MODEL ROOT RULER_DATA TAG1 TAG2 [TAG3 ...]   [--lme-data FILE]   (every pair is compared)"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tune  # noqa: E402
from lofar.eval.benchmarks.lme import LME_SYN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("root")
ap.add_argument("rdata", help="the validation RULER folder (only for the record; rows are read from ROOT)")
ap.add_argument("tags", nargs="+")
ap.add_argument("--lme-data", default=LME_SYN)
ap.add_argument("--n-boot", type=int, default=4000)
a = ap.parse_args()
model, root, tags, D = a.model, a.root, a.tags, a.lme_data
qtype = {q["question_id"]: q["question_type"] for q in json.load(open(D))}
R = {t: tune.ruler_scores(root, model, t) for t in tags}
L = {t: tune.lme_scores(root, model, t, D) for t in tags}
rk = sorted(set.intersection(*[set(R[t]) for t in tags])); lk = sorted(set.intersection(*[set(L[t]) for t in tags]))
rg, lg = defaultdict(list), defaultdict(list)
for i in rk: rg[i.split("/")[0]].append(i)
for i in lk: lg[qtype[i]].append(i)
def score(t, rs, ls):
    r = sum(sum(R[t][i] for i in v) / len(v) for v in rs.values()) / len(rs)
    l = sum(L[t][i] for v in ls.values() for i in v) / sum(len(v) for v in ls.values())
    return 100 * (r + l) / 2, 100 * r, 100 * l
print(f"{model}: {len(rk)} RULER + {len(lk)} LME items common to all")
for t in tags: print(f"  {t:36s} score {score(t, rg, lg)[0]:5.1f}  RULER {score(t, rg, lg)[1]:5.1f}  LME {score(t, rg, lg)[2]:5.1f}")
rng = random.Random(0); B = a.n_boot
for a in range(len(tags)):
    for b in range(a + 1, len(tags)):
        ta, tb = tags[a], tags[b]
        d0 = score(ta, rg, lg)[0] - score(tb, rg, lg)[0]
        ds = []
        for _ in range(B):
            rs = {k: [rng.choice(v) for _ in v] for k, v in rg.items()}
            ls = {k: [rng.choice(v) for _ in v] for k, v in lg.items()}
            ds.append(score(ta, rs, ls)[0] - score(tb, rs, ls)[0])
        ds.sort(); p = 2 * min(sum(x <= 0 for x in ds), sum(x >= 0 for x in ds)) / B
        print(f"  {ta} - {tb}: {d0:+.2f}  95% CI [{ds[int(.025*B)]:+.2f}, {ds[int(.975*B)]:+.2f}]  p {min(p,1):.3f}")
