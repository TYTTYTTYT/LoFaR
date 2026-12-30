"""Passkey retrieval beyond the training context, data and scoring side.  Not a generation task, so plain functions; the
teacher-forced forward comes with the engine.

Prompt = [BOS] instruction + filler ... needle ... filler + question, answer appended:
  instruction  "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it.
                I will quiz you about the important information there."
  filler       "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again." (repeated)
  needle       "The pass key is 71432. Remember it. 71432 is the pass key."
  question     "What is the pass key? The pass key is"   answer " 71432"
L = prompt tokens, D = tokens from the end of the needle to the end of the prompt, so "question beyond the window, needle nearby"
(L > train, D < train) is separated from "needle beyond the window" (D > train).  Scoring by teacher forcing: correct iff every
answer token is the argmax (== greedy exact match); answer NLL recorded as well.

One run:     for i, key in enumerate(keys(seed, n)):  ids, ans = sample(tok, L, D, key, seed, i)  ...  ok, nll = score_logits(logits, ans)
             res["samples"].append({"key": key, "ok": ok, "nll": nll, "sec": seconds}), json.dump(res, open(path, "w"), indent=1)
Sweep:       for L, n in sweep_lengths(train), three depths(L), stop after the first length with fewer than half correct (stop_sweep).
Files:       <root>/<rope folder>/long/<model>_<tag>_L<L>_D<D>.json, {"L", "D", "samples": [...]}, resumable by len(samples)."""
import glob
import json
import os

import numpy as np

from lofar.eval.benchmarks.common import OUTPUTS, rope_dir

INSTR = ("There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. "
         "I will quiz you about the important information there.")
FILLER = " The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
PK_NEED = {1048576: 9, 2097152: 6, 4194304: 3}       # samples for a complete cell at the top lengths


def build(tok, L, D, key, rng):
    """Token ids of the prompt (length L) with the needle ending D tokens before the prompt end, and the answer ids."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    instr = tok(INSTR, add_special_tokens=False)["input_ids"]
    fill = tok(FILLER, add_special_tokens=False)["input_ids"]
    needle = tok(f" The pass key is {key}. Remember it. {key} is the pass key.", add_special_tokens=False)["input_ids"]
    quest = tok(" What is the pass key? The pass key is", add_special_tokens=False)["input_ids"]
    ans = tok(f" {key}", add_special_tokens=False)["input_ids"]
    n_after = D - len(quest)
    n_before = L - len(bos) - len(instr) - len(needle) - len(quest) - n_after
    if n_after < 0 or n_before < 0:
        return None, None
    stream = fill * ((L // len(fill)) + 3)
    s0 = int(rng.integers(0, len(fill)))
    before = stream[s0:s0 + n_before]
    s1 = int(rng.integers(0, len(fill)))
    after = stream[s1:s1 + n_after]
    ids = bos + instr + before + needle + after + quest
    assert len(ids) == L, (len(ids), L)
    return ids, ans


def keys(seed, n):
    """The n keys of a cell: the same for every (L, D)."""
    rng = np.random.default_rng(seed)
    return [int(rng.integers(10000, 100000)) for _ in range(n)]


def sample(tok, L, D, key, seed, i):
    """(ids, ans) of sample i of a cell."""
    return build(tok, L, D, key, np.random.default_rng(seed * 1000 + i))


def sweep_lengths(train, top=None):
    """(L, samples per depth): doubling lengths from 2 x W, 3 samples per depth at every length.  LOFAR_SWEEP_TOP caps the
    longest length for a run; a later run without the cap continues from the cells written."""
    top = top or int(os.environ.get("LOFAR_SWEEP_TOP", 4194304))
    L = 2 * train
    while L <= top:
        yield L, 3                         # every length
        L *= 2


def depths(L):
    """Needle 1024 before the end, in the middle, 4096 after the start."""
    return (1024, L // 2, L - 4096)


def stop_sweep(ok, tot):
    return 2 * ok < tot


def score_logits(logits, ans):
    """(ok, answer NLL) from the logits at the answer positions, shape (len(ans), vocab)."""
    z = np.asarray(logits, dtype=np.float64)
    tgt = np.asarray(ans)
    ok = bool((z.argmax(-1) == tgt).all())
    top = z.max(-1, keepdims=True)
    logp = z - top - np.log(np.exp(z - top).sum(-1, keepdims=True))
    return ok, float(-logp[np.arange(len(tgt)), tgt].sum())


def out_dir(model, root=OUTPUTS):
    return rope_dir(root, model)


def result_path(out, model, tag, L, D):
    return f"{out}/{model}_{tag}_L{L}_D{D}.json"


def read_result(path, L, D):
    return json.load(open(path)) if os.path.exists(path) else {"L": L, "D": D, "samples": []}


def cell_summary(res):
    """acc, mean answer NLL, samples of one (L, D) file."""
    s = res["samples"]
    return {"acc": float(np.mean([x["ok"] for x in s])), "nll": float(np.mean([x["nll"] for x in s])), "n": len(s)}


def summary(out, model, tag):
    """{L: (ok, n)} over all depths found."""
    c = {}
    for f in glob.glob(f"{out}/{model}_{tag}_L*_D*.json"):
        L = int(f.split("_L")[1].split("_")[0])
        s = json.load(open(f))["samples"]
        a = c.setdefault(L, [0, 0])
        a[0] += sum(x["ok"] for x in s)
        a[1] += len(s)
    return {k: tuple(v) for k, v in sorted(c.items())}


def multiplier(cells, L0):
    """Largest extension factor (length / L0) up to which at least 85% of the samples pass at every tested length, from summary():
    (factor, tested_max_factor), factor None when the first length fails.  Nominal doubling lengths only."""
    best = None
    d = {L: v for L, v in cells.items() if L >= 2 * L0 and L % L0 == 0}
    seq = sorted(L for L, v in d.items() if v[1] >= PK_NEED.get(L, 9))
    for L in seq:
        if d[L][0] >= 0.85 * d[L][1]:
            best = L
        else:
            break
    return (None if best is None else best / L0, None if not seq else seq[-1] / L0)
