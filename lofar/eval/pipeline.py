"""plan -> tokenize -> GPU -> score -> write, each stage on its own so that the GPU never waits for the CPU work.

    plan      items of a benchmark, minus what the results file holds, minus what native rows settle for this method
    tokenize  process pool of CPU workers, at run time; token ids are never stored
    GPU       one process per GPU, see runner.py
    score     process pool: decode, extract, score (HumanEval runs its sandbox here)
    write     the main process appends rows to the results file; a crash loses nothing but the items in flight
"""
import concurrent.futures as cf
import json
import os
import queue
import threading
import time

import numpy as np



_bench = None
_tok = None


def _init(make, repo):
    global _bench, _tok
    from transformers import AutoTokenizer
    _bench = make()
    _tok = AutoTokenizer.from_pretrained(__import__('lofar.model.spec', fromlist=['snapshot']).snapshot(repo))


def _encode(item):
    return item["id"], np.asarray(_bench.encode(item, _tok), dtype=np.int32), _bench.gen(item, _tok)


def _score(job):
    item, tokens, info, logits = job
    if logits is not None:
        text = _bench.choose(item, logits, _tok)
    else:
        text = _tok.decode(tokens, skip_special_tokens=True)
    return _bench.score(item, text, info)


def tokenize(make, bench, items, repo, workers=16):
    """{id: (ids, Gen)} for the items, tokenized now by a pool of CPU workers (nothing is stored on disk)."""
    done = {}
    if items:
        t0 = time.time()
        with cf.ProcessPoolExecutor(workers, initializer=_init, initargs=(make, repo)) as ex:
            for i, ids, gen in ex.map(_encode, items, chunksize=max(1, len(items) // (8 * workers))):
                done[i] = (ids, gen)
        print(f"[tokenize] {bench.name}: {len(items)} items in {time.time() - t0:.1f}s", flush=True)
    return done


class Writer:
    """Scores finished items in a process pool and appends rows from one thread; a row's file comes from the benchmark."""

    def __init__(self, make, repo, route, workers=8):
        self.route = route                                   # row -> path
        self.ex = cf.ProcessPoolExecutor(workers, initializer=_init, initargs=(make, repo))
        self.q = queue.Queue()
        self.n = 0
        self.failed = []
        self.fh = {}
        self.t = threading.Thread(target=self._drain, daemon=True)
        self.t.start()

    def put(self, item, tokens, info, logits=None):
        self.q.put(self.ex.submit(_score, (item, tokens, info, logits)))

    def add_rows(self, rows):
        for r in rows:
            p = self.route(r)
            if p not in self.fh:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                cut = False
                if os.path.exists(p) and os.path.getsize(p):       # a killed run may have left half a line: it must not swallow the next row
                    with open(p, "rb") as f:
                        f.seek(-1, os.SEEK_END)
                        cut = f.read(1) != b"\n"
                self.fh[p] = open(p, "a", encoding="utf-8")
                if cut:
                    self.fh[p].write("\n")
            self.fh[p].write(json.dumps(r, ensure_ascii=False) + "\n")
            self.fh[p].flush()

    def _drain(self):
        while True:
            fut = self.q.get()
            if fut is None:
                return
            try:
                self.add_rows([fut.result()])
                self.n += 1
            except Exception as e:                        # one item's scorer must not cost the run: report it, the item stays to do
                self.failed.append(repr(e)[:200])
                print(f"[write] scoring failed: {self.failed[-1]}", flush=True)

    def close(self):
        self.q.put(None)
        self.t.join()
        self.ex.shutdown()
        for f in self.fh.values():
            f.close()
