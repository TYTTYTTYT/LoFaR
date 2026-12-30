"""The needle experiment of lofar/heads/needle.py with finer regions: where the attention of the query that predicts the key's first
digit sits, with the needle and with its tokens replaced by filler, split into
  first        the first token of the prompt
  instruction  the rest of the task instruction
  sink_rest    the remaining keys among the first 128 (filler)
  needle       the needle's span (filler in the control)
  question     the question and the teacher-forced answer tokens before the first digit
  recent       the other keys among the last 128 (filler)
  rest         everything else (filler)
(the paper's regions are first + instruction + sink_rest = "sinks", question + recent = "question").
  CUDA_VISIBLE_DEVICES=N python tools/needle_fine.py --model qwen3-8b [--out FILE]
Output: $LOFAR_OUT/stream_static/needle_fine_<model>.npz unless --out is given (mass[condition, depth, key, region, layer, head],
condition 0 = with the needle; regions; depths)."""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lofar.paths import OUTPUTS  # noqa: E402

REGIONS = ("first", "instruction", "sink_rest", "needle", "question", "recent", "rest")


def main():
    from transformers import AutoTokenizer
    from lofar.eval.benchmarks import passkey as pk
    from lofar.heads import needle as nd
    from lofar.heads.model import HeadModel
    from lofar.model.spec import snapshot
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None, help="default: $LOFAR_OUT/stream_static/needle_fine_<model>.npz")
    ap.add_argument("--T", type=int, default=32768); ap.add_argument("--n", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out = a.out or os.path.join(OUTPUTS, "stream_static", f"needle_fine_{a.model}.npz")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    hm = HeadModel(a.model)
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    n_i = (1 if tok.bos_token_id is not None else 0) + len(tok(pk.INSTR, add_special_tokens=False)["input_ids"])
    n_q = len(tok(" What is the pass key? The pass key is", add_special_tokens=False)["input_ids"])
    Ds, keys = nd.depths(a.T), pk.keys(a.seed, a.n)
    mass = np.zeros((2, len(Ds), a.n, len(REGIONS), hm.a.layers, hm.a.H), np.float32)
    t0, ok = time.time(), [0, 0]
    with torch.no_grad():
        for di, D in enumerate(Ds):
            for i, key in enumerate(keys):
                with_n, none, span, digit = nd.prompts(tok, a.T, D, key, a.seed, i)
                T = len(with_n)
                ans = tok(f" {key}", add_special_tokens=False)["input_ids"]
                jj = next(n for n, t in enumerate(ans) if any(c.isdigit() for c in tok.decode([t])))
                qs = T - jj - n_q                                           # the question starts here; the forced answer tokens follow it
                assert 128 <= span[0] and span[1] <= T - 128 and n_i < 128
                spans = [(0, 1), (1, n_i), (n_i, 128), span, (qs, T), (T - 128, qs)]
                for ci, ids in enumerate((with_n, none)):
                    acc = nd.RowAttend(hm, spans)
                    h = hm.forward(ids, attend=acc)
                    m = acc.mass                                             # (layers, H, 6)
                    rest = (1 - m.sum(-1)).clamp_min(0)
                    mass[ci, di, i] = torch.cat([m, rest[..., None]], -1).permute(2, 0, 1).cpu().numpy()
                    ok[ci] += int(hm.logits(h[-1:]).float()[0].argmax() == digit)
            print(f"[needle_fine] {a.model} D {D}: first digit right so far {ok[0]} with the needle, {ok[1]} without; {time.time() - t0:.0f}s", flush=True)
    np.savez(a.out, mass=mass, regions=np.array(REGIONS), depths=np.array(Ds), n_instruction=n_i, n_question=n_q)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
