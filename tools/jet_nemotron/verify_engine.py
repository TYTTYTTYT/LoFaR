"""The engine's Jet-Nemotron against Hugging Face's released code, as lofar/verify.py does for the other models, in two processes:
the reference needs transformers 4.51.3 and the jet-ai fla fork (the released code does not run on transformers 5), the engine runs in
the main environment.

  PYTHONPATH=<dir>:. python tools/jet_nemotron/verify_engine.py ref        # HF with an all-ones mask -> outputs/jet_nemotron/ref.pt
  PYTHONPATH=. python tools/jet_nemotron/verify_engine.py engine           # the engine (Plain) against it
(<dir>: a folder that holds transformers 4.51.3 and the fla fork, e.g. installed with pip install --target <dir>)

The reference runs with an all-ones attention mask (without one the released code is wrong, see lofar/engine/jet.py) and attention
implementation SDPA; its sliding-window layers then compute the exact window.  3000 tokens: keys beyond the 2048-token window of the
sliding-window layers too.  Pass: |NLL difference| < 0.002 and p99 of the log-odds change < 1."""
import os
import sys

import torch

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, R)
MODEL, REPO = "jet-nemotron-4b", "jet-ai/Jet-Nemotron-4B"
OUT = f"{R}/outputs/jet_nemotron/ref.pt"
T, N = 3000, 64


@torch.no_grad()
def ref():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lofar.eval.benchmarks import perplexity as pp
    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
    ids = pp.stream_ids(tok, T, 0)
    m = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    x = torch.tensor([ids], device="cuda")
    z = m(x, attention_mask=torch.ones_like(x)).logits[0].float().cpu()
    x0 = x[:, :1000]
    gen = m.generate(x0, attention_mask=torch.ones_like(x0), max_new_tokens=N, do_sample=False, pad_token_id=tok.eos_token_id)[0, 1000:].tolist()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save(dict(ids=ids, z=z.to(torch.bfloat16), gen=gen), OUT)
    print(f"ref: {T} tokens, NLL {float(torch.nn.functional.cross_entropy(z[:-1], torch.tensor(ids[1:]))):.4f}, greedy {N} tokens -> {OUT}")


@torch.no_grad()
def engine():
    from transformers import AutoTokenizer
    from lofar.engine.engine import Engine
    from lofar.engine.generate import Generator
    from lofar.methods import Plain
    from lofar.model.registry import entry
    from lofar.model.spec import snapshot
    from lofar.verify import log_odds_gap
    r = torch.load(OUT, weights_only=False)
    ids, z_hf, gen_hf = r["ids"], r["z"].float(), r["gen"]
    e = entry(MODEL)
    tok = AutoTokenizer.from_pretrained(snapshot(e.repo))
    assert tok(tok.decode(ids[:200])).input_ids[:150] == ids[:150], "the tokenizer of this environment differs from the reference's"
    eng = Engine(MODEL, arena_gb=16)
    g = Generator(eng, Plain(e.train, eng.scaling), tok, ())
    z = g.forward(ids, keep_last=T).cpu().float()
    t = torch.tensor(ids[1:])
    nll = lambda v: float(torch.nn.functional.cross_entropy(v[:-1], t))
    d = log_odds_gap(z_hf, z)
    print(f"teacher-forced: NLL {nll(z_hf):.4f} (HF) {nll(z):.4f} (engine); log-odds change median {d.median():.3f}, p99 {d.quantile(.99):.3f}, "
          f"max {d.max():.3f}; argmax agreement {(z.argmax(-1) == z_hf.argmax(-1)).float().mean():.4f}")
    gen, _ = g.generate_one(ids[:1000], N)
    same = next((i for i in range(min(len(gen), len(gen_hf))) if gen[i] != gen_hf[i]), min(len(gen), len(gen_hf)))
    print(f"greedy: first {same} of {N} tokens as HF ({tok.decode(gen[:20])!r} / {tok.decode(gen_hf[:20])!r})")
    ok = abs(nll(z_hf) - nll(z)) < 0.002 and d.quantile(.99) < 1.0
    print("verify: OK" if ok else "verify: FAILED")


if __name__ == "__main__":
    {"ref": ref, "engine": engine}[sys.argv[1]]()
