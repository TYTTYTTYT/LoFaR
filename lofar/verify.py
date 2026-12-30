"""First check of a new model: the engine against Hugging Face's own implementation of it, on real text.

    python -m lofar.cli verify --model NAME

A model whose weights do not fit one GPU runs spread over the visible GPUs, both here and in the reference (device_map "auto").

Compares teacher-forced logits and greedy generation, and the mean NLL.  bf16 noise moves single logits by a few tenths and flips near
ties; a wrong layer (norm placement, rounding, RoPE) moves the mean NLL by far more than the 0.002 allowed here."""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lofar.model.spec import snapshot
from lofar.engine.engine import Engine
from lofar.engine.generate import Generator
from lofar.eval.benchmarks import perplexity as pp
from lofar.methods import Plain
from lofar.model.registry import entry


def log_odds_gap(ref, z):
    v, i = ref.topk(2, -1)
    m_ref = v[..., 0] - v[..., 1]
    m_new = z.gather(-1, i[..., :1])[..., 0] - z.gather(-1, i[..., 1:2])[..., 0]
    return (m_ref - m_new).abs()


@torch.no_grad()
def verify(model, T=None, n=64):
    e = entry(model)
    tok = AutoTokenizer.from_pretrained(snapshot(e.repo))
    from lofar.model.registry import arch as _arch
    a_ = _arch(model)
    T = T or (min(e.train - 100, a_.sliding_window * 3 // 2) if a_.sliding else min(4000, e.train - 100))   # sliding: keys beyond W too
    ids = pp.stream_ids(tok, T, 0)
    from lofar.engine.capacity import gpus_needed
    from lofar.model.registry import arch
    k = gpus_needed(Plain(e.train, 1.0), arch(model), T + n)
    if k is None or k > torch.cuda.device_count():
        raise SystemExit(f"{model} needs {k or 'more than 8'} GPUs for {T} rows, {torch.cuda.device_count()} visible")
    devices = [f"cuda:{i}" for i in range(k)] if k > 1 else None
    extra = {"attn_implementation": "eager"} if arch(model).family == "gemma2" else {}   # Gemma 2: the soft-capped reference attention
    if k > 1:
        hf = AutoModelForCausalLM.from_pretrained(snapshot(e.repo), dtype=torch.bfloat16, device_map="auto", **extra).eval()
    else:                                         # one GPU: no device_map, which needs accelerate
        hf = AutoModelForCausalLM.from_pretrained(snapshot(e.repo), dtype=torch.bfloat16, **extra).to("cuda").eval()
    x = torch.tensor([ids], device=hf.device)
    z_hf = hf(x).logits[0].float()
    out_hf = hf.generate(x[:, :1000], max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)[0, 1000:].tolist()
    z_hf_cpu = z_hf.cpu()
    del hf, z_hf
    torch.cuda.empty_cache()
    eng = Engine(model, arena_gb=16, devices=devices)
    g = Generator(eng, Plain(e.train, eng.scaling), tok, ())
    z = g.forward(ids, keep_last=T).cpu()
    t = torch.tensor(ids[1:])
    nll = lambda v: float(torch.nn.functional.cross_entropy(v[:-1], t))
    d = log_odds_gap(z_hf_cpu, z)
    print(f"{model}: {eng.a.family}, {eng.a.norm_order}-norm, QK norm {eng.a.qk_norm}, {eng.a.H}/{eng.a.Hk} heads, {eng.a.layers} layers, training length {e.train}")
    print(f"teacher-forced: NLL {nll(z_hf_cpu):.4f} (HF) {nll(z):.4f} (engine); log-odds change median {d.median():.3f}, p99 {d.quantile(.99):.3f}, max {d.max():.3f}; "
          f"argmax agreement {(z.argmax(-1) == z_hf_cpu.argmax(-1)).float().mean():.4f}")
    gen, _ = g.generate_one(ids[:1000], n)
    same = next((i for i in range(min(len(gen), len(out_hf))) if gen[i] != out_hf[i]), min(len(gen), len(out_hf)))
    print(f"greedy: first {same} of {n} tokens as HF")
    ok = abs(nll(z_hf_cpu) - nll(z)) < 0.002 and d.quantile(.99) < 1.0
    print("verify: OK" if ok else "verify: FAILED, check the architecture description in model/spec.py")
    return ok
