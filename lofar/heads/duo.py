"""DuoAttention retrieval-head identification (Xiao et al., ICLR 2025; github.com/mit-han-lab/duo-attention at fe93c31) ported to
HeadModel, one GPU, any dense model of the engine (the official code patches Llama and Mistral only).

What the official training computes (duo_attn/train.py, patch/llama.py: llama_duo_attention_forward_two_way), and so this port:
  * a gate alpha per layer and key-value head, bfloat16, initialised to 1, clamped to [0, 1] in place before every step;
  * two passes through the frozen model in lockstep: the teacher with full causal attention (no gradients), the student whose head
    output is (1 - alpha) * streaming(q_s, k_s, v_s) + alpha * full_teacher, the teacher's full-attention output of that layer (the
    official two-way forward mixes in the teacher's, not a full attention of the student's own q, k, v), so only the streaming branch
    is differentiated;
  * streaming attention: Block-Sparse-Attention's streaming mode, the training default (128-token blocks; sink 128 and recent 256
    tokens = 1 sink block and 2 local blocks); --streaming token gives the official sdpa variant;
  * loss = mean over label positions of mean over hidden dims of (teacher - student)^2 of the final-normed last hidden states
    + reg_weight * mean |alpha|;
  * AdamW (weight decay 0), lr 0.02, warmup and decay over num_steps // 5 with a floor of 0.1, 2000 steps of batch 1, the data of
    duo_data.MultiPasskey (context 1000-32000 as all released 32k patterns; Llama-3.1-8B-Instruct's release used 1000-128000);
  * gates saved every 50 steps as full_attention_heads.tsv (layers x key-value heads, tab-separated, the official format).
Efficiency: layer-level activation checkpointing of the student (saved per layer: its input and the teacher's attention output),
frozen weights (no weight gradients), FlexAttention block-sparse streaming (3 key blocks per query block), the teacher under no_grad.

Heads are binarised as in duo_attn/utils.py sparsify_attention_heads: the `sparsity` quantile of the gates is the threshold, ties broken
by uniform noise below 1e-6; heads below it are streaming heads."""
import json
import os
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from lofar.heads.model import BF, HeadModel
from lofar.paths import DATA, OUTPUTS

PROTOCOL = dict(lr=0.02, reg_weight=0.05, num_steps=2000, sink_size=128, recent_size=256, context_length_min=1000,
                context_length_max=32000, context_lengths_num_intervals=50, depth_ratio_num_intervals=1000, min_depth_ratio=0.05,
                max_depth_ratio=0.95, num_passkeys=10, initial_value=1.0, streaming="block", save_steps=50, seed=42)
RELEASED_CONTEXT_MAX = {"llama3.1-8b-instruct": 128000}      # the official release for this model (attn_patterns/Meta-Llama-3.1-8B-Instruct)


def out_dir(model, root=OUTPUTS, tag="duo"):
    return os.path.join(root, "heads", model, tag)


class Duo:
    def __init__(self, hm, sink_size=128, recent_size=256, initial_value=1.0, streaming="block", per_query=False):
        """per_query: one gate per query head instead of the official one per key-value head (a head-level analysis; with grouped
        queries the official gate ties the query heads of a key-value head, which is what saves the cache)."""
        self.hm, a = hm, hm.a
        self.per_query = bool(per_query)
        self.gates = torch.nn.Parameter(torch.full((a.layers, a.H if per_query else a.Hk), float(initial_value), device=hm.device, dtype=BF))
        self.groups = 1 if per_query else a.H // a.Hk
        if streaming == "block":
            self.kind, self.args = "block_streaming", ((sink_size + 127) // 128, (recent_size + 127) // 128)
        else:
            self.kind, self.args = "streaming", (sink_size, recent_size)

    def gate(self, li):
        """(1, H, 1, 1): the layer's key-value-head gates repeated over each query group."""
        return self.gates[li].clamp(0, 1).repeat_interleave(self.groups).view(1, -1, 1, 1)

    def student_layer(self, li, x, full_out):
        hm = self.hm
        q, k, v = hm.project(li, x)
        g = self.gate(li)
        return hm.finish(li, x, (1 - g) * hm.attention(q, k, v, self.kind, *self.args) + g * full_out)

    def hidden(self, ids, mask):
        """(teacher, student) final-normed hidden states at the positions of `mask`, float32."""
        hm = self.hm
        with torch.no_grad():
            xt = hm.embed(ids)
        xs = xt
        for li in range(hm.a.layers):
            with torch.no_grad():
                q, k, v = hm.project(li, xt)
                full = hm.attention(q, k, v)
                xt = hm.finish(li, xt, full)
            xs = checkpoint(self.student_layer, li, xs, full, use_reentrant=False)
        with torch.no_grad():
            ht = hm.final_norm(xt[mask]).float()
        return ht, hm.final_norm(xs[mask]).float()

    def losses(self, ids, labels):
        mask = torch.as_tensor(labels, device=self.hm.device) != -100
        ht, hs = self.hidden(ids, mask)
        distill = (ht - hs).pow(2).mean(-1).sum() / mask.sum()
        reg = self.gates.float().abs().mean()
        return distill, reg


def sparsify(gates, sparsity=0.5, seed=0):
    """Official binarisation: 1 = full-attention (retrieval) head, 0 = streaming head."""
    g = np.asarray(gates, dtype=float) + np.random.default_rng(seed).uniform(0, 1e-6, np.shape(gates))
    threshold = 2 if sparsity >= 1 else -1 if sparsity <= 0 else np.quantile(g, sparsity)
    return (g >= threshold).astype(int)


def lr_lambda(num_steps):
    w = num_steps // 5
    return lambda step: min(1, max((step + 1) / w, 0.1), max((num_steps - step) / w, 0.1))


def train(model, out=None, device="cuda", log=print, **overrides):
    """Train the gates of `model` (a registry name) and write out/full_attention_heads.tsv, out/config.json, out/log.jsonl; resumes
    from out/state.pt.  Returns the gates (layers, key-value heads; query heads with per_query=True) as a numpy array."""
    from transformers import AutoTokenizer

    from lofar.heads.duo_data import MultiPasskey
    from lofar.model.spec import snapshot
    cfg = dict(PROTOCOL, **overrides)
    out = out or out_dir(model)
    os.makedirs(out, exist_ok=True)
    hm = HeadModel(model, device)
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    data = MultiPasskey(tok, **{k: cfg[k] for k in ("context_length_min", "context_length_max", "context_lengths_num_intervals",
                                                     "depth_ratio_num_intervals", "min_depth_ratio", "max_depth_ratio",
                                                     "num_passkeys", "seed")})
    duo = Duo(hm, cfg["sink_size"], cfg["recent_size"], cfg["initial_value"], cfg["streaming"], per_query=cfg.get("per_query", False))
    opt = torch.optim.AdamW([duo.gates], lr=cfg["lr"], weight_decay=0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg["num_steps"]))
    state_path, start = os.path.join(out, "state.pt"), 0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=device)
        assert st["config"] == cfg, f"{state_path}: made with another configuration"
        with torch.no_grad():
            duo.gates.copy_(st["gates"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        start = st["step"]
        log(f"[duo] resume at step {start}")
    json.dump(dict(cfg, model=model, repo=hm.entry.repo, port="lofar/heads/duo.py"), open(os.path.join(out, "config.json"), "w"),
              indent=1)
    logf = open(os.path.join(out, "log.jsonl"), "a")
    t0 = time.time()
    for step, sample in enumerate(data.batches(cfg["num_steps"])):
        if step < start:                       # the sample stream is replayed so a resumed run sees the same data
            continue
        with torch.no_grad():
            duo.gates.clamp_(0, 1)
        t1 = time.time()
        distill, reg = duo.losses(sample["input_ids"], sample["labels"])
        (distill + cfg["reg_weight"] * reg).backward()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        rec = dict(step=step + 1, T=len(sample["input_ids"]), distill=round(distill.item(), 6), reg=round(reg.item(), 6),
                   lr=opt.param_groups[0]["lr"], s=round(time.time() - t1, 2), mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        if (step + 1) % 10 == 0 or step == start:
            log(f"[duo] {model} step {step + 1}/{cfg['num_steps']} T {rec['T']} distill {rec['distill']:.4f} reg {rec['reg']:.4f} "
                f"{rec['s']}s/step peak {rec['mem_gb']} GB, {time.time() - t0:.0f}s")
        if (step + 1) % cfg["save_steps"] == 0 or step + 1 == cfg["num_steps"]:
            save(duo, out)
            torch.save(dict(gates=duo.gates.detach(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), step=step + 1,
                            config=cfg), state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
    with torch.no_grad():
        duo.gates.clamp_(0, 1)
    return save(duo, out)


def save(duo, out):
    g = duo.gates.detach().float().clamp(0, 1).cpu().numpy()
    np.savetxt(os.path.join(out, "full_attention_heads.tsv.tmp"), g, delimiter="\t")
    os.replace(os.path.join(out, "full_attention_heads.tsv.tmp"), os.path.join(out, "full_attention_heads.tsv"))
    return g


def load(path):
    """Gates (layers, heads) from a full_attention_heads.tsv (a trained one or an official release), clipped to [0, 1] as the official
    loader does; `path` may be the folder."""
    if os.path.isdir(path):
        path = os.path.join(path, "full_attention_heads.tsv")
    return np.clip(np.loadtxt(path, dtype=float, delimiter="\t"), 0, 1)


def check_release(model, root=OUTPUTS, duo_tag="duo", sparsity=0.5):
    """The trained gates of `duo_tag` against DuoAttention's released pattern of the same model ($LOFAR_DATA/heads/duo_released):
    Spearman's rho and the agreement of the binarised heads."""
    from scipy import stats as st
    ours = load(out_dir(model, root, duo_tag))
    rel = load(f"{DATA}/heads/duo_released/{model}")
    a, b = sparsify(ours, sparsity).astype(bool), sparsify(rel, sparsity).astype(bool)
    return dict(model=model, spearman=float(st.spearmanr(ours.ravel(), rel.ravel())[0]), agree=float((a == b).mean()),
                retrieval_overlap=int((a & b).sum()), retrieval=int(b.sum()),
                chance_agree=float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())))
