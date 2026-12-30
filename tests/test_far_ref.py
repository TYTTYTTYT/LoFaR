"""The pinned runtime against a dense float32 reference of its definition, with the far field on its slow bands (default), with
every band kept (`far_full`) and with nothing pinned (`far_true`: sinks at the true distance,
far content keys on their slow planes at the true distance).  The reference is the plain forward of lofar/heads/model.py with the
attention of every layer computed from the definition:
  keys within L_c of the query        exact RoPE
  sink keys beyond L_c                fast planes at the true distance, slow planes at the distance L_c
  other keys beyond L_c               slow planes at L_c; fast planes dropped (default) or at the true distance (far_full);
                                      their logits pivoted at the sink reference: lam s + (1 - lam) (b - delta sqrt(d))
one softmax over all of them.  Compared: the logits of the last position.
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_far_ref.py --model llama3-8b-instruct --Lc 1024 --cf 32 --c 1 --delta 2 --T 12000"""
import argparse, math

import torch
from transformers import AutoTokenizer

from lofar.engine.bound import Bound
from lofar.engine.engine import Engine
from lofar.engine.pin import PinRun
from lofar.eval.benchmarks import perplexity as pp
from lofar.heads.model import HeadModel
from lofar.methods import build
from lofar.methods.options import resolve
from lofar.model.spec import snapshot

BF = torch.bfloat16
NOISE = 1.5


class Ref:
    def __init__(self, hm, L, cf, ns, c, delta, L0, full, true=False, chunk=4000):
        self.hm, self.L, self.cf, self.ns, self.c, self.delta, self.L0, self.full, self.true, self.chunk = hm, L, cf, ns, c, delta, L0, full, true, chunk

    def __call__(self, li, q, k, v):
        hm, L, ns = self.hm, self.L, self.ns
        H, Hk, T, d = q.shape[1], k.shape[1], q.shape[2], q.shape[3]
        P, G, dev = d // 2, q.shape[1] // k.shape[1], q.device
        pos = torch.arange(T, device=dev, dtype=torch.float32)
        ang = pos[:, None] * hm.inv[None].float()                              # (T, P)
        fast = (torch.arange(P, device=dev) < self.cf)[None, None]             # planes at the true position
        zq = torch.complex(q[0, :, :, :P].float(), q[0, :, :, P:].float())     # (H, T, P), rotated to the true position
        zk = torch.complex(k[0, :, :, :P].float(), k[0, :, :, P:].float())
        zq_far = torch.where(fast, zq, zq * torch.polar(torch.ones_like(ang), -ang + hm.inv[None].float() * L)[None])   # slow planes at L
        zk_far = torch.where(fast, zk, zk * torch.polar(torch.ones_like(ang), -ang)[None])                            # slow planes un-rotated
        real = lambda z: torch.cat([z.real, z.imag], -1)
        Qn, Kn = real(zq), real(zk)
        Qf, Kf = real(zq_far), real(zk_far)
        Qd = real(torch.where(fast, torch.zeros_like(zq_far), zq_far))         # fast planes dropped
        Qt = real(torch.where(fast, torch.zeros_like(zq), zq))                 # far_true: slow planes at the true position, fast planes dropped
        lam_all = (1 + self.c * ((pos.clamp(min=2).log() / math.log(self.L0)).clamp(min=1.0) - 1))
        out = torch.empty(1, H, T, d, device=dev, dtype=BF)
        n = torch.arange(T, device=dev)
        for g in range(Hk):
            hs = slice(g * G, (g + 1) * G)
            vg = v[0, g].float()
            for r0 in range(0, T, self.chunk):
                r1 = min(T, r0 + self.chunk)
                m = torch.arange(r0, r1, device=dev)
                dist = m[:, None] - n[None]                                    # (rows, T)
                near = (dist >= 0) & (dist <= L)
                far = dist > L
                sink = far & (n[None] < ns)
                cont = far & (n[None] >= ns)
                S = torch.matmul(Qn[hs, r0:r1], Kn[g].T)                       # (G, rows, T) raw scores, exact RoPE
                Sf = S if self.true else torch.matmul(Qf[hs, r0:r1], Kf[g].T)       # far_true: the sinks are plain keys
                Sc = Sf if self.full else torch.matmul(Qt[hs, r0:r1], Kn[g].T) if self.true else torch.matmul(Qd[hs, r0:r1], Kf[g].T)
                b = torch.where(sink[None], Sf, torch.full_like(Sf, -1e30)).amax(-1, keepdim=True)   # sink reference per (head, row)
                lam = lam_all[r0:r1][None, :, None]
                Sc = lam * Sc + (1 - lam) * (b - self.delta / hm.scale)
                logit = torch.where(near[None], S, torch.where(sink[None], Sf, torch.where(cont[None], Sc, torch.full_like(S, -1e30)))) * hm.scale
                logit = torch.where((dist >= 0)[None], logit, torch.full_like(logit, float("-inf")))
                out[0, hs, r0:r1] = torch.matmul(torch.softmax(logit, -1), vg).to(BF)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3-8b-instruct"); ap.add_argument("--Lc", type=int, default=1024); ap.add_argument("--cf", type=int, default=32)
    ap.add_argument("--c", type=float, default=1.0); ap.add_argument("--delta", type=float, default=2.0); ap.add_argument("--T", type=int, default=12000)
    ap.add_argument("--modes", default="default,full,true")
    ap.add_argument("--arena", type=float, default=40.0)
    a = ap.parse_args()
    eng = Engine(a.model, arena_gb=a.arena)                   # the rest of the GPU is for the reference model and its dense scores
    tok = AutoTokenizer.from_pretrained(snapshot(eng.entry.repo))
    ids = pp.stream_ids(tok, a.T, 0, n_books=1, books=pp.HELDOUT16)[:a.T]
    hm = HeadModel(a.model)
    L0 = eng.entry.train
    bad = 0
    with torch.no_grad():
        plain = hm.logits(hm.forward(ids)[-1:]).float()[0]
        for mode in a.modes.split(","):
            full, true = mode == "full", mode == "true"
            recipe = dict(L_c=a.Lc, cf=a.cf, logn_c=a.c, pivot_delta=a.delta, sink_delta=None, sink_ref="sink", sink_ref_k=5.0, row_adapt=None,
                          pivot_sel=None, pivot_ref="same", far_full=full, far_true=true)
            m = build("lofar", eng, resolve("lofar", eng, dict(recipe=recipe)))
            eng.arena.release(0)
            z = PinRun(eng, Bound(eng, m), a.T + 16).prefill(ids, 0).float().reshape(-1)
            ref = hm.logits(hm.forward(ids, attend=Ref(hm, a.Lc, a.cf, m.ns, a.c, a.delta, L0, full, true))[-1:]).float()[0]
            dmax = float((z - ref).abs().max())
            gap = float(ref.max() - ref[z.argmax()])
            kl = float((torch.softmax(ref, -1) * (torch.log_softmax(ref, -1) - torch.log_softmax(z, -1))).sum())
            away = float((ref - plain).abs().max())
            ok = gap < NOISE and kl < 0.05
            bad += not ok
            print(f"{a.model} {m.tag()} T={a.T}: engine against the reference: max |d logit| {dmax:.3f}, top token of the engine {gap:.3f} below the "
                  f"reference's top, KL {kl:.4f}; the reference differs from plain RoPE by up to {away:.2f}  {'OK' if ok else 'MISMATCH'}", flush=True)
    assert bad == 0
    print("the pinned runtime agrees with the dense reference", flush=True)


if __name__ == "__main__":
    main()
