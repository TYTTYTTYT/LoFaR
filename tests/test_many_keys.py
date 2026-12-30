"""FlashAttention's split heuristic near 2^31 bytes of keys per head: above 4.09M keys of head dimension 128 the byte count does not fit
a signed 32-bit sum (a negative sum fails the check num_splits >= 1).  One chunk of queries over 4.15M keys, the heuristic's split count
against one split.
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_many_keys.py"""
import torch

from lofar.kernels import attn

BF = torch.bfloat16
torch.manual_seed(0)
Sq, Sk, H, Hk, d = 22528, 4150000, 32, 8, 128
q = torch.randn(1, Sq, H, d, device="cuda").to(BF)
k = torch.randn(1, Sk, Hk, d, device="cuda").to(BF)
v = torch.randn(1, Sk, Hk, d, device="cuda").to(BF)
scale = d ** -0.5
o, lse = attn(q, k, v, scale)
o1, lse1 = attn(q, k, v, scale, splits=1)
gap_o, gap_l = (o.float() - o1.float()).abs().max().item(), (lse - lse1).abs().max().item()
print(f"{Sk} keys: max|o - o(1 split)| {gap_o:.4f}, max|lse - lse(1 split)| {gap_l:.5f}", flush=True)
assert gap_o < 0.05 and gap_l < 0.01
print("many keys pass", flush=True)
