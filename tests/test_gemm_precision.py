"""Numerical error of the bf16 matrix products at each batch size, against float64.  torch.mm on bf16 tensors goes through cuBLAS, whose
kernel depends on the number of rows.
  PYTHONPATH=. python tests/test_gemm_precision.py --model llama3-8b-instruct"""
import argparse
import numpy as np, torch
from lofar.model.weights import load_weights
from lofar.model.registry import entry
p = argparse.ArgumentParser(); p.add_argument("--model", default="llama3-8b-instruct"); a = p.parse_args()
w = load_weights(entry(a.model).repo)
L = w.layers[3]
torch.manual_seed(0)
for name, W in (("qkv", L.qkv), ("o", L.o), ("gate|up", L.gu), ("down", L.down), ("lm_head", w.lm_head)):
    D = W.shape[1]
    X = (torch.randn(256, D, device="cuda", dtype=torch.float32) * 1.0).to(torch.bfloat16)
    ref = X.double() @ W.double().t()
    line = f"{name:8s} {W.shape[0]:6d} x {D:5d} |"
    for M in (1, 2, 8, 16, 24, 31, 32, 48, 64, 96, 128, 256):
        z = torch.mm(X[:M], W.t()).double()
        e = (z - ref[:M]).abs()
        rms = (e.pow(2).mean().sqrt() / ref[:M].pow(2).mean().sqrt()).item()
        line += f" M{M}: {rms * 1e4:.2f}"
    print(line + "  (rms error / rms value, in 1e-4; rounding the exact product to bf16 alone gives about 8e-4 x 0.29 ~ 2.3)", flush=True)
