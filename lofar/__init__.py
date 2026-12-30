"""lofar: long-context inference engine for RoPE models and the evaluation harness around it.

Layers, lower ones never import upper ones:
  kernels     CUDA kernels and their Python bindings
  model       architecture description and weights
  methods     position schemes: native, YaRN, NTK, ReRoPE, Self-Extend, DPE, DCA, Jet-Long, LoFaR
  engine      KV arena, prefill, decode, batching
  eval        benchmarks, data pipeline, GPU runners, reports, suites
See docs/DESIGN.md.
"""
