"""The benchmarks, one module per family; make(name, **options) builds one.  Importing this package or a family module needs neither
torch nor a GPU.  Every class takes model= (default qwen3-8b); the options:

  mmlu, gsm8k, math500, humaneval, mmlu_pro (per_category=100)                        short.py
  ruler (length, tasks, n, chat, max_new, stop_blank, data)                           ruler.py
  lme (n, max_new)                                                                    lme.py, also judge(run_dir)
  lbv2 (think, think_budget, lb_prompt, order_budget, trunc, presence_penalty, ...)   longbench.py
  lbv1 (tasks, trunc, per_task)                                                       longbench.py
  ib (tasks, think, think_budget, trunc, per_task, presence_penalty, ...)             infinitebench.py
  niah4 (hint, think, think_budget)                                                   niah4.py

passkey.py and perplexity.py are plain functions (not generation tasks), so they are not in the registry."""
import importlib

BENCHMARKS = {"mmlu": ("short", "Mmlu"), "mmlu_pro": ("short", "MmluPro"), "gsm8k": ("short", "Gsm8k"), "math500": ("short", "Math500"),
              "humaneval": ("short", "HumanEval"), "ruler": ("ruler", "Ruler"), "lme": ("lme", "LongMemEval"), "lbv1": ("longbench", "LongBenchV1"),
              "lbv2": ("longbench", "LongBenchV2"), "ib": ("infinitebench", "InfiniteBench"), "niah4": ("niah4", "Niah4")}


RAW = ("lme", "lbv1", "lbv2", "ib", "niah4")          # benchmarks with a base-model (plain prompt) variant, see the registry's raw flag


def make(name, **options):
    if name not in BENCHMARKS:
        raise KeyError(f"unknown benchmark {name!r}; known: {sorted(BENCHMARKS)}")
    module, cls = BENCHMARKS[name]
    if name in RAW and "model" in options and "raw" not in options:
        from lofar.model.registry import entry
        if entry(options["model"]).raw:             # a base model runs the base-model protocol by default
            options = {**options, "raw": True}
    return getattr(importlib.import_module(f"lofar.eval.benchmarks.{module}"), cls)(**options)
