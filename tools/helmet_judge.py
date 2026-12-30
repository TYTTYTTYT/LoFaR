"""GPT-4o judge of HELMET's NarrativeQA (longqa) and summarisation (infbench_sum, multi_lexsum) outputs with the OFFICIAL scripts
third_party/HELMET/scripts/eval_gpt4_{longqa,summ}.py: their prompts, parsing, decoding settings (temperature 0.1, top_p 0.9, seed 42,
max tokens 2048 / 4096) and metrics are used as they are.  Three differences:
  - the judge is gpt-4o-2024-08-06 (--judge-model; the official scripts name gpt-4o-2024-05-13), the same judge for every method;
  - requests go one by one through HELMET's own threaded path of OpenAIModel.generate_batch (32 threads, same request body) instead of
    OpenAI's Batch API;
  - input files are found under <model dir>/<tag>/ with the run tag 'eval' (official: output/<model>/*_v1_*).
tiktoken (only used by OpenAIModel to truncate prompts, never by the judges) is stubbed when missing.
Each input gets <file>-gpt4eval_o.json next to it, like the official scripts; existing ones are skipped (delete one to redo it).
Items whose judge call failed five times get no score and drop out of the official average: the count is printed per file.

The key is read from $OPENAI_API_KEY (endpoint: $OPENAI_BASE_URL when set).  The summarisation judge reads its key points from
HELMET's data under $LOFAR_DATA/helmet (scripts/helmet_prep.sh).

    python tools/helmet_judge.py outputs/helmet/qwen3-8b [--only longqa|summ] [--judge-model NAME] [--dry]
"""
import argparse
import glob
import importlib.util
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELMET = os.environ.get("LOFAR_HELMET", os.path.join(ROOT, "third_party", "HELMET"))
sys.path.insert(0, ROOT)
from lofar.paths import DATA as _DATA  # noqa: E402

DATA = os.path.join(_DATA, "helmet")   # holds data/infbench, data/multi_lexsum keypoints


def judges(judge_model):
    if importlib.util.find_spec("tiktoken") is None:
        tk = types.ModuleType("tiktoken")
        tk.encoding_for_model = lambda name: None
        sys.modules["tiktoken"] = tk
    sys.path[:0] = [ROOT, HELMET, os.path.join(HELMET, "scripts")]
    import eval_gpt4_longqa as lq
    import eval_gpt4_summ as sm
    from model_utils import OpenAIModel

    from lofar.eval.benchmarks.lme import judge_client
    client, served = judge_client(judge_model)

    def model(**kw):
        m = OpenAIModel("gpt-4o-2024-05-13", temperature=0.1, **kw)   # exactly the official constructor calls
        m.model, m.model_name = client, served
        orig = m.generate_batch

        def generate_batch(inputs=None, prompt=None, **kwargs):
            kwargs.pop("batch_file", None)                            # threaded path instead of the Batch API
            return orig(inputs=inputs, prompt=prompt, **kwargs)
        m.generate_batch = generate_batch
        return m
    return lq, sm, model(), model(generation_max_length=4096)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", help="outputs/helmet/<model> (one tag dir per method)")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--only", choices=("longqa", "summ"), default=None)
    ap.add_argument("--dry", action="store_true", help="list the files that would be judged")
    ap.add_argument("--judge-model", default="gpt-4o-2024-08-06")
    a = ap.parse_args()
    md = os.path.abspath(a.model_dir)
    pats = []
    if a.only in (None, "longqa"):
        pats.append(("longqa", f"narrativeqa_*_{a.tag}_*.json"))
    if a.only in (None, "summ"):
        pats += [("summ", f"multi_lexsum_*_{a.tag}_*.json"), ("summ", f"infbench_sum_*_{a.tag}_*.json")]
    todo = []
    for kind, pat in pats:
        for p in sorted(glob.glob(os.path.join(md, "*", pat))):
            if p.endswith("-gpt4eval_o.json") or os.path.exists(p.replace(".json", "-gpt4eval_o.json")):
                continue
            todo.append((kind, p))
    print(f"[judge] {len(todo)} file(s) to judge under {md}", flush=True)
    for kind, p in todo:
        print(f"  {kind}: {os.path.relpath(p, md)}")
    if a.dry or not todo:
        return
    lq, sm, lq_model, sm_model = judges(a.judge_model)
    os.chdir(DATA)                                                    # eval_gpt4_summ reads data/... keypoints relative to the cwd
    for kind, p in todo:
        newp = p.replace(".json", "-gpt4eval_o.json")
        print(f"[judge] {kind} {os.path.relpath(p, md)}", flush=True)
        r = (lq.check_metrics(lq_model, p, newp) if kind == "longqa" else sm.check_metrics(sm_model, p, newp))
        missing = sum(1 for d in r["data"] if d.get("gpt-4-scores") is None)
        keys = [k for k in r["averaged_metrics"] if k.startswith("gpt-4")]
        print(f"[judge] done: {', '.join(f'{k} {r['averaged_metrics'][k]:.2f}' for k in keys)}; unscored items {missing}/{len(r['data'])}",
              flush=True)


if __name__ == "__main__":
    main()
