"""Every external source of the project, pinned.  Benchmarks find their data through these names; `python -m lofar.data prepare`
downloads them (Hugging Face files into the Hugging Face cache, everything else into LOFAR_DATA)."""
from lofar.paths import hf_snapshot

# key: (repo, revision, files needed)
HF_DATASETS = {
    "longmemeval": ("xiaowu0162/longmemeval", "2ec2a557f339b6c0369619b1ed5793734cc87533", ["longmemeval_s"]),
    "longbench": ("THUDM/LongBench", "5e628be450b7e67fb7ae6e201bd6d8f7056f7672", ["data.zip"]),
    "longbench_v2": ("THUDM/LongBench-v2", "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9", ["data.json"]),
    "infinitebench": ("xinrongzhang2022/InfiniteBench", "90f0394333616266d9fe85824ceaf505093cbaa5", ["*.jsonl"]),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", ["all/test-*", "all/dev-*"]),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", ["data/*"]),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", ["main/test-*"]),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", ["test.jsonl"]),
    "humaneval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", ["openai_humaneval/*"]),
}
PG19 = ("emozilla/pg19", "c021754c8e01c5b1cc83a1f549c1f97fbbb756b8")    # streamed; only the books of the streams are kept

# model revisions: weights, configs and tokenizer files are read at these commits
MODEL_REVISIONS = {
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "meta-llama/Meta-Llama-3-8B-Instruct": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
    "allenai/OLMo-2-1124-7B-Instruct": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
    "google/gemma-2-9b-it": "11c9b309abf73637e4b6f9a3fa1e92e615547819",
    "google/gemma-2-2b-it": "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8",                 # tokenizer of the gemma2 RULER prompts
    "jet-ai/Jet-Nemotron-4B": "950eaee5ae588210ed2e49d9bc623231aa27fdea",
    "Qwen/Qwen3-30B-A3B": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
    "Qwen/Qwen3-235B-A22B": "8efa61729e24bd65b1d152b5ab5409052aa80e65",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",                      # head analysis (lofar/heads)
    "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",   # DPE's model; DuoAttention's released pattern
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",          # far band-drop test
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",                      # band interventions on hybrid models
    "google/gemma-4-12B": "1a2c7729392586f5ecddae8807ee2ef741eabb9a",                   # (tools/static_attn), loaded through transformers
}
# models downloaded by default: the paper's models that run on a single node (Qwen3-235B-A22B: --models qwen3-235b-a22b)
DEFAULT_MODELS = ("olmo2-7b-instruct", "llama3-8b-instruct", "gemma2-9b-it", "jet-nemotron-4b", "qwen3-8b")
MODEL_FILES = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt"]

# DuoAttention's haystack (lofar/heads/duo_data.py): Long-Data-Collections' fine-tune/booksum.jsonl.zst, which togethercomputer's
# repo does not serve publicly (401).  This mirror of the fine-tune folder keeps the file's columns (the haystack reads `text`) and
# its row order; the haystack needs only the first books, which are in its first shard.
BOOKSUM = ("emozilla/Long-Data-Collections-Fine-Tune", "4c9e7cff6a7b5a85d0f768a8feaf68d534fd9ab2",
           "data/train-00000-of-00026-b38272ee3a530b57.parquet")

# DuoAttention's released head patterns (github.com/mit-han-lab/duo-attention, MIT): the check of the port (lofar/heads/duo.py)
DUO_REPO = "https://raw.githubusercontent.com/mit-han-lab/duo-attention/fe93c314ae87306ef6629dc16713250b4718ffe7/attn_patterns"
DUO_RELEASED = {"llama3.1-8b-instruct": "Meta-Llama-3.1-8B-Instruct/lr=0.02-reg=0.05-ctx=1000_128000-multi_passkey10"}

# DPE's released key-dimension masks (github.com/LuLuLuyi/DPE), one per model with a release
DPE_REPO = "https://raw.githubusercontent.com/LuLuLuyi/DPE/91beef1199386f1682b9fe5437a5787f2833e72a/dimension_selection/result"
DPE_MASKS = {"llama3-8b-Instruct": "qk_2_norm_selected_dim.pt", "llama3.1-8b-Instruct": "qk_2_norm_selected_dim.pt"}


def hf_dataset(key):
    """Local snapshot folder (with a trailing slash) of a pinned Hugging Face dataset."""
    repo, rev, _ = HF_DATASETS[key]
    return hf_snapshot(repo, "dataset", rev).rstrip("/") + "/"
