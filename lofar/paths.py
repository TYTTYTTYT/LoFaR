"""Where things live outside the package.  Three roots, each set by an environment variable:

    LOFAR_DATA   every prepared dataset; `python -m lofar.data prepare` fills it    default $LOFAR_WORK/lofar_data
    LOFAR_OUT    results and logs                                                      default <repo>/outputs
    HF_HUB_CACHE   Hugging Face models and datasets, managed by huggingface_hub itself   default: huggingface_hub's own

Nothing here is downloaded at import time: hf_snapshot() only resolves what `prepare` (or any huggingface_hub call) put in the cache."""
import os

REPO = os.environ.get("LOFAR_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("LOFAR_WORK", REPO)
DATA = os.environ.get("LOFAR_DATA", f"{WORK}/lofar_data")
OUTPUTS = os.environ.get("LOFAR_OUT", f"{REPO}/outputs")       # results, logs

RULER_SRC = f"{DATA}/ruler/src"         # RULER's sources: Paul Graham essays (also the 4-needle haystack), SQuAD, HotpotQA, word list
RULER_DATA = f"{DATA}/ruler"            # generated RULER prompts: <family>/<set>/<length>/<task>.jsonl, set = test | val
PG19 = f"{DATA}/pg19"                   # PG19 book streams for perplexity
TUNING = f"{DATA}/tuning"               # the assembled synthetic LME of the validation set
DPE = f"{DATA}/dpe"                     # DPE's released key-dimension masks
RULER_CACHE = RULER_SRC                 # alias of RULER_SRC


def _hf_cache():
    from huggingface_hub import constants
    return constants.HF_HUB_CACHE


HF = _hf_cache()


def hf_snapshot(repo_id, repo_type="model", revision=None):
    """Local snapshot folder of a Hugging Face repo in the cache, at `revision` (a commit) or the cached main ref.  No download and no
    completeness check: only the files the project needs are fetched (python -m lofar.data prepare)."""
    folder = os.path.join(HF, f"{repo_type}s--{repo_id.replace('/', '--')}")
    rev = revision
    if rev and os.path.exists(f"{folder}/refs/{rev}"):            # a branch (Olmo Hybrid's stage checkpoints): the commit it points to
        rev = open(f"{folder}/refs/{rev}").read().strip()
    if rev is None and os.path.exists(f"{folder}/refs/main"):
        rev = open(f"{folder}/refs/main").read().strip()
    path = f"{folder}/snapshots/{rev}" if rev else ""
    if not path or not os.path.isdir(path):
        raise FileNotFoundError(f"{repo_type} {repo_id}{'@' + revision if revision else ''} is not in the Hugging Face cache "
                                f"({HF}); run python -m lofar.data prepare")
    return path
