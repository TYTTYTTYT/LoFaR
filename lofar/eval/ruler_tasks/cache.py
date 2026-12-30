"""Official data sources for the RULER generators, cached on disk.

    $LOFAR_DATA/ruler/src/   (lofar/paths.py RULER_SRC; python -m lofar.data prepare fills it)
        PaulGrahamEssays.json   essays haystack (built as RULER's download script builds it, from pinned sources: essays.py)
        squad.json              SQuAD v2 dev
        hotpotqa.json           HotpotQA dev (distractor)
        english_words.json      RULER's english word list (used by cwe for large lists)
Every accessor checks the cache first and downloads only when the file is missing.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

RULER_RAW = "https://raw.githubusercontent.com/NVIDIA/RULER/main/scripts/data/synthetic/json/"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
HOTPOT_URLS = [
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
    "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json",
]
# english_words.json is stored with Git LFS upstream -> fetch through the LFS media endpoint
ENGLISH_WORDS_URL = ("https://media.githubusercontent.com/media/NVIDIA/RULER/db43f92ff634bbce1c33d1fb15858aec4bba509a/"
                     "scripts/data/synthetic/json/english_words.json")      # pinned to a commit of RULER main


def cache_dir() -> Path:
    """$LOFAR_DATA/ruler/src (lofar/paths.py)."""
    from lofar.paths import RULER_SRC
    d = Path(RULER_SRC)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download(url: str, dst: Path, tries: int = 3, timeout: int = 120) -> None:
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; python-urllib)"})
            with urllib.request.urlopen(req, timeout=timeout) as r, tempfile.NamedTemporaryFile(
                    "wb", delete=False, dir=dst.parent) as f:
                shutil.copyfileobj(r, f)
                tmp = f.name
            os.replace(tmp, dst)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"download failed: {url} ({last})")


def _is_lfs_pointer(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            return f.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return True


def _fetch(url: str, name: str) -> Path:
    p = cache_dir() / name
    if not p.exists() or p.stat().st_size == 0 or _is_lfs_pointer(p):
        print(f"[ruler-cache] downloading {url} -> {p}", flush=True)
        _download(url, p)
        if _is_lfs_pointer(p):
            p.unlink()
            raise RuntimeError(f"{url} returned a Git-LFS pointer, not the file")
    return p


def squad_path() -> Path:
    return _fetch(SQUAD_URL, "squad.json")


def hotpotqa_path() -> Path:
    p = cache_dir() / "hotpotqa.json"
    if p.exists() and p.stat().st_size > 0:
        return p
    err = None
    for url in HOTPOT_URLS:
        try:
            return _fetch(url, "hotpotqa.json")
        except Exception as e:  # noqa: BLE001
            err = e
    raise RuntimeError(f"hotpotqa download failed from all mirrors ({err})")


def english_words_path() -> Path:
    return _fetch(ENGLISH_WORDS_URL, "english_words.json")


def essays_path() -> Path:
    """PaulGrahamEssays.json, the essay haystack of RULER and of the 4-needle task: built once from the pinned sources of
    data/ruler/essay_sources.tsv (lofar/eval/ruler_tasks/essays.py), which checks every essay and the file by sha256.  The raw
    responses are kept in essays_raw/ next to it, so an interrupted build continues."""
    p = cache_dir() / "PaulGrahamEssays.json"
    if p.exists() and p.stat().st_size > 0:
        return p
    from lofar.eval.ruler_tasks import essays
    print(f"[ruler-cache] building {p} from {essays.SOURCES}", flush=True)
    essays.build(str(p), essays.SOURCES, cache_dir=str(cache_dir() / "essays_raw"))
    return p


def load_json(p: Path):
    with open(p) as f:
        return json.load(f)
