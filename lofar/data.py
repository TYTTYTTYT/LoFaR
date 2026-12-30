"""Prepare every dataset of the project, or check what is there (docs/SETUP.md).

    python -m lofar.data prepare                         # everything the suite and the tuning use, at 128k, for the default models
    python -m lofar.data prepare --only ruler --families qwen3 --splits test --lengths 16384,32768   # other RULER lengths
    python -m lofar.data prepare --models qwen3-8b                                                   # one model (and its RULER family)
    python -m lofar.data verify                          # every prepared file against data/checksums.json
    python -m lofar.data record ruler/newfam             # record the checksums of new files (a new tokenizer family, docs/NEW_MODEL.md)

Steps (--only takes any of them, in this order):
    models     model weights, configs and tokenizers (lofar/sources.py pins the revisions)    -> Hugging Face cache
    hf         the Hugging Face benchmark datasets, pinned                                       -> Hugging Face cache
    ruler-src  RULER's sources: Paul Graham essays, SQuAD v2 dev, HotpotQA dev, word list         -> $LOFAR_DATA/ruler/src
    ruler      RULER prompts per tokenizer family; split test (seed 42) and val (the validation   -> $LOFAR_DATA/ruler/<family>/<split>
               set: seed 2026, QA questions from 1000)
    pg19       the PG19 book streams of the perplexity runs, streamed from the Hub, only the books -> $LOFAR_DATA/pg19
               of data/pg19_books.json are kept
    tuning     the synthetic LongMemEval-style set, assembled from data/tuning and LongMemEval-S  -> $LOFAR_DATA/tuning
    dpe        DPE's released key-dimension masks                                                -> $LOFAR_DATA/dpe
    heads      head analysis only, not run by default: DuoAttention's BookSum haystack (one shard) -> Hugging Face cache
               and its released head patterns                                                    -> $LOFAR_DATA/heads/duo_released
Hugging Face files are managed by huggingface_hub (HF_HUB_CACHE).  Every step skips what is already present and correct, so the command
can be run again at any time; files with a recorded checksum are checked after they are made.  Passkey and 4-needle prompts are built
at run time and need no step.  Gated models (meta-llama) need a Hugging Face token with access (`hf auth login` or HF_TOKEN)."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

from lofar import paths, sources
from lofar.paths import DATA, REPO

CHECKSUMS = f"{REPO}/data/checksums.json"
PG19_BOOKS = f"{REPO}/data/pg19_books.json"
TUNING_SRC = f"{REPO}/data/tuning/lme_syn_v1"
STEPS = ("models", "hf", "ruler-src", "ruler", "pg19", "tuning", "dpe", "heads")
DEFAULT_STEPS = STEPS[:-1]
LENGTH = 131072
# samples per task of the RULER test prompts (the counts of the reported results); any other (family, length) takes 50; split val takes 50
TEST_SAMPLES = {("qwen3", 16384): 100, ("qwen3", 32768): 100, ("qwen3", 262144): 25, ("qwen3", 524288): 25, ("qwen3", 1048576): 25,
                ("olmo2", 131072): 100}


def log(msg):
    print(f"[data] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parquet_content(path):
    """A checksum of a book stream that does not depend on the parquet writer: titles, splits and text hashes, in order."""
    import pandas as pd
    d = pd.read_parquet(path)
    rows = [[t, s, hashlib.sha256(x.encode()).hexdigest()] for x, t, s in zip(d.text, d.title, d.split)]
    return "content:" + hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def checksum(rel):
    p = f"{DATA}/{rel}"
    return parquet_content(p) if rel.endswith(".parquet") else sha256(p)


def recorded():
    return json.load(open(CHECKSUMS))


def check(rels, strict=True):
    """Compare files under LOFAR_DATA with their recorded checksums; returns the paths that differ."""
    want = recorded()
    bad = [r for r in rels if r in want and os.path.exists(f"{DATA}/{r}") and checksum(r) != want[r]]
    for r in bad:
        log(f"checksum differs: {r}")
    if bad and strict:
        raise SystemExit(f"[data] {len(bad)} file(s) differ from data/checksums.json")
    return bad


# ---- steps ----------------------------------------------------------------------------------------------------------------------------

def step_models(a):
    from huggingface_hub import snapshot_download
    from lofar.model.registry import ENTRIES
    from lofar.eval.benchmarks.ruler import FAMILIES
    repos = [ENTRIES[m].repo for m in a.models]
    tok_only = [FAMILIES[f] for f in a.families if FAMILIES[f] not in repos]   # tokenizers that build RULER prompts of a family

    def one(repo, patterns):
        repo, _, branch = repo.partition("@")              # "repo@rev": a checkpoint of a training stage (Olmo Hybrid)
        rev = branch or sources.MODEL_REVISIONS.get(repo)
        p = snapshot_download(repo, revision=rev, allow_patterns=patterns)
        log(f"model {repo}{'@' + rev[:8] if rev else ''}: {p}")

    toks = sorted({ENTRIES[m].tok for m in a.models if ENTRIES[m].tok})
    chats = sorted({ENTRIES[m].chat for m in a.models if ENTRIES[m].chat})
    with cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda r: one(r, sources.MODEL_FILES), repos))
        list(ex.map(lambda r: one(r, ["tokenizer*", "*.json"]), tok_only + toks))
        list(ex.map(lambda r: one(r, ["chat_template.jinja"]), chats))
    for m in a.models:
        if ENTRIES[m].tok or ENTRIES[m].chat:
            link_tokenizer(ENTRIES[m])


def link_tokenizer(e):
    """The tokenizer files of e.tok into the snapshot of e.repo, which has none (Olmo Hybrid: the repo's fix branch copies Olmo 3's),
    so that every reader of snapshot(e.repo) finds them.  Symbolic links into the other snapshot; files already there are kept."""
    from lofar.model.spec import snapshot
    dst = snapshot(e.repo)
    pairs = []
    if e.tok:
        src = snapshot(e.tok)
        pairs += [(src, f) for f in os.listdir(src) if f.startswith("tokenizer") or f in ("special_tokens_map.json", "vocab.json", "merges.txt")]
    if e.chat:                                    # a base model's borrowed chat template (transformers reads chat_template.jinja)
        pairs.append((snapshot(e.chat), "chat_template.jinja"))
    for src, f in pairs:
        if not os.path.exists(os.path.join(dst, f)):
            os.symlink(os.path.realpath(os.path.join(src, f)), os.path.join(dst, f))
            log(f"tokenizer {src}{f} -> {e.repo}")


def step_hf(a):
    from huggingface_hub import snapshot_download

    def one(item):
        key, (repo, rev, patterns) = item
        p = snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=patterns)
        log(f"dataset {key}: {repo}@{rev[:8]} -> {p}")

    with cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(one, sources.HF_DATASETS.items()))


def step_ruler_src(a):
    from lofar.eval.ruler_tasks import cache
    for f in (cache.essays_path, cache.squad_path, cache.hotpotqa_path, cache.english_words_path):
        log(f"ruler source: {f()}")
    check([f"ruler/src/{n}" for n in ("PaulGrahamEssays.json", "squad.json", "hotpotqa.json", "english_words.json")])


def step_ruler(a):
    from lofar.eval.benchmarks.ruler import FAMILIES, SPLITS
    from lofar.model.spec import snapshot
    for fam in a.families:
        tok = snapshot(FAMILIES[fam])                       # the pinned local tokenizer (step models)
        for split in a.splits:
            seed, qa_offset = SPLITS[split]
            for L in a.lengths:
                n = TEST_SAMPLES.get((fam, L), 50) if split == "test" else 50
                out = f"{paths.RULER_DATA}/{fam}/{split}"
                log(f"ruler {fam}/{split} {L}: {n} samples per task (seed {seed}, QA offset {qa_offset})")
                subprocess.run([sys.executable, f"{REPO}/tools/ruler_prepare.py", "--len", str(L), "--num-samples", str(n), "--tokenizer", tok,
                                "--out", out, "--seed", str(seed), "--qa-offset", str(qa_offset), "--jobs", str(a.jobs)], check=True)
                check([f"ruler/{fam}/{split}/{L}/{f}" for f in sorted(os.listdir(f"{out}/{L}")) if f.endswith(".jsonl")])


def step_pg19(a):
    """Stream the PG19 splits in order and keep the books of each stream as listed, cut to max_chars; stop once every book is found."""
    spec = json.load(open(PG19_BOOKS))
    todo = {n: b for n, b in spec["streams"].items() if not (os.path.exists(f"{paths.PG19}/{n}.parquet") and not check([f"pg19/{n}.parquet"], strict=False))}
    if not todo:
        log("pg19: streams present")
        return
    import pandas as pd
    from datasets import load_dataset
    want = {(b["title"], b["split"]) for books in todo.values() for b in books}
    found = {}
    for split in ("test", "validation", "train"):
        if not any(s == split for _, s in want - set(found)):
            continue
        log(f"pg19: streaming {spec['source']} {split}")
        for ex in load_dataset(spec["source"], split=split, streaming=True, revision=spec["revision"]):
            k = (ex.get("short_book_title", ""), split)
            if k in want and k not in found:
                found[k] = ex["text"]                      # cut per stream below (the streams in spec["uncut"] keep whole books)
                if set(found) >= {w for w in want if w[1] == split}:
                    break
    missing = want - set(found)
    if missing:
        raise SystemExit(f"[data] pg19: {len(missing)} book(s) not found: {sorted(missing)[:3]}")
    os.makedirs(paths.PG19, exist_ok=True)
    for n, books in todo.items():
        cut = None if n in spec.get("uncut", ()) else spec["max_chars"]
        rows = [dict(text=found[(b["title"], b["split"])][:cut], title=b["title"], split=b["split"]) for b in books]
        pd.DataFrame(rows).to_parquet(f"{paths.PG19}/{n}.parquet")
        log(f"pg19: {n} ({len(rows)} books)")
    check([f"pg19/{n}.parquet" for n in todo])


def step_tuning(a):
    out = f"{paths.TUNING}/lme_syn_v1.json"
    rel = "tuning/lme_syn_v1.json"
    if os.path.exists(out) and not check([rel], strict=False):
        log("tuning: synthetic LME present")
        return
    os.makedirs(paths.TUNING, exist_ok=True)
    subprocess.run([sys.executable, f"{REPO}/tools/assemble_lme_val.py", TUNING_SRC, "--out", out], check=True)
    check([rel])


def step_dpe(a):
    for d, name in sources.DPE_MASKS.items():
        rel = f"dpe/{d}/{name}"
        p = f"{DATA}/{rel}"
        if os.path.exists(p) and not check([rel], strict=False):
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        urllib.request.urlretrieve(f"{sources.DPE_REPO}/{d}/{name}", p + ".tmp")
        os.replace(p + ".tmp", p)
        log(f"dpe: {rel}")
        check([rel])


def step_heads(a):
    from huggingface_hub import hf_hub_download
    repo, rev, name = sources.BOOKSUM
    log(f"heads: {repo}@{rev[:8]} {name} -> {hf_hub_download(repo, name, repo_type='dataset', revision=rev)}")
    for model, d in sources.DUO_RELEASED.items():
        p = f"{DATA}/heads/duo_released/{model}/full_attention_heads.tsv"
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            urllib.request.urlretrieve(f"{sources.DUO_REPO}/{d}/full_attention_heads.tsv", p + ".tmp")
            os.replace(p + ".tmp", p)
        log(f"heads: DuoAttention's released pattern of {model} -> {p}")


def verify(a):
    """Every file of data/checksums.json under LOFAR_DATA: present and equal, missing, or different."""
    want = recorded()
    ok, missing, bad = 0, [], []
    for rel in sorted(want):
        if not os.path.exists(f"{DATA}/{rel}"):
            missing.append(rel)
        elif checksum(rel) != want[rel]:
            bad.append(rel)
        else:
            ok += 1
    log(f"{DATA}: {ok} files match, {len(missing)} missing, {len(bad)} differ")
    for r in bad:
        log(f"  differs: {r}")
    if missing:
        groups = sorted({"/".join(r.split("/")[:4]) for r in missing})
        log("  missing (folders): " + ", ".join(groups[:12]) + (" ..." if len(groups) > 12 else ""))
    return 1 if bad else 0


def record(prefixes):
    """Add the checksums of files under $LOFAR_DATA/<prefix> that have none yet.  Recorded checksums are never changed: a file that
    differs from its record is reported, as by verify."""
    want = recorded()
    new, bad = {}, []
    data = os.path.abspath(DATA)
    for pre in prefixes:
        root = os.path.abspath(pre if os.path.isabs(pre) else f"{DATA}/{pre}")
        if not (root == data or root.startswith(data + os.sep)):
            raise SystemExit(f"[data] {pre} is not under $LOFAR_DATA ({data})")
        if not os.path.exists(root):
            raise SystemExit(f"[data] {root} does not exist")
        for d, _, files in os.walk(root):
            for f in sorted(files):
                if f.startswith(".") or f.endswith((".tmp", ".part", ".lock", ".log")):   # leftovers of an interrupted step, not data
                    log(f"skipped {os.path.relpath(f'{d}/{f}', DATA)}")
                    continue
                rel = os.path.relpath(f"{d}/{f}", data)
                if rel in want:
                    bad += [rel] if checksum(rel) != want[rel] else []
                else:
                    new[rel] = checksum(rel)
    for r in bad:
        log(f"differs from its record (left as recorded): {r}")
    if new:
        want.update(new)
        with open(CHECKSUMS, "w") as fh:
            fh.write(json.dumps(dict(sorted(want.items())), indent=0))
    log(f"recorded {len(new)} new checksums in {CHECKSUMS}" + (f"; {len(bad)} files differ from their record" if bad else ""))
    return 1 if bad else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["prepare", "verify", "record"])
    p.add_argument("paths", nargs="*", help="record: folders under $LOFAR_DATA")
    p.add_argument("--data-root", default="", help="instead of $LOFAR_DATA")
    p.add_argument("--only", default=",".join(DEFAULT_STEPS), help="comma list of steps")
    p.add_argument("--models", default=",".join(sources.DEFAULT_MODELS), help="registry names (lofar/model/registry.py)")
    p.add_argument("--families", default="", help="RULER tokenizer families (default: those of --models)")
    p.add_argument("--splits", default="test,val", help="RULER splits: test, val")
    p.add_argument("--lengths", default=str(LENGTH), help="RULER lengths")
    p.add_argument("--jobs", type=int, default=13, help="RULER tasks generated in parallel")
    a = p.parse_args()
    if a.data_root:                                          # the child processes (RULER, assembly) read the same root
        os.environ["LOFAR_DATA"] = a.data_root
        raise SystemExit(subprocess.call([sys.executable, "-m", "lofar.data"] + [x for x in sys.argv[1:] if not x.startswith("--data-root")
                                          and x != a.data_root]))
    if a.cmd == "verify":
        raise SystemExit(verify(a))
    if a.cmd == "record":
        if not a.paths:
            raise SystemExit("record: name the folders under $LOFAR_DATA, e.g. ruler/<family>")
        raise SystemExit(record(a.paths))
    a.models = [m for m in a.models.split(",") if m]
    a.families = [f for f in a.families.split(",") if f]
    if not a.families:
        from lofar.eval.benchmarks.ruler import family
        a.families = sorted({family(m) for m in a.models})
    a.splits = [s for s in a.splits.split(",") if s]
    a.lengths = [int(x) for x in a.lengths.split(",") if x]
    steps = [s for s in a.only.split(",") if s]
    for s in steps:
        if s not in STEPS:
            raise SystemExit(f"unknown step {s}; steps: {', '.join(STEPS)}")
    log(f"data root {DATA}, Hugging Face cache {paths.HF}; steps {', '.join(s for s in STEPS if s in steps)}")
    for s in STEPS:
        if s in steps:
            globals()["step_" + s.replace("-", "_")](a)
    log("done")


if __name__ == "__main__":
    main()
