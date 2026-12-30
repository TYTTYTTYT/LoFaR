"""Token perplexity along a long book stream, data and summary side.  Not a generation task, so plain functions; the NLL pass
comes with the engine.

The stream is PG19 books concatenated with their Gutenberg headers skipped, BOS first.  Every position's NLL is kept in
<root>/<rope folder>/long/<model>_stream_T<T>_<tag>_s<stream>_nll.pt, {"nll": tensor, "T", "stream"}, one file per stream; reports use
perplexity, the exp of the mean NLL over a bin of positions."""
import math

import pandas as pd

from lofar.eval.benchmarks.common import OUTPUTS, rope_dir
from lofar.paths import PG19

XLONG = f"{PG19}/pg19_xlong.parquet"     # 12 books, ~3.5M tokens (python -m lofar.data prepare)
XLONG30 = f"{PG19}/pg19_xlong30.parquet"  # 30 books: the streams of the 2M and 4M runs
HELDOUT16 = f"{PG19}/pg19_heldout16.parquet"   # 16 validation / test books outside the streams above, each over 150k tokens: the
                                               # geometry search (tools/tune.py geometry), never reported
TEST89 = f"{PG19}/pg19_test89.parquet"   # every PG-19 test book outside HELDOUT16 (89), uncut: disjoint streams (disjoint_ids)
BOOK_SKIP = 4000
EDGES = [0, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152]
TABLE_BINS = [(65536, 131072, "64-128k"), (131072, 262144, "128-256k"), (262144, 524288, "256-512k"), (524288, 1048576, "512k-1M")]


def stream_ids(tok, T, stream, n_books=40, books=XLONG):
    """Concatenated PG19 xlong books (Gutenberg headers skipped), starting at book `stream`, BOS first."""
    df = pd.read_parquet(books)
    order = [(stream + j) % len(df) for j in range(n_books)]
    ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
    for n, j in enumerate(order):
        if n >= len(df):                                   # never wrap around: a repeated book would be copied from context
            raise ValueError(f"stream needs more than the {len(df)} books of {books} for T={T} ({len(ids)} tokens so far); use a larger parquet")
        ids += tok(df.text.iloc[j], add_special_tokens=False)["input_ids"][BOOK_SKIP:]
        if len(ids) >= T:
            break
    assert len(ids) >= T, f"only {len(ids)} tokens"
    return ids[:T]


_CONCAT = {}


def concat_ids(tok, books):
    """Every book of a parquet in its order, Gutenberg header skipped, as one token list (cached per tokenizer and file)."""
    key = (tok.name_or_path, len(tok), books)
    if key not in _CONCAT:
        df = pd.read_parquet(books)
        ids = []
        for t in df.text:
            ids += tok(t, add_special_tokens=False)["input_ids"][BOOK_SKIP:]
        _CONCAT[key] = ids
    return _CONCAT[key]


def n_disjoint(tok, T, books=TEST89):
    """Number of disjoint streams of T tokens (BOS first) that the books hold."""
    L = T - (tok.bos_token_id is not None)
    return len(concat_ids(tok, books)) // L


def disjoint_ids(tok, T, stream, books=TEST89):
    """Stream `stream` of the disjoint streams: tokens [stream * L, (stream + 1) * L) of the concatenated books, BOS first, so that no two
    streams share a token (the long-range perplexity averages several streams; a stream may begin inside a book)."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    L = T - len(bos)
    ids = concat_ids(tok, books)
    assert (stream + 1) * L <= len(ids), f"only {len(ids) // L} disjoint streams of {T} tokens in {books}"
    return bos + ids[stream * L:(stream + 1) * L]


def out_dir(model, root=OUTPUTS):
    return rope_dir(root, model)


def result_path(out, model, T, tag, stream):
    return f"{out}/{model}_stream_T{T}_{tag}_s{stream}_nll.pt"


def bins(T):
    """(a, b) position bins of a stream of T tokens."""
    edges = [e for e in EDGES if e < T] + [T]
    return list(zip(edges[:-1], edges[1:]))


def perplexity(nll, a, b):
    """exp of the mean NLL over positions a..b; nll: numpy array or tensor."""
    return math.exp(float(nll[a:b].mean()))


def summary(nll, T):
    """{"<a>-<b>k": perplexity} over the bins of a stream."""
    return {f"{a // 1024}-{b // 1024}k": perplexity(nll, a, b) for a, b in bins(T)}


def read_nll(path):
    """The NLL tensor of a result file (torch only here, on call)."""
    import torch
    return torch.load(path, weights_only=False, map_location="cpu")["nll"].float()
