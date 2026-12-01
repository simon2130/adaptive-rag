"""Context features: what the system knows about a question after retrieval, before it answers."""
import re

import numpy as np

FEATURES = ["dense_top1", "dense_gap12", "dense_mean5", "dense_gap15",
            "bm25_top1_per_token", "bm25_gap_ratio", "agree_top1", "page_concentration", "query_len"]


def _tokens(text):
    return re.findall(r"\w+", text.lower())


def compute_features(question, dense, bm25, depth=10):
    """Return (feature dict, dense hits, bm25 hits). `dense` and `bm25` are retriever objects with .search(q, k)."""
    dh, bh = dense.search(question, k=depth), bm25.search(question, k=depth)
    ds = np.array([h["score"] for h in dh]); bs = np.array([h["score"] for h in bh])
    n = max(1, len(_tokens(question)))
    f = {
        "dense_top1": ds[0],                                   # how similar is the best chunk?
        "dense_gap12": ds[0] - ds[1],                          # is there one clear winner?
        "dense_mean5": ds[:5].mean(),                          # is the whole neighbourhood relevant?
        "dense_gap15": ds[0] - ds[4],
        "bm25_top1_per_token": bs[0] / n,                      # keyword evidence, normalised by question length
        "bm25_gap_ratio": (bs[0] - bs[1]) / (abs(bs[0]) + 1e-9),
        "agree_top1": float(dh[0]["source"] == bh[0]["source"]),   # do both retrievers point to the same page?
        "page_concentration": sum(h["source"] == dh[0]["source"] for h in dh[:5]) / 5,
        "query_len": n / 20.0,
    }
    return f, dh, bh
