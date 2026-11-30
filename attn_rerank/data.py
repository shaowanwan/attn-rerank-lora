"""Candidate pools and retrieval metrics.

Pools file (written by make_pools.py):
  {"meta": {...}, "rows": [{"idx": int, "question": str, "gold_ids": [pid, ...], "pool": [pid, ...],
                            "text": {"<pid>": "title\\npassage", ...}}, ...]}
pool = dense-retriever order (best first); gold_ids = all supporting passages of the question.
"""
import json

import numpy as np


def load_contexts(pools_json, k=20):
    """one reranking context per question: the first k pool passages and their gold labels."""
    out = []
    for r in json.load(open(pools_json))["rows"]:
        pool = list(r["pool"][:k])
        gold = set(r["gold_ids"])
        out.append({"idx": r["idx"], "q": r["question"], "pool": pool, "texts": [r["text"][str(p)] for p in pool],
                    "y": np.array([p in gold for p in pool]), "gold": gold})
    return out


def recall_at(order, gold, k=5):
    """share of ALL gold passages in the top k (gold outside the pool counts as missed), and whether all are there."""
    top = set(order[:k])
    return len(top & gold) / len(gold), float(gold <= top)


def paired_bootstrap(diff, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def auc(pos, neg):
    """Mann-Whitney AUC of positive vs negative scores."""
    a = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(a, kind="stable")) + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
