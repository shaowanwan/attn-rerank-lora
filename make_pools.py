"""Dense candidate pools for multi-hop QA data (MuSiQue / 2WikiMultiHopQA / HotpotQA in the HippoRAG format).

Input: a JSON list of questions, each with "question" and "paragraphs": [{"title", "paragraph_text", "is_supporting"}].
Corpus = all distinct paragraphs of all questions in the file (HippoRAG-style corpus). Passage text = title + newline +
paragraph. Gold = the question's supporting paragraphs. Pool = top-k passages by cosine similarity.

Usage: python make_pools.py <data.json> <out_pools.json> --start 400 --end 1000 [--encoder BAAI/bge-large-en-v1.5] [--k 60]
"""
import argparse
import json
import os

import numpy as np

BGE_QUERY = "Represent this sentence for searching relevant passages: "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--encoder", default="BAAI/bge-large-en-v1.5")
    ap.add_argument("--query-prefix", default=BGE_QUERY)
    ap.add_argument("--k", type=int, default=60)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    from sentence_transformers import SentenceTransformer
    data = json.load(open(a.data))
    corpus, pid = [], {}
    for d in data:
        for p in d["paragraphs"]:
            key = p["paragraph_text"].strip()
            if key not in pid:
                pid[key] = len(corpus)
                corpus.append(p["title"] + "\n" + p["paragraph_text"])
    enc = SentenceTransformer(a.encoder)
    PE = enc.encode(corpus, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    items = list(range(a.start, min(a.end or len(data), len(data))))
    QE = enc.encode([a.query_prefix + data[i]["question"] for i in items], normalize_embeddings=True, batch_size=64)
    rows = []
    for i, qv in zip(items, QE):
        d = data[i]
        gold = sorted({pid[p["paragraph_text"].strip()] for p in d["paragraphs"] if p.get("is_supporting")})
        if not gold:
            continue
        top = np.argsort(-(PE @ qv))[:a.k].tolist()
        rows.append({"idx": i, "question": d["question"], "gold_ids": gold, "pool": top, "text": {str(p): corpus[p] for p in top}})
    json.dump({"meta": {"data": os.path.basename(a.data), "encoder": a.encoder, "k": a.k}, "rows": rows}, open(a.out, "w"))
    print(f"-> {a.out}: {len(rows)} questions, corpus {len(corpus)} passages")


if __name__ == "__main__":
    main()
