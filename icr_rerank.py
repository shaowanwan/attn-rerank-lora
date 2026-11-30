"""Training-free In-Context Re-ranking (ICR) baseline.

Re-implementation of ICR (Chen, Jimenez Gutierrez & Su, 2025; official code OSU-NLP-Group/In-Context-Reranking,
MIT licence) for Qwen2.5-Instruct, following the official defaults:
  - passages in reverse retriever order (top-ranked passage last), Qwen chat wrapper;
  - token score = attention of the query-span tokens to that token, summed over ALL layers and heads, averaged over
    the query span;
  - calibration with the query 'N/A'; per passage, tokens with calibrated score below mean - 2 std are masked out;
    passage score = sum of the kept calibrated scores.
Speed-up: the shared prefix (instruction + passages) is encoded once into a KV cache; only the short suffix is run
twice (real query and 'N/A') with output_attentions, which returns exactly the suffix rows of the attention matrix.

Usage: python icr_rerank.py <pools.json> <model_path> [--k 20] [--limit 0] [--prefix-chunk 0]
"""
import argparse
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from attn_rerank.data import load_contexts, paired_bootstrap, recall_at
from attn_rerank.prompt import build, token_spans


def icr_scores(model, tok, texts, query, prefix_chunk=0):
    order = list(range(len(texts)))[::-1]                     # top-ranked passage last
    prefix, char_spans, _ = build([texts[i] for i in order], query)
    ids, spans = token_spans(tok, prefix, char_spans)
    P = len(ids)
    cache = DynamicCache()
    step = prefix_chunk or P
    with torch.no_grad():
        for c0 in range(0, P, step):                          # optionally chunked, for long prefixes
            model(torch.tensor([ids[c0:c0 + step]], device=model.device), past_key_values=cache, use_cache=True)
    tok_scores = {}
    for name, q in (("na", "N/A"), ("q", query)):
        suf = tok(build([], q)[2], add_special_tokens=False)["input_ids"]
        assert tok(prefix + build([], q)[2], add_special_tokens=False)["input_ids"] == ids + suf, "prefix/suffix must tokenise separately"
        with torch.no_grad():
            o = model(torch.tensor([suf], device=model.device), past_key_values=cache, use_cache=True, output_attentions=True)
        cache.crop(-len(suf))                                  # drop the suffix again, keep the prefix cache
        tok_scores[name] = sum(A[0, :, :, :P].float().mean(1).sum(0) for A in o.attentions).cpu().numpy()
    scores = np.zeros(len(texts))
    for j, (a, b) in zip(order, spans):
        sq, sn = tok_scores["q"][a:b], tok_scores["na"][a:b]
        c = sq - sn
        keep = c > c.mean() - 2 * c.std(ddof=1)
        scores[j] = float((c * keep).sum())
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pools")
    ap.add_argument("model")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefix-chunk", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
                                                 attn_implementation="eager").to(dev).eval()
    ctx = load_contexts(a.pools, a.k)[:a.limit or None]
    dense, icr, t0 = [], [], time.time()
    for c in ctx:
        s = icr_scores(model, tok, c["texts"], c["q"], a.prefix_chunk)
        dense.append(recall_at(c["pool"], c["gold"]))
        icr.append(recall_at([c["pool"][j] for j in np.argsort(-s)], c["gold"]))
    dense, icr = np.array(dense), np.array(icr)
    lo, hi = paired_bootstrap(icr[:, 0] - dense[:, 0])
    print(f"{len(ctx)} questions, pool {a.k}, {time.time() - t0:.0f}s")
    print(f"  dense  R@5 {dense[:, 0].mean():.3f} | full-chain@5 {dense[:, 1].mean():.3f}")
    print(f"  ICR    R@5 {icr[:, 0].mean():.3f} ({icr[:, 0].mean() - dense[:, 0].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]) | full-chain@5 {icr[:, 1].mean():.3f}")


if __name__ == "__main__":
    main()
