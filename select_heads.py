"""Choose the scoring heads on training questions (untrained model, no LoRA).

For every head: calibrated passage scores (as in attn_rerank/scorer.py, one head at a time), AUC of gold vs non-gold
passages within each context, averaged over contexts. The top-K heads are saved; the full (layers x heads) AUC table
is saved too, for plot_layer_profile.py.

Usage: python select_heads.py <train_pools.json> <model_path> <out_heads.npy> [--n 300] [--top 128] [--k 20]
       writes <out_heads.npy> and <out_heads>.auc.npy
"""
import argparse
import os

import numpy as np
import torch

from attn_rerank.data import auc, load_contexts
from attn_rerank.prompt import build, token_spans
from attn_rerank.scorer import _STATE, AttentionScorer


def per_head_scores(sc, texts, query):
    """(n_passages, layers * heads) calibrated passage scores, one column per head"""
    prefix, char_spans, _ = build(texts, query)
    ids, spans = token_spans(sc.tok, prefix, char_spans)
    out = {}
    for name, q in (("na", "N/A"), ("q", query)):
        suf = sc.tok(build([], q)[2], add_special_tokens=False)["input_ids"]
        P, S = len(ids), len(ids) + len(suf)
        _STATE.update(n_suffix=len(suf), capture=True)
        _STATE["cap"].clear()
        with torch.no_grad():
            sc.model(torch.tensor([ids + suf], device=sc.device), logits_to_keep=1)
            rows = []
            for li in range(sc.n_layers):
                qq, k = _STATE["cap"][li]
                k = k.repeat_interleave(qq.shape[1] // k.shape[1], dim=1)
                lg = (qq.float() @ k.float().transpose(-1, -2))[0] / qq.shape[-1] ** 0.5
                n = qq.shape[2]
                future = torch.arange(S, device=sc.device)[None, :] > torch.arange(S - n, S, device=sc.device)[:, None]
                rows.append(torch.softmax(lg.masked_fill(future, float("-inf")), -1)[..., :P].mean(1))   # (H, P)
            out[name] = torch.cat(rows, 0).cpu().numpy()
        _STATE["capture"] = False
        _STATE["cap"].clear()
    d = out["q"] - out["na"]
    return np.stack([d[:, a:b].sum(1) for a, b in spans])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pools")
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--top", type=int, default=128)
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    sc = AttentionScorer(a.model)          # all heads captured
    sc.model.eval()
    acc, n = 0, 0
    for c in load_contexts(a.pools, a.k)[:a.n]:
        if not c["y"].any() or c["y"].all():
            continue
        X = per_head_scores(sc, c["texts"], c["q"])
        acc = acc + np.array([auc(X[c["y"], h], X[~c["y"], h]) for h in range(X.shape[1])])
        n += 1
    m = acc / n
    top = np.sort(np.argsort(-m)[:a.top])
    np.save(a.out, top)
    np.save(a.out.replace(".npy", "") + ".auc.npy", m.reshape(sc.n_layers, sc.n_heads))
    print(f"-> {a.out}: {len(top)} heads from {n} contexts; mean AUC selected {m[top].mean():.3f} vs all {m.mean():.3f}")


if __name__ == "__main__":
    main()
