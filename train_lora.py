"""Train and evaluate LoRA adapters that sharpen the attention scorer (single-pass reranking of a candidate pool).

Loss (listwise, multi-positive): standardise the passage scores of one context, z = (s - mean) / std, then
  L = -log( sum_gold softmax(z / tau) )
i.e. the probability mass the scorer puts on the gold passages. Only the LoRA parameters are trained.

Usage
  python train_lora.py train <train_pools.json> <model_path> <out_adapter.pt> [--heads heads.npy] [--hard-only]
  python train_lora.py eval  <eval_pools.json>  <model_path> [adapter.pt ...] [--heads heads.npy]
"""
import argparse
import os
import random
import time

import numpy as np
import torch

from attn_rerank.data import load_contexts, paired_bootstrap, recall_at
from attn_rerank.scorer import AttentionScorer


def listwise_loss(s, y, tau):
    z = (s - s.mean()) / (s.std() + 1e-6)
    return -(torch.logsumexp(z[y] / tau, 0) - torch.logsumexp(z / tau, 0))


def is_solved(scorer, c):
    """the untrained scorer already ranks every gold passage of the pool above every non-gold passage"""
    with torch.no_grad():
        s = scorer.score(c["texts"], c["q"]).float().cpu().numpy()
    n = int(c["y"].sum())
    return bool(c["y"][np.argsort(-s)[:n]].all())


def train(a):
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    heads = np.load(a.heads) if a.heads else None
    scorer = AttentionScorer(a.model, heads=heads, lora_layers=tuple(a.lora_layers), rank=a.rank)
    ctx = [c for c in load_contexts(a.pools, a.k) if c["y"].any() and (~c["y"]).any()]   # needs gold and non-gold
    if a.hard_only:
        scorer.set_lora(False)
        ctx = [c for c in ctx if not is_solved(scorer, c)]
        scorer.set_lora(True)
    random.seed(a.seed)
    random.shuffle(ctx)
    ctx = ctx[:a.limit or len(ctx)]
    if scorer.device.startswith("cuda"):
        scorer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        scorer.model.config.use_cache = False
        scorer.model.train()                      # checkpointing is only active in train mode (Qwen has no dropout)
    params = scorer.parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    print(f"{len(ctx)} training contexts | LoRA rank {a.rank} on q/k of layers {a.lora_layers[0]}-{a.lora_layers[1]} | "
          f"{sum(p.numel() for p in params) / 1e6:.2f}M trainable parameters", flush=True)
    hist, t0 = [], time.time()
    for ep in range(a.epochs):
        for i, c in enumerate(ctx):
            s = scorer.score(c["texts"], c["q"], grad=True)
            loss = listwise_loss(s, torch.tensor(c["y"], device=s.device), a.tau)
            (loss / a.acc).backward()
            hist.append(loss.item())
            if (i + 1) % a.acc == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
            if (i + 1) % 50 == 0 or i == 0:
                print(f"  epoch {ep} context {i + 1}/{len(ctx)} loss (last 50) {np.mean(hist[-50:]):.3f} | {time.time() - t0:.0f}s", flush=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
    scorer.save_adapter(a.out, {"n_contexts": len(ctx), "loss_first50": float(np.mean(hist[:50])), "loss_last50": float(np.mean(hist[-50:]))})
    print(f"-> {a.out}  loss first 50 {np.mean(hist[:50]):.3f} -> last 50 {np.mean(hist[-50:]):.3f}")


def evaluate(a):
    heads = np.load(a.heads) if a.heads else None
    lora_layers = tuple(torch.load(a.adapters[0], map_location="cpu")["lora_layers"]) if a.adapters else None
    scorer = AttentionScorer(a.model, heads=heads, lora_layers=lora_layers, rank=a.rank)
    ctx = load_contexts(a.pools, a.k)[:a.limit or None]
    conds = [("dense (pool order)", "dense"), ("attention, LoRA off", None)] + [(os.path.basename(p), p) for p in a.adapters]
    res = {}
    for name, ad in conds:
        rows = []
        if ad == "dense":
            rows = [recall_at(c["pool"], c["gold"]) for c in ctx]
        else:
            scorer.set_lora(ad is not None)
            if ad:
                scorer.load_adapter(ad)
            for c in ctx:
                with torch.no_grad():
                    s = scorer.score(c["texts"], c["q"]).float().cpu().numpy()
                rows.append(recall_at([c["pool"][j] for j in np.argsort(-s)], c["gold"]))
        res[name] = np.array(rows)
    base = res["attention, LoRA off"]
    print(f"{a.pools}: {len(ctx)} questions, pool size {a.k}; R@5 (diff vs LoRA off, 95% paired bootstrap CI) | full-chain@5")
    for name, _ in conds:
        v = res[name]
        d = v[:, 0] - base[:, 0]
        lo, hi = paired_bootstrap(d)
        print(f"  {name:32s} R@5 {v[:, 0].mean():.3f} ({d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]) | full-chain@5 {v[:, 1].mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("train", "eval"):
        p = sub.add_parser(nm)
        p.add_argument("pools")
        p.add_argument("model")
        if nm == "train":
            p.add_argument("out")
            p.add_argument("--hard-only", action="store_true", help="keep only contexts the untrained scorer does not solve")
            p.add_argument("--lora-layers", type=int, nargs=2, default=[13, 21])
            p.add_argument("--lr", type=float, default=1e-4)
            p.add_argument("--acc", type=int, default=8, help="gradient accumulation (contexts per step)")
            p.add_argument("--tau", type=float, default=0.5)
            p.add_argument("--epochs", type=int, default=1)
            p.add_argument("--seed", type=int, default=0)
        else:
            p.add_argument("adapters", nargs="*")
        p.add_argument("--heads", help="npy of flat head ids (select_heads.py); default all heads")
        p.add_argument("--rank", type=int, default=8)
        p.add_argument("--k", type=int, default=20, help="pool size")
        p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"train": train, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
