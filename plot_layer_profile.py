"""Plot which layers' attention separates gold from non-gold passages.

Input: one or more (layers x heads) AUC tables from select_heads.py (<heads>.auc.npy), labelled NAME=path.
Per layer: mean AUC over its heads and the best single head.

Usage: python plot_layer_profile.py figures/layer_profile.png MuSiQue=heads_musique.auc.npy 2Wiki=heads_2wiki.auc.npy
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for spec in specs:
        name, path = spec.split("=", 1)
        T = np.load(path)
        L = np.arange(T.shape[0])
        axes[0].plot(L, T.mean(1), marker="o", ms=3, label=name)
        axes[1].plot(L, T.max(1), marker="o", ms=3, label=name)
    for ax, title in zip(axes, ("mean over the heads of a layer", "best head of a layer")):
        ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_xlabel("layer")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("AUC, gold vs non-gold passages")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
