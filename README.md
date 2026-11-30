# attn-rerank-lora

Rerank retrieved passages with an LLM's **attention** instead of its generated text: one forward pass, no tokens
generated.

- **Without training**, attention reranking lifts a BGE-large retriever on MuSiQue from recall@5 .541 to **.615**, and
  is more accurate and about **5x faster** than query rewriting with the same model. A **KV cache** lets the
  calibration read reuse the already-encoded passages instead of reading them again, which cuts reranking time by
  about **40%**.
- **With a strong retriever** (NV-Embed-v2), the untrained reranker barely helps (.694 → .696). Fine-tuning the
  attention with only **0.8M LoRA parameters** (0.01% of a 7B model) still lifts recall@5 from .698 to **.728**.

```mermaid
flowchart LR
    R["Dense retriever<br/>top-20 passages"] --> P["Prompt<br/>passages + question"]
    P --> L["Qwen2.5-7B<br/>one forward pass, no generation"]
    L --> A["Attention from question<br/>to each passage,<br/>minus an N/A baseline"]
    A --> O["Reranked<br/>top-5"]
    T["LoRA on q/k projections<br/>layers 13-21"] -. trained to point at gold passages .-> L
```

## Results

Recall@5 = share of a question's gold passages that end up in the top 5. Model: Qwen2.5-7B-Instruct.

| Dataset · candidate pool | Retriever top-5 | Attention rerank (no training) | + LoRA |
|---|---|---|---|
| MuSiQue · BGE-large top-20 (200 q) | .541 | **.615** | |
| 2WikiMultiHopQA · BGE-large top-20 (200 q) | .726 | **.746** | |
| MuSiQue · NV-Embed-v2 top-20 (100 q) | | .698 | **.728** (+.030, 95% CI [+.007, +.055]) |
| 2WikiMultiHopQA · NV-Embed-v2 top-20 (100 q), not used in training | | .828 | .840 (+.013, CI [+.000, +.030]) |

- Attention reranking helps most when the retriever is weaker (BGE). With NV-Embed-v2 the untrained reranker is
  already close to the retriever, and LoRA is what gives the gain.
- LoRA: about 0.8M trainable parameters (0.01% of the model), one epoch on 300 MuSiQue training questions.
  The gain on MuSiQue is significant; the transfer to 2WikiMultiHopQA is small and borderline. Pilot run, 100 test
  questions.
- **vs. query rewriting** (200 MuSiQue questions, same 7B model, candidates from the same HippoRAG graph-retrieval
  index): recall@5 .542 → **.602**, answer EM .222 → **.253**, latency 3.7 s → **0.7 s** per question (L40S).
  Reranking needs one forward pass and no generated tokens.

## How it works

1. **Read.** Put the 20 passages and the question into one prompt and run a single forward pass (in-context
   re-ranking, ICR; Chen et al., 2025).
2. **Score.** For each passage, sum the attention from the question tokens to its tokens, over a set of selected heads.
3. **Calibrate.** Repeat with the question replaced by `N/A` and subtract, to remove attention that does not depend on
   the question (e.g. position bias).
4. **Fine-tune.** Train LoRA adapters on the query/key projections of layers 13-21 with a listwise loss, so that the
   gold passages receive the most attention. The base model stays frozen.

## Implementation highlights

- **KV cache: passages are encoded once.** The real read and the `N/A` read share the same ~3000-token prefix and
  differ only in a ~30-token suffix. The prefix goes into a KV cache once; only the suffix is run twice, and the cache
  is cropped back after each run. This cuts reranking time by about 40%, and long pools can be encoded in chunks.
- **Trainable attention without full attention matrices.** Training needs gradients through attention weights, but
  `output_attentions` would store about 14 GB per read at ~3000 tokens. Instead, a custom attention hook captures the
  queries of the suffix tokens and the keys, and recomputes only those rows. The model still runs with SDPA, and
  training fits on one 24 GB GPU. The recomputed rows match the model's own attention to within 1e-6.
- **Head selection.** Heads are ranked by how well they separate gold from non-gold passages (AUC) on training
  questions.

![layer profile](figures/layer_profile.png)

*How well each layer separates gold from non-gold passages (AUC, 0.5 = no signal). Layer averages only become useful
in the middle and upper layers, while single heads reach AUC .94 (MuSiQue) and .99 (2Wiki); hence the scorer uses 128
selected heads rather than all of them.*

## Quick start

```bash
pip install -r requirements.txt
python make_pools.py musique.json pools_train.json --start 400 --end 1000   # dense candidate pools
python make_pools.py musique.json pools_eval.json --start 0 --end 400
python icr_rerank.py pools_eval.json Qwen/Qwen2.5-7B-Instruct                # attention rerank, no training
python select_heads.py pools_train.json Qwen/Qwen2.5-7B-Instruct heads.npy   # choose heads
python train_lora.py train pools_train.json Qwen/Qwen2.5-7B-Instruct adapter.pt --heads heads.npy --hard-only
python train_lora.py eval pools_eval.json Qwen/Qwen2.5-7B-Instruct adapter.pt --heads heads.npy
```

The reported numbers come from the original research pipeline; `make_pools.py` is a simplified pool builder, so
results will differ somewhat. The multi-hop extension of this work is not included and will be released with the paper.

## Acknowledgements

The ICR prompt and scoring follow the official implementation,
[OSU-NLP-Group/In-Context-Reranking](https://github.com/OSU-NLP-Group/In-Context-Reranking) (MIT).
Shijie Chen, Bernal Jiménez Gutiérrez, Yu Su. *Attention in Large Language Models Yields Efficient Zero-Shot Re-Rankers*. 2025.
