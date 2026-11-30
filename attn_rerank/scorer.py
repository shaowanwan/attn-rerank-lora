"""Differentiable attention scorer with optional LoRA on the query/key projections.

How a passage is scored
  1. The prompt prefix (instruction + passages) and suffix (late instruction + query) are read in one forward pass.
  2. At the layers of the selected heads, the post-RoPE queries of the suffix tokens and all keys are captured from
     inside the attention call. Only the suffix rows of the attention matrix are recomputed from them, so the full
     (sequence x sequence) attention matrices are never materialised and the model itself can run with SDPA.
  3. Token score = attention of the suffix rows to that prefix token, averaged over suffix rows, summed over the
     selected heads.
  4. Calibration: the same read with the query 'N/A' is subtracted (no gradient through it), which removes attention
     that does not depend on the query (e.g. position or length preferences).
  5. Passage score = sum of the calibrated token scores over the passage tokens.

LoRA: rank-r adapters (alpha = 2r) on q_proj and k_proj of a contiguous layer range; the base model is frozen.
"""
import math

import numpy as np
import torch

from .prompt import build, token_spans

_STATE = {"capture": False, "layers": set(), "n_suffix": 0, "cap": {}, "lora_on": True}


class LoRALinear(torch.nn.Module):
    def __init__(self, base, r):
        super().__init__()
        self.base = base
        self.scale = 2.0  # alpha = 2r
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features, dtype=torch.float32) / math.sqrt(base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))

    def forward(self, x):
        y = self.base(x)
        if _STATE["lora_on"]:
            y = y + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(y.dtype)
        return y


def _register_capture_attention():
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def cap_sdpa(module, query, key, value, attention_mask, **kw):
        if _STATE["capture"] and module.layer_idx in _STATE["layers"]:
            _STATE["cap"][module.layer_idx] = (query[:, :, -_STATE["n_suffix"]:, :], key)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

    AttentionInterface.register("cap_sdpa", cap_sdpa)
    try:
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
        AttentionMaskInterface.register("cap_sdpa", sdpa_mask)
    except ImportError:
        pass


class AttentionScorer:
    def __init__(self, model_path, heads=None, lora_layers=None, rank=8, device=None, dtype=None):
        """heads: array of flat head ids (layer * n_heads + head), or None for all heads.
        lora_layers: (first, last) layer range for LoRA, or None for no LoRA."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _register_capture_attention()
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = dtype or (torch.bfloat16 if self.device.startswith("cuda") else torch.float32)
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, attn_implementation="cap_sdpa").to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = self.model.config
        self.n_layers, self.n_heads = cfg.num_hidden_layers, cfg.num_attention_heads
        heads = np.arange(self.n_layers * self.n_heads) if heads is None else np.asarray(heads)
        self.by_layer = {}
        for h in heads:
            self.by_layer.setdefault(int(h) // self.n_heads, []).append(int(h) % self.n_heads)
        _STATE["layers"] = set(self.by_layer)
        self.lora = []  # (name, module)
        if lora_layers is not None:
            for li in range(lora_layers[0], lora_layers[1] + 1):
                attn = self.model.model.layers[li].self_attn
                for nm in ("q_proj", "k_proj"):
                    m = LoRALinear(getattr(attn, nm), rank).to(self.device)
                    setattr(attn, nm, m)
                    self.lora.append((f"{li}.{nm}", m))
        self.lora_layers, self.rank = lora_layers, rank

    # ---------------------------------------------------------------- LoRA helpers
    def parameters(self):
        return [p for _, m in self.lora for p in (m.A, m.B)]

    def set_lora(self, on):
        _STATE["lora_on"] = bool(on)

    def save_adapter(self, path, meta=None):
        torch.save({"named": {nm: (m.A.detach().cpu(), m.B.detach().cpu()) for nm, m in self.lora},
                    "lora_layers": self.lora_layers, "rank": self.rank, **(meta or {})}, path)

    def load_adapter(self, path):
        st = torch.load(path, map_location="cpu")
        for nm, m in self.lora:
            A, B = st["named"][nm]
            m.A.data.copy_(A.to(m.A.device))
            m.B.data.copy_(B.to(m.B.device))
        return st

    # ---------------------------------------------------------------- scoring
    def _suffix_attention(self, P, S):
        """attention of the captured suffix rows to the P prefix tokens: mean over rows, sum over selected heads -> (P,)"""
        total = 0
        for li, hs in self.by_layer.items():
            q, k = _STATE["cap"][li]                                  # q (1, H, n, d), k (1, Hkv, S, d)
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)[:, hs]
            q = q[:, hs]
            logits = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])   # (1, h, n, S)
            n = q.shape[2]
            future = torch.arange(S, device=q.device)[None, :] > torch.arange(S - n, S, device=q.device)[:, None]
            a = torch.softmax(logits.masked_fill(future, float("-inf")), -1)[..., :P].mean(2)
            total = total + a.sum(1)[0]
        return total

    def _read(self, prefix_ids, query, grad):
        suffix_ids = self.tok(build([], query)[2], add_special_tokens=False)["input_ids"]
        _STATE.update(n_suffix=len(suffix_ids), capture=True)
        _STATE["cap"].clear()
        try:
            with torch.set_grad_enabled(grad):
                self.model(torch.tensor([prefix_ids + suffix_ids], device=self.device), logits_to_keep=1)
                return self._suffix_attention(len(prefix_ids), len(prefix_ids) + len(suffix_ids))
        finally:
            _STATE["capture"] = False
            _STATE["cap"].clear()

    def score(self, texts, query, grad=False):
        """passage scores (n_passages,) for the passages in the given order."""
        prefix, char_spans, _ = build(texts, query)
        ids, spans = token_spans(self.tok, prefix, char_spans)
        na = self._read(ids, "N/A", False).detach()
        q = self._read(ids, query, grad)
        d = q - na
        return torch.stack([d[a:b].sum() for a, b in spans])
