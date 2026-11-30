"""Prompt layout of In-Context Re-ranking (ICR; Chen, Jimenez Gutierrez & Su, 2025), with the Qwen chat wrapper.

The prompt is split into a prefix (instruction + numbered passages) and a suffix (late instruction + query). The
passages are read once in the prefix; the attention of the suffix tokens to each passage is the relevance signal.
"""
import numpy as np

SEP = "\n\n"
INTRO = " Here are some paragraphs:"
LATE = "Please answer the following question based on the information in the paragraphs above."


def build(docs, query):
    """Return (prefix, char spans of the passages in the prefix, suffix)."""
    prefix = "<|im_start|>user\n" + INTRO
    spans = []
    for i, d in enumerate(docs):
        prefix += SEP
        a = len(prefix)
        prefix += f"[{i + 1}] {d}"
        spans.append((a, len(prefix)))
    prefix += SEP
    suffix = LATE + SEP + "Query:" + " " + query.strip() + "<|im_end|>\n<|im_start|>assistant\n"
    return prefix, spans, suffix


def token_spans(tok, prefix, char_spans):
    """Tokenise the prefix and map the passage character spans to token spans."""
    enc = tok(prefix, add_special_tokens=False, return_offsets_mapping=True)
    starts = np.array([o[0] for o in enc["offset_mapping"]])
    spans = [(int(np.searchsorted(starts, a)), int(np.searchsorted(starts, b))) for a, b in char_spans]
    return enc["input_ids"], spans
