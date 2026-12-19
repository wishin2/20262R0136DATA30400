"""Trainable pair scorer; entire pretrained backbone is fine-tuned."""
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn

from .dense import configure_local_hf, masked_mean_pool


class CrossEncoder(nn.Module):
    def __init__(self, model_name, revision, hf_cache, dropout=.1, backbone=None):
        super().__init__()
        if backbone is None:
            configure_local_hf(hf_cache)
            from transformers import AutoModel
            backbone = AutoModel.from_pretrained(model_name, revision=revision,
                                                 cache_dir=str(hf_cache.resolve() / "hub"), trust_remote_code=False)
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.scorer = nn.Linear(backbone.config.hidden_size, 1)
        nn.init.normal_(self.scorer.weight, mean=0., std=.02)
        nn.init.zeros_(self.scorer.bias)

    def forward(self, **inputs):
        hidden = self.backbone(**inputs).last_hidden_state
        pooled = masked_mean_pool(hidden, inputs["attention_mask"])
        return self.scorer(self.dropout(pooled)).squeeze(-1)


def mixed_precision(device, precision):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" and precision == "fp16" else nullcontext()


def rerank(model, tokens, query_ids, candidates, top_k=50, batch_size=32,
           device="cuda", precision="fp16", progress=None):
    if len(query_ids) != len(candidates) or top_k < 10 or batch_size < 1:
        raise ValueError("Invalid reranking inputs")
    model.eval()
    results = []
    for start in range(0, len(query_ids), 32):
        qs, ps, sizes = [], [], []
        for qid, ranking in zip(query_ids[start:start + 32], candidates[start:start + 32]):
            selected = ranking[:top_k]
            if len(selected) != top_k or len(set(ranking)) != len(ranking):
                raise ValueError("Reranking candidate lists have an invalid size/duplicates")
            qs.extend([qid] * len(selected))
            ps.extend(selected)
            sizes.append(len(selected))
        scores = []
        for pair_start in range(0, len(ps), batch_size):
            inputs = tokens.pairs(qs[pair_start:pair_start + batch_size], ps[pair_start:pair_start + batch_size], device)
            with torch.inference_mode(), mixed_precision(device, precision):
                values = model(**inputs)
            scores.extend(values.float().cpu().tolist())
        offset = 0
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite reranking scores")
        for ranking, size in zip(candidates[start:start + 32], sizes):
            local = scores[offset:offset + size]
            order = sorted(range(size), key=lambda i: (-local[i], i))
            results.append([ranking[i] for i in order] + ranking[size:])
            offset += size
        if progress:
            progress(min(start + 32, len(query_ids)), len(query_ids))
    return results
