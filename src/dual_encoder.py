"""Shared-weight supervised retrieval with independent query/product encoders."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .dense import configure_local_hf, masked_mean_pool


def single_inputs(tokens, kind, identifiers, device):
    if kind == "query":
        lookup, values, lengths = tokens.query_index, tokens.queries, tokens.query_lengths
    elif kind == "product":
        lookup, values, lengths = tokens.item_index, tokens.products, tokens.product_lengths
    else:
        raise ValueError("Unknown encoding kind")
    rows = []
    for identifier in identifiers:
        position = lookup[identifier]
        rows.append([tokens.cls_token_id] + values[position, :lengths[position]].tolist() + [tokens.sep_token_id])
    width = ((max(map(len, rows)) + 7) // 8) * 8
    ids = np.full((len(rows), width), tokens.pad_token_id, dtype=np.int64)
    mask = np.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, :len(row)], mask[i, :len(row)] = row, 1
    return {"input_ids": torch.as_tensor(ids, device=device),
            "attention_mask": torch.as_tensor(mask, device=device),
            "token_type_ids": torch.zeros_like(torch.as_tensor(ids, device=device))}


class DualEncoder(nn.Module):
    def __init__(self, model_name, revision, hf_cache, gradient_checkpointing=True, backbone=None):
        super().__init__()
        if backbone is None:
            configure_local_hf(hf_cache)
            from transformers import AutoModel
            backbone = AutoModel.from_pretrained(model_name, revision=revision,
                                                 cache_dir=str(hf_cache.resolve() / "hub"), trust_remote_code=False)
        self.backbone = backbone
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, inputs, chunk_size=16):
        result = []
        for start in range(0, len(inputs["input_ids"]), chunk_size):
            local = {key: value[start:start + chunk_size] for key, value in inputs.items()}
            hidden = self.backbone(**local).last_hidden_state
            result.append(F.normalize(masked_mean_pool(hidden, local["attention_mask"]), dim=1))
        return torch.cat(result)


def contrastive_loss(queries, documents, gold_ids, document_ids, temperature=.05):
    if not 0 < temperature or len(documents) != len(document_ids) or len(queries) != len(gold_ids):
        raise ValueError("Invalid contrastive inputs")
    count = len(queries)
    if document_ids[:count] != gold_ids:
        raise ValueError("Positive documents must be first, in query order")
    scores = queries.float() @ documents.float().T / temperature
    targets = torch.arange(count, device=scores.device)
    duplicate = torch.tensor([[item == gold for item in document_ids] for gold in gold_ids], device=scores.device)
    duplicate[targets, targets] = False
    # A duplicate occurrence of a positive ID is never treated as a negative.
    forward = F.cross_entropy(scores.masked_fill(duplicate, -1e4), targets)
    reverse_scores = documents[:count].float() @ queries.float().T / temperature
    reverse_duplicate = torch.tensor([[a == b for b in gold_ids] for a in gold_ids], device=scores.device)
    reverse_duplicate[targets, targets] = False
    reverse = F.cross_entropy(reverse_scores.masked_fill(reverse_duplicate, -1e4), targets)
    return .5 * (forward + reverse)


def encode_records(model, tokens, kind, records, id_field, device, precision, batch_size=64, progress=None):
    from .cross_encoder import mixed_precision
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            identifiers = [row[id_field] for row in records[start:start + batch_size]]
            inputs = single_inputs(tokens, kind, identifiers, device)
            with mixed_precision(device, precision):
                result = model(inputs, batch_size)
            outputs.append(result.float().cpu().numpy())
            if progress:
                progress(min(start + batch_size, len(records)), len(records))
    return np.concatenate(outputs)
