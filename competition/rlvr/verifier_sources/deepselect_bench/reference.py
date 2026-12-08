"""The single FP32 reference: FlashInfer TopK with the DeepSelect output contract."""

from functools import lru_cache
from importlib import import_module

import torch

from .inputs import INDEX_FILL

REFERENCE_VERSION = "fp32-flashinfer-topk-v1"
FLASHINFER_VERSION = "0.7.6"


@lru_cache(maxsize=1)
def _flashinfer():
    # Keep CPU oracle/report tools and case listing independent of CUDA imports.
    flashinfer = import_module("flashinfer")
    if flashinfer.__version__ != FLASHINFER_VERSION:
        raise RuntimeError(f"reference requires flashinfer-python=={FLASHINFER_VERSION}")
    return flashinfer


def topk(x, k, *, sorted=False, sorted_index=False, return_value=True, indices_type=torch.int64, end=None):
    if x.dtype != torch.float32:
        raise TypeError("only float32 input is supported")
    if not 1 <= k <= 4096 or (sorted and (sorted_index or not return_value)):
        raise ValueError("invalid TopK contract")
    if indices_type not in (torch.int32, torch.int64):
        raise TypeError("indices must be int32 or int64")
    if not x.is_cuda:
        raise ValueError("the FlashInfer reference requires CUDA; the correctness oracle runs on CPU")
    batch, width = x.shape
    if width == 0 or batch == 0:
        indices = torch.full((batch, k), INDEX_FILL, dtype=indices_type, device=x.device)
        values = torch.full((batch, k), -torch.inf, dtype=x.dtype, device=x.device) if return_value else None
        return values, indices
    # FlashInfer's native dense and ragged radix paths require contiguous rows.
    scores = x.contiguous()
    flashinfer = _flashinfer()
    if end is None:
        count = min(k, width)
        values, indices = flashinfer.top_k(scores, count, sorted=sorted)
        if k > width:
            indices = torch.cat(
                (indices, torch.full((batch, k - width), INDEX_FILL, dtype=indices.dtype, device=x.device)), 1
            )
            values = torch.cat((values, torch.full((batch, k - width), -torch.inf, dtype=x.dtype, device=x.device)), 1)
    else:
        offsets = torch.zeros(batch, dtype=torch.int32, device=x.device)
        indices = flashinfer.top_k_ragged_transform(scores, offsets, end, k)
        valid = indices >= 0
        values = (
            scores.gather(1, indices.clamp_min(0).long()).masked_fill(~valid, -torch.inf) if return_value else None
        )
        indices = indices.masked_fill(~valid, INDEX_FILL)
        if sorted:
            # Stable sort preserves valid -inf before the padded -inf suffix.
            values, order = torch.sort(values, dim=1, descending=True, stable=True)
            indices = indices.gather(1, order)
    if sorted_index:
        indices, order = torch.sort(indices, dim=1)
        if return_value:
            values = values.gather(1, order)
    return (values if return_value else None), indices.to(indices_type)
