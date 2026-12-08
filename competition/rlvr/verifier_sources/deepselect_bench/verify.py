import torch

from .inputs import INDEX_FILL


class VerificationError(AssertionError):
    pass


def require(condition, message):
    if not bool(condition):
        raise VerificationError(message)


def verify_output(
    x, k, output, *, end=None, sorted=False, sorted_index=False, return_value=True, indices_type=torch.int64
):
    """Check semantics, never exact tie indices. No candidate code is used as the oracle."""
    require(isinstance(output, tuple) and len(output) == 2, "return a (values, indices) tuple")
    values, indices = output
    shape = (x.shape[0], k)
    require(isinstance(indices, torch.Tensor), "indices must be a tensor")
    require(indices.shape == shape, "wrong index shape")
    require(indices.dtype == indices_type, "wrong index dtype")
    require(indices.device == x.device, "wrong index device")
    if return_value:
        require(isinstance(values, torch.Tensor), "values must be a tensor")
        require(values.shape == shape and values.dtype == x.dtype, "wrong value shape or dtype")
        require(values.device == x.device, "wrong value device")
    else:
        require(values is None, "return_value=False must return None for values")

    # Validation happens off the timing path. CPU checks also avoid GPU out-of-range gathers.
    source = x.detach().cpu().float()
    idx = indices.detach().cpu().long()
    val = values.detach().cpu().float() if values is not None else None
    lengths = end.cpu().tolist() if end is not None else [x.shape[1]] * x.shape[0]
    for row, length in enumerate(lengths):
        take = min(k, length)
        chosen = idx[row, :take]
        require(((chosen >= 0) & (chosen < length)).all(), f"row {row}: index outside valid range")
        require(chosen.unique().numel() == take, f"row {row}: duplicate indices")
        require((idx[row, take:] == INDEX_FILL).all(), f"row {row}: wrong index padding")
        gathered = source[row, chosen]
        if take:
            # Exact O(n) oracle: every value strictly above the selected minimum
            # must have been selected. Together with unique, valid k indices,
            # this proves TopK membership while allowing arbitrary cutoff ties.
            cutoff = gathered.min()
            require(
                int((source[row, :length] > cutoff).sum()) == int((gathered > cutoff).sum()),
                f"row {row}: not the top-k multiset",
            )
        if val is not None:
            require(torch.equal(val[row, :take], gathered), f"row {row}: values do not match input indices")
            require(torch.isneginf(val[row, take:]).all(), f"row {row}: wrong value padding")
        if sorted:
            require((gathered[:-1] >= gathered[1:]).all(), f"row {row}: values not descending")
        if sorted_index:
            require((chosen[:-1] < chosen[1:]).all(), f"row {row}: indices not ascending")


def checked_call(fn, x, k, kwargs):
    # A private snapshot keeps the oracle independent of input mutations.
    original = x.clone()
    original_end = kwargs["end"].clone() if kwargs["end"] is not None else None
    output = fn(x, k, **kwargs)
    require(torch.equal(x, original), "input mutated")
    if original_end is not None:
        require(torch.equal(kwargs["end"], original_end), "end mutated")
    verify_output(original, k, output, **{**kwargs, "end": original_end})
    return output
