"""Rebuild supervisor-provided CPU or CUDA IPC tensor views."""

import os

import torch


def tensor_from_description(description, descriptors):
    if description is None:
        return None
    if description["device"] == "cuda":
        values = description["storage"]
        torch.cuda.set_device(values[0])
        if values[1] is None and values[2] == 0:
            storage = torch.UntypedStorage(0, device=description["device"])
        else:
            for i in (1, 4, 6):
                values[i] = bytes.fromhex(values[i])
            storage = torch.UntypedStorage._new_shared_cuda(*values)
    else:
        fd = descriptors.pop(0)
        try:
            storage = torch.UntypedStorage._new_shared_fd_cpu(fd, description["storage_bytes"])
        finally:
            os.close(fd)
    tensor = torch.empty(0, dtype=getattr(torch, description["dtype"]), device=description["device"])
    return tensor.set_(storage, description["offset"], description["shape"], description["stride"])
