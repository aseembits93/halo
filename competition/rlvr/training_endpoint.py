"""Untrusted single-tensor CUDA endpoint; no cases, references, seeds, rewards, or timers."""

import argparse
import contextlib
import importlib.util
import os
import socket
import traceback

import torch
from bench_common.launcher import announce_runtime
from bench_common.policy import SubmissionPolicyError, submission_guard
from bench_common.tensors import tensor_from_description
from bench_common.wire import receive, send

ENTRYPOINTS = frozenset({"row_sum", "cross_dilate", "affine_transform", "row_total"})
MAX_OUTPUT_BYTES = 4 * 1024**2


def load(implementation):
    spec = importlib.util.spec_from_file_location("submission", implementation)
    module = importlib.util.module_from_spec(spec)
    with submission_guard():
        spec.loader.exec_module(module)
    if not any(callable(getattr(module, name, None)) for name in ENTRYPOINTS):
        raise ValueError("Submission must define the requested training callable")
    return module


def output_payload(result):
    """Expose tensor metadata and bytes only; the supervisor decides correctness."""
    if not isinstance(result, torch.Tensor):
        raise ValueError("Return one tensor")
    count = result.numel() * result.element_size()
    if count > MAX_OUTPUT_BYTES:
        raise ValueError("Output exceeds the bounded transport envelope")
    description = {
        "shape": list(result.shape),
        "dtype": str(result.dtype).removeprefix("torch."),
        "device": result.device.type,
        "device_index": result.device.index,
        "contiguous": result.is_contiguous(),
        "bytes": count,
    }
    # Preserve the original contiguity flag before making a transport-only CPU copy.
    raw = result.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return description, raw


def error_frame(error):
    text = f"{type(error).__name__}: {str(error)[:2000]}"
    try:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception as sync_error:
        text += f"; CUDA synchronization: {sync_error}"
    return {"error": text[:4000], "policy_violation": isinstance(error, SubmissionPolicyError)}


def serve(sock, implementation, kind):
    if kind != "agent":
        raise ValueError("Training endpoints execute candidates only")
    torch.set_num_threads(1)
    announce_runtime(sock)
    module = load(implementation)
    torch.cuda.synchronize()
    send(sock, {"ready": True})
    x = function = None
    with torch.inference_mode():
        while True:
            request, descriptors = receive(sock)
            try:
                if request.get("op") == "close":
                    return
                if request.get("op") == "prepare":
                    if set(request) != {"op", "x", "entrypoint"} or request["entrypoint"] not in ENTRYPOINTS:
                        raise ValueError("Invalid training input request")
                    x = None
                    x = tensor_from_description(request["x"], descriptors)
                    function = getattr(module, request["entrypoint"], None)
                    if x is None or not callable(function):
                        raise ValueError("Missing input tensor or requested training callable")
                    if descriptors:
                        raise ValueError("Unexpected input file descriptors")
                    torch.cuda.synchronize()
                    send(sock, {"ready": True})
                elif request.get("op") == "run":
                    if set(request) != {"op"} or descriptors or function is None or x is None:
                        raise ValueError("Invalid training call request")
                    try:
                        with submission_guard():
                            result = function(x)
                        if x.is_cuda:
                            torch.cuda.synchronize(x.device)
                        description, payload = output_payload(result)
                        send(sock, {"outputs": [description]})
                        sock.sendall(payload)
                    except Exception as error:
                        send(sock, error_frame(error))
                else:
                    raise ValueError("Unknown training operation")
            finally:
                for descriptor in descriptors:
                    os.close(descriptor)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--implementation", required=True)
    parser.add_argument("--kind", required=True)
    args = parser.parse_args()
    with socket.socket(fileno=args.fd) as sock:
        try:
            serve(sock, args.implementation, args.kind)
        except Exception as error:
            traceback.print_exc()
            with contextlib.suppress(OSError):
                send(sock, error_frame(error))
            raise SystemExit(1) from None


if __name__ == "__main__":
    main()
