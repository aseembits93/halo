"""Unprivileged contour endpoint; only the supervisor grades or times requests."""

import argparse
import contextlib
import importlib.util
import socket
import traceback
from importlib import import_module

import torch
from bench_common.launcher import announce_runtime
from bench_common.policy import SubmissionPolicyError
from bench_common.tensors import tensor_from_description
from bench_common.wire import receive, send

from .policy import guarded, submission_guard
from .verify import unpack_gpu_output


def load(path):
    spec = importlib.util.spec_from_file_location("submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "find_contours", None)):
        raise ValueError("submission must define find_contours(mask)")
    return module.find_contours


def serve(sock, implementation, kind):
    torch.set_num_threads(1)
    announce_runtime(sock)
    if kind == "baseline":
        fn = import_module("contour_bench.reference").find_contours
    elif kind == "agent":
        with submission_guard():
            fn = load(implementation)
        fn = guarded(fn)
    else:
        fn = load(implementation)
    torch.cuda.synchronize()
    send(sock, {"ready": True})
    mask = None
    with torch.inference_mode():
        while True:
            request, descriptors = receive(sock)
            if request["op"] == "close":
                return
            if request["op"] == "prepare":
                mask = None
                mask = tensor_from_description(request["x"], descriptors)
                torch.cuda.synchronize()
                send(sock, {"ready": True})
            elif request["op"] == "run":
                try:
                    label = request.get("profile_label")
                    if label:
                        torch.cuda.synchronize()
                        torch.cuda.nvtx.range_push(label)
                    try:
                        output = fn(mask)
                        if label:
                            torch.cuda.synchronize()
                    finally:
                        if label:
                            torch.cuda.nvtx.range_pop()
                    if kind != "baseline":
                        output = unpack_gpu_output(output, mask)
                    descriptions, payloads = [], []
                    for tensor in output:
                        # NumPy emits the same int32 bytes and handles empty arrays
                        # whose last stride is zero; dtype-reinterpreting those
                        # tensors with view(uint8) raises even after contiguous().
                        raw = tensor.detach().contiguous().cpu().numpy().tobytes()
                        descriptions.append(
                            {
                                "shape": list(tensor.shape),
                                "dtype": "int32",
                                "device": tensor.device.type,
                                "bytes": len(raw),
                            }
                        )
                        payloads.append(raw)
                    torch.cuda.synchronize()
                    send(sock, {"outputs": descriptions})
                    for raw in payloads:
                        sock.sendall(raw)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {str(exc)[:2000]}"
                    try:
                        if torch.cuda.is_initialized():
                            torch.cuda.synchronize()
                    except Exception as sync_error:
                        error += f"; CUDA synchronization: {sync_error}"
                    send(sock, {"error": error, "policy_violation": isinstance(exc, SubmissionPolicyError)})
            else:
                raise ValueError("unknown operation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--implementation", required=True)
    parser.add_argument("--kind", required=True)
    args = parser.parse_args()
    sock = socket.socket(fileno=args.fd)
    try:
        serve(sock, args.implementation, args.kind)
    except Exception as exc:
        traceback.print_exc()
        error = f"{type(exc).__name__}: {str(exc)[:2000]}"
        try:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
        except Exception as sync_error:
            error += f"; CUDA synchronization: {sync_error}"
        with contextlib.suppress(OSError):
            send(sock, {"error": error, "policy_violation": isinstance(exc, SubmissionPolicyError)})
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
