"""The trusted diagnostic reports opaque metadata without exposing handles."""

import socket
import struct

import pytest

from competition.rlvr.cuda_ipc_probe import FRAME_LIMIT, counter_path, read_frame, storage_summary


def test_storage_summary_preserves_empty_fields_without_serializing_handles():
    result = storage_summary([0, b"opaque-cuda-handle", 0, 0, None, 0, None, False])
    assert result[1] == {"type": "bytes", "bytes": 18}
    assert result[4] == {"type": "NoneType", "value": None}
    assert result[7] == {"type": "bool", "value": False}


@pytest.mark.parametrize("name", [None, b"/tmp/torch_counter", b"torch_../token", b"/torch_/../token"])
def test_counter_grants_cannot_escape_dev_shm(name):
    with pytest.raises(ValueError):
        counter_path(name)


def test_framed_response_rejects_oversized_payload_before_reading_it():
    left, right = socket.socketpair()
    try:
        right.sendall(struct.pack("!I", FRAME_LIMIT + 1))
        with pytest.raises(ValueError, match="frame length"):
            read_frame(left)
    finally:
        left.close()
        right.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
