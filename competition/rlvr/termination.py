"""Graceful supervisor cancellation that preserves Python cleanup blocks."""

import signal
from contextlib import contextmanager


@contextmanager
def cleanup_on_termination():
    """Convert SIGTERM to SystemExit and defer repeated termination until cleanup finishes."""

    def terminate(number, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + number)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
