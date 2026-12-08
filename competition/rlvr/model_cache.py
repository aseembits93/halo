"""Use the same complete, public, immutable model snapshot online and offline."""

from pathlib import Path

from huggingface_hub import snapshot_download

from competition.rlvr.policy_config import MODEL, REVISION


def pinned_snapshot(cache_dir: str | Path | None, *, local_files_only: bool) -> str:
    """Prefetch every repository file, or require that exact full snapshot in the offline worker."""
    # Recent Hub versions check full-snapshot completeness for offline unfiltered reads.
    # Filtering out README/LICENSE/.gitattributes during prefetch violates that contract.
    # This pinned model is public: never attach the supervisor's credential to its download.
    return snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=cache_dir,
        token=False,
        local_files_only=local_files_only,
    )
