"""Prefetch and offline workers must agree about complete pinned snapshots."""

from fnmatch import fnmatch

import pytest

from competition.rlvr import model_cache
from competition.rlvr.policy_config import MODEL, REVISION


def test_complete_public_prefetch_repairs_incomplete_offline_snapshot(monkeypatch, tmp_path):
    # Reproduce the observed Hub completeness contract without downloading model weights.
    repository = {"config.json", "model.safetensors", ".gitattributes", "LICENSE", "README.md"}
    cached = {"config.json", "model.safetensors"}

    def download(model, **kwargs):
        assert model == MODEL and kwargs["revision"] == REVISION
        assert kwargs["token"] is False
        if kwargs["local_files_only"]:
            if cached != repository:
                raise RuntimeError("incomplete snapshot")
        else:
            patterns = kwargs.get("allow_patterns", ["*"])
            cached.update(name for name in repository if any(fnmatch(name, pattern) for pattern in patterns))
        return str(tmp_path / REVISION)

    monkeypatch.setattr(model_cache, "snapshot_download", download)
    monkeypatch.setenv("HF_TOKEN", "must-not-attach-to-public-model-download")
    with pytest.raises(RuntimeError, match="incomplete snapshot"):
        model_cache.pinned_snapshot(tmp_path, local_files_only=True)
    online = model_cache.pinned_snapshot(tmp_path, local_files_only=False)
    assert cached == repository
    assert model_cache.pinned_snapshot(tmp_path, local_files_only=True) == online


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
