import importlib.util
import sys
import types
from pathlib import Path

import pytest

from mirage import model


def _stop_after_config(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record the folder :func:`mirage.model.load_model` reads, and stop there."""
    seen: list[Path] = []

    def load(path: Path) -> None:
        seen.append(path.parent)
        raise RuntimeError("stop")

    monkeypatch.setattr(model.MirageConfig, "load", staticmethod(load))
    return seen


def test_repo_id_is_downloaded(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        model, "snapshot_download", lambda repo, **kwargs: calls.append(repo) or str(tmp_path)
    )
    seen = _stop_after_config(monkeypatch)
    with pytest.raises(RuntimeError):
        model.load_model("kyutai/mirage-Qwen3.5-4B")
    assert calls == ["kyutai/mirage-Qwen3.5-4B"]
    assert seen == [tmp_path]


def test_local_dir_is_not_downloaded(monkeypatch, tmp_path):
    def fail(repo: str) -> str:
        raise AssertionError(f"unexpected download of {repo}")

    monkeypatch.setattr(model, "snapshot_download", fail)
    seen = _stop_after_config(monkeypatch)
    with pytest.raises(RuntimeError):
        model.load_model(tmp_path)
    assert seen == [tmp_path]


def _evaluate():
    """Import ``sweeps/evaluate.py``, with a stub of launcheon if it is not installed."""
    if importlib.util.find_spec("launcheon") is None:
        stub = types.ModuleType("launcheon")
        stub.SlurmExperimentGrid = object
        sys.modules.setdefault("launcheon", stub)
    path = Path(__file__).parents[1] / "sweeps" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluate_uses_repo_ids_unless_checkpoints_are_local(monkeypatch):
    evaluate = _evaluate()
    monkeypatch.delenv("MIRAGE_CHECKPOINTS", raising=False)
    for short, repo in evaluate.MODELS.items():
        assert evaluate.checkpoint(short) == repo
        assert repo.startswith("kyutai/mirage-")

    monkeypatch.setenv("MIRAGE_CHECKPOINTS", "/somewhere/ckpts")
    assert evaluate.checkpoint("qwen3_5_4b") == "/somewhere/ckpts/qwen3_5_4b"


def test_missing_local_path_is_not_sent_to_the_hub(monkeypatch):
    """A path that does not exist raises instead of being taken for a repo id."""
    monkeypatch.setattr(model, "snapshot_download", lambda *args, **kwargs: pytest.fail("hub"))
    for path in ["/no/such/checkpoint", "./ckpt", "ckpts/run/x", "checkpoint"]:
        with pytest.raises(FileNotFoundError):
            model.load_model(path, device="cpu")
