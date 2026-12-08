import pytest

from eval.memory import MIB, growth_per_minute


def test_growth_per_minute_fits_the_slope_and_intercept():
    minutes = [1.0, 2.0, 3.0, 5.0]
    allocated = [int((1000 + 21 * m) * MIB) for m in minutes]
    slope, intercept = growth_per_minute(minutes, allocated)
    assert slope == pytest.approx(21.0)
    assert intercept == pytest.approx(1000.0)


def test_probe_pushes_a_frame_and_a_reply_decision_every_second(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from eval import memory

    pushed = []

    class Session:
        def push_preprocessed_frame(self, frame, t):
            pushed.append(t)

        def generate(self):
            return ""

    baseline = SimpleNamespace(
        vision=SimpleNamespace(preprocess=lambda frame: frame), new_session=lambda cell: Session()
    )
    monkeypatch.setitem(memory.BASELINES, "dummy", "dummy:Dummy")
    monkeypatch.setattr(memory, "load_baseline", lambda name: baseline)
    monkeypatch.setattr(memory.torch.cuda, "reset_peak_memory_stats", lambda: None)
    peaks = iter([(1000 + 21 * m) * MIB for m in (1, 2)])
    monkeypatch.setattr(memory.torch.cuda, "max_memory_allocated", lambda: next(peaks))
    memory.probe("dummy", str(tmp_path / "out.json"), minutes=2)
    result = json.loads((tmp_path / "out.json").read_text())
    assert pushed == [float(t) for t in range(120)]
    assert result["mib_per_minute"] == pytest.approx(21.0)


def test_aura_cannot_be_probed(tmp_path):
    from eval import memory

    with pytest.raises(ValueError, match="vLLM"):
        memory.probe("aura", str(tmp_path / "out.json"))
