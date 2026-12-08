import json

from eval.score.__main__ import main


def test_timing_grid_scores_a_decoded_reply_on_its_nominal_second(tmp_path):
    """A reply decoded at 111.98 is the reply to second 112: the default score hits an event
    window starting at 112, the decoded-time score (``*_decoded``) misses it."""
    data = tmp_path / "data" / "OmniMMI"
    data.mkdir(parents=True)
    (data / "proactive_alerting.json").write_text(json.dumps([{"answer": [112, 130]}]))
    predictions = tmp_path / "omnimmi_pa.jsonl"
    row = {"sample_id": "pa/0", "emissions": [{"t": 111.98, "text": "alert"}]}
    predictions.write_text(json.dumps(row) + "\n")

    main("omnimmi_pa", str(predictions), str(tmp_path / "data"))

    metrics = json.loads((tmp_path / "omnimmi_pa.metrics.json").read_text())
    assert metrics["accuracy"] == 1.0
    assert metrics["accuracy_decoded"] == 0.0


def test_timing_grid_drops_only_the_first_second_on_the_nominal_grid(tmp_path):
    """The OmniMMI filter ignores alerts of the first second: a reply decoded at 0.98 is the
    second 1 and counts, a reply decoded at 0.4 is the second 0 and is dropped."""
    data = tmp_path / "data" / "OmniMMI"
    data.mkdir(parents=True)
    (data / "proactive_alerting.json").write_text(json.dumps([{"answer": [0, 10]}]))
    predictions = tmp_path / "omnimmi_pa.jsonl"
    row = {"sample_id": "pa/0", "emissions": [{"t": 0.4, "text": "alert"}]}
    predictions.write_text(json.dumps(row) + "\n")
    main("omnimmi_pa", str(predictions), str(tmp_path / "data"))
    assert json.loads((tmp_path / "omnimmi_pa.metrics.json").read_text())["accuracy"] == 0.0

    row = {"sample_id": "pa/0", "emissions": [{"t": 0.98, "text": "alert"}]}
    predictions.write_text(json.dumps(row) + "\n")
    main("omnimmi_pa", str(predictions), str(tmp_path / "data"))
    assert json.loads((tmp_path / "omnimmi_pa.metrics.json").read_text())["accuracy"] == 1.0
