from eval import table


def test_columns_of_the_paper_cells_give_table1():
    """The rounded cells of the paper, through the combination rules, give every column of its
    Table 1 (Avg, RIVER, PVQA and VMME included), for the 12 rows."""
    paper = table.paper_table1()
    for model, cells in table.paper_cells().items():
        got = {c: None if v is None else float(v) for c, v in table.columns(cells).items()}
        assert got == paper[model], model


def test_a_missing_cell_leaves_its_columns_empty():
    cells = dict(table.paper_cells()["qwen3_5_9b"])
    del cells["pvqa_tv"]
    got = table.columns(cells)
    assert got["PVQA"] is None and got["Avg proactive"] is None
    assert got["RIVER"] is not None and got["Avg grounding"] is not None


def test_halves_round_up():
    assert str(table.round_half_up(38.15)) == "38.2"
    assert str(table.round_half_up(0.05)) == "0.1"
    # at metric scale: 100 * 0.0045 is 0.44999999999999996 as a float
    assert str(table.round_half_up(100 * 0.0045)) == "0.5"
    assert str(table.round_half_up(100 * 0.4225)) == "42.3"


def test_full_tables_split_the_cells_of_their_columns():
    rows = {"moss_vl_rt": table.paper_cells()["moss_vl_rt"]}
    proactive = table.markdown(rows, paper=True, table="full_proactive").splitlines()
    assert proactive[0] == (
        "| Model | | SB-PA | RIVER S | RIVER M | RIVER | PA | PVQA web | PVQA ego | PVQA TV"
        " | PVQA VAD | PVQA | Avg |"
    )
    values = "19.2 | 42.8 | 20.9 | 31.9 | 55.0 | 54.1 | 40.3 | 50.2 | 26.3 | 42.7 | 37.2"
    assert proactive[2] == f"| MOSS-VL-RT 11B | this code | {values} |"
    assert proactive[3] == f"| | paper | {values} |"
    video = table.markdown(rows, table="full_video").splitlines()
    assert "VMME S | VMME M | VMME L | VMME" in video[0]
    assert len(video) == 3


def test_read_runs_scores_each_cell_with_its_metric(tmp_path):
    run = tmp_path / "mirage_eval_cell=river_instant_short_model=moss_vl_rt"
    run.mkdir()
    (run / "river_instant_short.metrics.json").write_text(
        '{"cell": "river_instant_short", "strict localisation": 0.428, "rows": 10}'
    )
    assert table.read_runs(tmp_path) == {"moss_vl_rt": {"river_instant_short": 42.8}}
