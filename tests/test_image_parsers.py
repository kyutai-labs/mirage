import json
from pathlib import Path

from eval.cells import CELLS
from eval.score import image_parsers as p
from eval.score.images import ROWS


def test_counting_reads_the_first_number():
    assert p.count_hit("There are 3 dogs.", "3") == 1
    assert p.count_hit("Three.", "3") == 1
    assert p.count_hit("no idea", "3") == 0
    assert p.count_hit("收到，我会留意，等有答案时第一时间告诉你。", "1") == 0


def test_option_letter_must_be_the_answer_or_open_with_it():
    assert p.option_letter_hit("B", "B") == 1
    assert p.option_letter_hit("(b)", "B") == 1
    assert p.option_letter_hit("Answer: C", "C") == 1
    assert p.option_letter_hit("C. the moon", "C") == 1
    assert p.option_letter_hit("It is C", "C") == 0


def test_relaxed_correctness():
    assert p.relaxed_hit("10.2", ["10"]) == 1
    assert p.relaxed_hit("11", ["10"]) == 0
    assert p.relaxed_hit("Blue.", ["blue"]) == 1
    assert p.relaxed_hit("0", ["0"]) == 1


def test_ocrbench_contains_an_accepted_answer():
    assert p.ocrbench_hit("It says CENTRE here", ["centre"], "IIIT5K") == 1
    assert p.ocrbench_hit("x ^ 2", ["x^2"], "HME100k") == 1
    assert p.ocrbench_hit("nothing", ["centre"], "IIIT5K") == 0


def test_realworldqa_option_text_counts_as_its_letter():
    question = "Which way?\n\nA. Left\nB. Right\nPlease answer directly with only the letter."
    assert p.realworldqa_hit("B", "B", question) == 1
    assert p.realworldqa_hit("(B)", "B", question) == 1
    assert p.realworldqa_hit("Right", "B", question) == 1
    assert p.realworldqa_hit("Left", "B", question) == 0


def test_textvqa_soft_accuracy():
    answers = ["dakota"] * 3 + ["other"] * 7
    assert p.textvqa_hit("Dakota", answers) == 0.9
    assert p.textvqa_hit("none", answers) == 0


def test_query_files_are_the_rows_of_their_dataset():
    for cell, rows in ROWS.items():
        queries = [json.loads(line) for line in (Path("eval/queries") / CELLS[cell].queries).open()]
        assert [q["image"] for q in queries] == list(range(rows))
        assert all(q["sample_id"] == str(q["image"]) and q["drive"] == "prompted" for q in queries)
