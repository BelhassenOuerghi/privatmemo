import json

import numpy as np
import pytest

from ranker.data import TEXT_ONLY, WITH_SPEAKER, is_present, load

COLUMNS = ["label", "model", "hashing", "bm25", "recency", "age_days", "position"]


def write(folder, presentation, questions, rows, said=None):
    """A small feature file as the exporter writes it."""
    values = np.arange(rows * len(COLUMNS), dtype="<f4")
    values.tofile(folder / f"locomo-{presentation}.f32")
    (folder / f"locomo-{presentation}.json").write_text(
        json.dumps(
            {
                "dataset": "locomo",
                "revision": "abc",
                "presentation": said or presentation,
                "columns": COLUMNS,
                "rows": rows,
                "questions": questions,
            }
        )
    )


QUESTIONS = [
    {"id": "a#1", "conversation": "a", "category": 4, "start": 0, "count": 3},
    {"id": "a#2", "conversation": "a", "category": 5, "start": 3, "count": 3},
    {"id": "b#1", "conversation": "b", "category": 1, "start": 6, "count": 2},
]


def test_a_feature_file_is_read_as_one_row_per_question_and_turn(tmp_path):
    write(tmp_path, WITH_SPEAKER, QUESTIONS, 8)
    features = load(tmp_path, WITH_SPEAKER)
    assert len(features) == 3
    assert features.values.shape == (8, len(COLUMNS))
    assert features.column("model").tolist() == [1 + 7 * row for row in range(8)]
    assert features.conversations.tolist() == ["a", "a", "b"]
    assert features.categories.tolist() == [4, 5, 1]
    assert features.revision == "abc" and features.presentation == WITH_SPEAKER
    # The rows of the questions of one conversation.
    assert features.rows_of(features.conversations == "b").tolist() == [False] * 6 + [True] * 2


def test_both_presentations_have_to_be_there(tmp_path):
    assert not is_present(tmp_path)
    write(tmp_path, WITH_SPEAKER, QUESTIONS, 8)
    assert not is_present(tmp_path)
    write(tmp_path, TEXT_ONLY, QUESTIONS, 8)
    assert is_present(tmp_path)


def test_a_file_of_the_other_presentation_is_refused(tmp_path):
    write(tmp_path, WITH_SPEAKER, QUESTIONS, 8, said=TEXT_ONLY)
    with pytest.raises(ValueError, match="asked for 'speaker'"):
        load(tmp_path, WITH_SPEAKER)


@pytest.mark.parametrize(
    ("questions", "rows", "message"),
    [
        (QUESTIONS, 9, "expected 9 rows"),
        # A gap, an overlap, and a question without turns: the layout everything else relies on.
        ([QUESTIONS[0], {**QUESTIONS[1], "start": 4}, QUESTIONS[2]], 8, "not contiguous"),
        ([QUESTIONS[0], {**QUESTIONS[1], "start": 2}, QUESTIONS[2]], 8, "not contiguous"),
        ([QUESTIONS[0], {**QUESTIONS[1], "count": 0}, QUESTIONS[2]], 8, "not contiguous"),
        (QUESTIONS[:2], 8, "account for 6 rows of 8"),
    ],
)
def test_a_file_whose_layout_is_not_what_the_code_relies_on_is_refused(tmp_path, questions, rows, message):
    write(tmp_path, WITH_SPEAKER, questions, 8)
    meta = json.loads((tmp_path / "locomo-speaker.json").read_text())
    meta["rows"] = rows
    (tmp_path / "locomo-speaker.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=message):
        load(tmp_path, WITH_SPEAKER)
