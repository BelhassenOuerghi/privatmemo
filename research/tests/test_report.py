import json
from pathlib import Path

import pytest

from ranker.__main__ import OUTPUT, check, differences, files, largest_difference
from ranker.data import DEFAULT_FOLDER, TEXT_ONLY, WITH_SPEAKER, is_present, load
from ranker.rankers import BM25, FUSION, HAND_SET_NAME, HASHING, MODEL, SUM
from ranker.report import EDGE, LEARNED, compute, render, verdict, weights_file

REPOSITORY = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def made_up():
    from conftest import make_features

    return compute(make_features(), make_features(model_signal=0.5, presentation=TEXT_ONLY))


def test_the_results_are_plain_data_and_the_report_is_built_from_them_alone(made_up):
    assert json.loads(json.dumps(made_up)) == made_up
    text = render(made_up)
    assert render(json.loads(json.dumps(made_up))) == text
    for heading in (
        "## Read this first",
        "## The comparisons",
        "## The weights the app sets by hand, learned",
        "## Without the speaker's name",
        "## Other settings",
        "## Checks",
        "## What this shows, and what it does not",
    ):
        assert heading in text


def test_both_presentations_are_evaluated_with_the_same_comparisons(made_up):
    for presentation in (WITH_SPEAKER, TEXT_ONLY):
        part = made_up[presentation]
        assert {LEARNED, BM25, SUM, FUSION, MODEL, HASHING, HAND_SET_NAME} == set(part["methods"])
        assert set(part["against"]) == {BM25, SUM, HAND_SET_NAME}
        assert LEARNED in part["against"][SUM] and SUM in part["against"][BM25]
        assert set(part["weights"]["all_conversations"]) == {"bm25", "model", "hashing", "recency"}
    assert len(made_up["seeds"]) == len(made_up["setup"]["seeds"])


def test_the_weights_file_says_what_the_weights_are_and_that_they_are_not_for_commercial_use(made_up):
    weights = weights_file(made_up)
    assert weights["weights"] == made_up[WITH_SPEAKER]["weights"]["all_conversations"]
    assert "Non-commercial use only" in weights["licence"]
    assert "Non-commercial use only" in render(made_up)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0.02, 0.08, "ahead"),
        (-0.08, -0.02, "behind"),
        (-0.03, 0.04, "level"),
        # Within half a point of zero, on either side: not called either way.
        (0.002, 0.05, "edge"),
        (-0.002, 0.05, "edge"),
        (-0.05, 0.004, "edge"),
        (-0.05, -0.004, "edge"),
    ],
)
def test_a_difference_is_only_called_when_its_interval_is_clear_of_zero(low, high, expected):
    assert verdict({"mean": (low + high) / 2, "low": low, "high": high}) == expected


def test_a_recomputed_result_may_differ_a_little_but_not_much():
    committed = {
        "speaker": {"methods": {"BM25": {"10": {"mean": 0.521}}}, "weights": {"all": {"bm25": 0.73}}}
    }
    close = {"speaker": {"methods": {"BM25": {"10": {"mean": 0.523}}}, "weights": {"all": {"bm25": 0.745}}}}
    far = {"speaker": {"methods": {"BM25": {"10": {"mean": 0.531}}}, "weights": {"all": {"bm25": 0.78}}}}
    assert differences(committed, close) == []
    found = differences(committed, far)
    assert len(found) == 2 and "/speaker/methods/BM25/10/mean" in found[0]
    assert largest_difference(committed, far) == pytest.approx(0.05)


def test_a_share_gets_the_share_tolerance_wherever_it_is():
    # Two points on a share inside the checks used to pass. It must not.
    committed = {"controls": {"noise_input": {"answered": 0.584, "noise_weight_mean": -0.007}}}
    changed = {"controls": {"noise_input": {"answered": 0.565, "noise_weight_mean": -0.007}}}
    assert len(differences(committed, changed)) == 1
    # A weight may move by more than a share may, but not change by a multiple of itself.
    assert (
        differences(committed, {"controls": {"noise_input": {"answered": 0.584, "noise_weight_mean": 0.03}}})
        != []
    )


def test_a_passing_check_cannot_have_changed_a_verdict():
    # The largest change the check lets through, applied to the end of an interval that the report calls.
    for low, high in ((0.02, 0.08), (-0.08, -0.02), (-0.03, 0.04), (EDGE + 0.0001, 0.05)):
        before = verdict({"mean": 0.0, "low": low, "high": high})
        for shift in (-EDGE, EDGE):
            after = {"mean": 0.0, "low": low + shift, "high": high + shift}
            if before == "ahead":
                assert after["low"] > 0
            if before == "behind":
                assert after["high"] < 0
            if before == "level":
                assert after["low"] < 0 < after["high"]


def test_a_result_with_other_entries_or_a_value_that_is_no_number_is_a_difference():
    assert differences({"a": 1.0}, {"b": 1.0}) != []
    assert differences({"a": [1.0, 2.0]}, {"a": [1.0]}) != []
    assert differences({"a": "x"}, {"a": "y"}) != []
    assert differences({"a": 1.0}, {"a": float("nan")}) != []
    assert differences({"a": 1.0}, {"a": None}) != []
    assert differences({"a": 3}, {"a": 4}) != []


def test_the_check_passes_on_what_was_just_written_and_fails_on_a_hand_edit(made_up, tmp_path):
    for name, text in files(made_up).items():
        (tmp_path / name).write_text(text)
    assert check(made_up, tmp_path) == []

    report = (tmp_path / "RESULTS.md").read_text()
    (tmp_path / "RESULTS.md").write_text(report.replace("not established", "established", 1))
    assert any("RESULTS.md" in line for line in check(made_up, tmp_path))
    (tmp_path / "RESULTS.md").write_text(report)

    weights = json.loads((tmp_path / "weights.json").read_text())
    weights["weights"]["bm25"] += 0.001
    (tmp_path / "weights.json").write_text(json.dumps(weights, indent=2) + "\n")
    assert any("weights.json" in line for line in check(made_up, tmp_path))


def test_the_check_fails_when_the_committed_numbers_are_not_what_the_code_gives(made_up, tmp_path):
    changed = json.loads(json.dumps(made_up))
    changed[WITH_SPEAKER]["methods"][LEARNED]["10"]["mean"] += 0.02
    for name, text in files(changed).items():
        (tmp_path / name).write_text(text)
    found = check(made_up, tmp_path)
    assert len(found) == 1 and "/speaker/methods/Learned ranker/10/mean" in found[0]


# ------------------------------------------------------------ on the real features, when present

present = is_present()
needs_features = pytest.mark.skipif(not present, reason="run `pnpm benchmark:features` first")


@pytest.fixture(scope="module")
def real():
    return compute(load(DEFAULT_FOLDER, WITH_SPEAKER), load(DEFAULT_FOLDER, TEXT_ONLY))


def tables(report: str, heading: str) -> list[dict[str, dict[str, str]]]:
    """The tables under one heading of a Markdown report, each as {first cell of a row: {column: cell}}."""
    section = report.split(f"\n## {heading}", 1)[1].split("\n## ", 1)[0]
    found, rows = [], []
    for line in [*section.split("\n"), ""]:
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif rows:
            head, *body = [row for row in rows if not set("".join(row)) <= set("-: ")]
            found.append({row[0]: dict(zip(head[1:], row[1:], strict=True)) for row in body})
            rows = []
    return found


#: What the benchmark calls a method, and what it is called here.
NAMES = {
    "BM25": BM25,
    "Sentence model": MODEL,
    "Word hashing": HASHING,
    "BM25 + sentence model": FUSION,
    "Sentence model, with recency": HAND_SET_NAME,
}


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def signed(entry: dict[str, float]) -> str:
    return f"{entry['mean'] * 100:+.1f} ({entry['low'] * 100:+.1f} to {entry['high'] * 100:+.1f})"


@needs_features
def test_the_baselines_recomputed_here_are_the_benchmarks_own_numbers_at_every_cut(real):
    """Two implementations, in two languages, of the same methods and the same metric."""
    report = (REPOSITORY / "apps/web/benchmark/RESULTS.md").read_text()
    main = real[WITH_SPEAKER]

    with_intervals, every_cut = tables(report, "Results on the 1533 answerable questions")
    differences_to_bm25, _ = tables(report, "Against BM25")
    (by_kind,) = tables(report, "By kind of question")
    for theirs, ours in NAMES.items():
        entry = main["methods"][ours]["10"]
        assert (
            with_intervals[theirs]["All in top 10"]
            == f"{pct(entry['mean'])} ({pct(entry['low'])} to {pct(entry['high'])})"
        )
        assert every_cut[theirs] == {
            f"k = {k}": pct(main["methods"][ours][str(k)]["mean"]) for k in (1, 4, 10, 20, 50)
        }
        assert by_kind[theirs] == {kind: pct(value) for kind, value in real["by_kind"][ours].items()}
        if ours != BM25:
            assert differences_to_bm25[theirs] == {
                f"k = {k}": signed(main["against"][BM25][ours][str(k)]) for k in (1, 4, 10, 20, 50)
            }


@needs_features
def test_the_bare_text_baselines_are_the_benchmarks_too(real):
    report = (REPOSITORY / "apps/web/benchmark/RESULTS.md").read_text()
    (presentations,) = tables(report, "Why the speaker is part of the turn")
    for theirs, ours in NAMES.items():
        row = presentations[theirs]
        assert row["With the speaker"] == pct(real[WITH_SPEAKER]["methods"][ours]["10"]["mean"])
        assert row["Text only"] == pct(real[TEXT_ONLY]["methods"][ours]["10"]["mean"])
        if ours != BM25:
            assert row["Against BM25, text only"] == signed(real[TEXT_ONLY]["against"][BM25][ours]["10"])


@needs_features
def test_the_committed_results_report_and_weights_are_what_the_code_gives(real):
    assert check(real, OUTPUT) == []
