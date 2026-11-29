import json
import re
from pathlib import Path

import pytest

from ranker.__main__ import differences
from ranker.data import DEFAULT_FOLDER, load
from ranker.report import BASELINE, HAND_SET_NAME, LEARNED, compute, render

REPOSITORY = Path(__file__).resolve().parents[2]


def test_the_report_is_built_from_the_numbers_and_nothing_else(features):
    results = compute(features)
    assert json.loads(json.dumps(results)) == results  # plain data, fit for a JSON file
    text = render(results)
    assert render(results) == text
    for heading in (
        "## Read this first",
        "## What the weights came out as",
        "## Checks",
        "## What this shows",
    ):
        assert heading in text
    assert LEARNED in results["methods"] and BASELINE in results["methods"]
    assert set(results["against"]) == {BASELINE, HAND_SET_NAME}
    assert len(results["seeds"]) == len(results["setup"]["seeds"])


def test_a_recomputed_result_may_differ_a_little_but_not_much():
    committed = {
        "methods": {"BM25": {"10": {"mean": 0.521}}},
        "weights": {"all_conversations": {"bm25": 0.73}},
    }
    close = {"methods": {"BM25": {"10": {"mean": 0.523}}}, "weights": {"all_conversations": {"bm25": 0.745}}}
    far = {"methods": {"BM25": {"10": {"mean": 0.531}}}, "weights": {"all_conversations": {"bm25": 0.78}}}
    assert differences(committed, close) == []
    found = differences(committed, far)
    assert len(found) == 2 and "/methods/BM25/10/mean" in found[0]


def test_a_result_with_other_entries_is_a_difference():
    assert differences({"a": 1.0}, {"b": 1.0}) != []
    assert differences({"a": [1.0, 2.0]}, {"a": [1.0]}) != []
    assert differences({"a": "x"}, {"a": "y"}) != []


present = (DEFAULT_FOLDER / "locomo.json").exists()


@pytest.mark.skipif(not present, reason="run `pnpm benchmark:features` first")
def test_the_baselines_recomputed_here_are_the_benchmarks_own_numbers():
    """Two implementations, in two languages, of the same methods and the same metric."""
    results = compute(load(DEFAULT_FOLDER))
    report = (REPOSITORY / "apps/web/benchmark/RESULTS.md").read_text()
    names = {
        "BM25": "BM25",
        "Sentence model": "Sentence model",
        "Word hashing": "Word hashing",
        "BM25 + sentence model": "BM25 + sentence model (rank fusion)",
        "Sentence model, with recency": "Sentence model, with recency (hand-set weights)",
    }
    for theirs, ours in names.items():
        # The main table: | Method | All in top 10 (low to high) | ...
        row = re.search(
            rf"^\| {re.escape(theirs)}\s+\| (\d+\.\d)% \((\d+\.\d)% to (\d+\.\d)%\)", report, flags=re.M
        )
        assert row, theirs
        entry = results["methods"][ours]["10"]
        ours_printed = [f"{entry[key] * 100:.1f}" for key in ("mean", "low", "high")]
        assert ours_printed == list(row.groups()), theirs


@pytest.mark.skipif(not present, reason="run `pnpm benchmark:features` first")
def test_the_committed_results_are_what_the_code_gives():
    committed = json.loads((REPOSITORY / "research/ranker/results.json").read_text())
    assert differences(committed, compute(load(DEFAULT_FOLDER))) == []
