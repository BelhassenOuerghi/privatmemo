import json
from pathlib import Path

import pytest

from common.checking import TOLERANCE, differences, largest_difference, reads_differently, wording
from common.prose import EDGE, verdict
from ranker.__main__ import OUTPUT, check, files
from ranker.data import DEFAULT_FOLDER, TEXT_ONLY, WITH_SPEAKER, is_present, load
from ranker.rankers import BM25, FUSION, HAND_SET_NAME, HASHING, MODEL, SUM
from ranker.report import LEARNED, compute, render, weights_file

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


def copy(results):
    return json.loads(json.dumps(results))


def test_a_recomputed_number_may_differ_by_a_tenth_of_a_point_and_no_more_whatever_it_is(made_up):
    close, far = copy(made_up), copy(made_up)
    # A share, a share of the method whose name has "weights" in it, a weight, and a share among the checks.
    places = [
        (WITH_SPEAKER, "methods", BM25, "10", "mean"),
        (WITH_SPEAKER, "methods", HAND_SET_NAME, "10", "mean"),
        (WITH_SPEAKER, "weights", "all_conversations", "bm25"),
        ("controls", "noise_input", "answered"),
        ("controls", "noise_input", "noise_weight_mean"),
        ("ablations", "recency", "difference", "high"),
    ]
    for results, shift in ((close, 0.0009), (far, 0.002)):
        for *path, last in places:
            entry = results
            for key in path:
                entry = entry[key]
            entry[last] += shift
    assert differences(made_up, close) == []
    assert len(differences(made_up, far)) == len(places)
    assert largest_difference(made_up, far) == pytest.approx(0.002)
    assert TOLERANCE == 0.001


def test_a_result_with_other_entries_or_a_value_that_is_no_number_is_a_difference():
    assert differences({"a": 1.0}, {"b": 1.0}) != []
    assert differences({"a": [1.0, 2.0]}, {"a": [1.0]}) != []
    assert differences({"a": "x"}, {"a": "y"}) != []
    assert differences({"a": 1.0}, {"a": float("nan")}) != []
    assert differences({"a": 1.0}, {"a": None}) != []
    assert differences({"a": 3}, {"a": 4}) != []


def test_the_wording_of_a_report_is_the_report_without_its_numbers():
    assert wording("BM25 is +5.0 (+2.5 to +7.4, established) at the top 4: 47.4%") == wording(
        "BM25 is -0.3 (-3.0 to +2.5, established) at the top 10: 9.9%"
    )
    assert wording("+5.0 (+2.5 to +7.4, established)") != wording("+5.0 (+2.5 to +7.4, borderline)")
    assert reads_differently("a 1.0\nb 2.0\n", "a 1.5\nb 2.5\n") == []
    assert "line 2" in reads_differently("a 1.0\nb 2.0\n", "a 1.0\nc 2.0\n")[0]
    assert reads_differently("a 1.0\n", "a 1.0\nb\n") != []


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
    changed = copy(made_up)
    changed[WITH_SPEAKER]["methods"][LEARNED]["10"]["mean"] += 0.02
    for name, text in files(changed).items():
        (tmp_path / name).write_text(text)
    found = check(made_up, tmp_path)
    assert len(found) == 1 and "/speaker/methods/Learned ranker/10/mean" in found[0]


def test_the_check_fails_when_numbers_within_the_tolerance_change_a_verdict(made_up, tmp_path):
    # The same interval just clear of the half point on one machine and just inside it on another.
    committed, fresh = copy(made_up), copy(made_up)
    for results, low in ((committed, EDGE + 0.0004), (fresh, EDGE - 0.0004)):
        results[WITH_SPEAKER]["against"][BM25][LEARNED]["10"] = {"mean": 0.05, "low": low, "high": 0.09}
    for name, text in files(committed).items():
        (tmp_path / name).write_text(text)
    assert differences(committed, fresh) == []
    found = check(fresh, tmp_path)
    assert len(found) == 1 and "reads differently" in found[0]
    assert check(committed, tmp_path) == []


def test_the_check_fails_when_numbers_within_the_tolerance_change_the_order_of_two_rows(made_up, tmp_path):
    committed, fresh = copy(made_up), copy(made_up)
    for results, (first, second) in ((committed, (0.5004, 0.5)), (fresh, (0.5, 0.5004))):
        results[WITH_SPEAKER]["methods"][MODEL]["10"]["mean"] = first
        results[WITH_SPEAKER]["methods"][HASHING]["10"]["mean"] = second
    for name, text in files(committed).items():
        (tmp_path / name).write_text(text)
    assert differences(committed, fresh) == []
    assert any("reads differently" in line for line in check(fresh, tmp_path))


# ------------------------------------------- the sentences follow the numbers, whatever they are


def test_on_other_data_the_report_does_not_say_what_only_the_real_data_show(made_up):
    text = render(made_up)
    assert "only 4 conversations" in text and "Ten conversations" not in text
    assert f"the smallest group has {min(made_up['kind_sizes'].values())} questions" in text
    fitted = made_up[WITH_SPEAKER]["weights"]["all_conversations"]
    # The made-up data gives hashing no negative weight and recency no effect, and the report must not claim them.
    assert fitted["hashing"] > 0
    assert "gets a negative weight" not in text and "hashing hurts" not in text
    lowest, extreme = made_up["recency_range"]["lowest"], made_up["recency_sweep"][-1]["answered"]
    assert extreme >= lowest - 0.02
    assert "costs a great deal" not in text


def said(results, *path, **change):
    """The report after one entry of the results is changed."""
    changed = copy(results)
    entry = changed
    for key in path:
        entry = entry[key]
    entry.update(change)
    return render(changed)


def test_the_claim_about_hashing_follows_the_signs_of_its_weights(made_up):
    negative = copy(made_up)
    negative[WITH_SPEAKER]["weights"]["all_conversations"]["hashing"] = -0.4
    negative["ablations"]["bm25"]["weights"]["hashing"] = 0.5
    negative["ablations"]["hashing"]["difference"] = {"mean": -0.02, "low": -0.03, "high": -0.01}
    text = render(negative)
    assert (
        "gets a negative weight next to BM25 and the sentence model, and a positive one without BM25" in text
    )
    assert "leaving it out lowers the result" in text
    # Useful to leave out: then nothing is said about what the sign should not be read as.
    assert "hashing hurts" not in said(
        negative, "ablations", "hashing", "difference", mean=0.02, low=0.01, high=0.03
    )


@pytest.mark.parametrize(
    ("low", "high", "claim"),
    [
        (0.02, 0.08, "are more often old ones"),
        (-0.08, -0.02, "are more often recent ones"),
        (-0.011, 0.081, "are not shown to be older than the rest, or more recent"),
        (0.003, 0.057, "is borderline"),
    ],
)
def test_the_claim_about_the_age_of_the_evidence_follows_its_interval(made_up, low, high, claim):
    text = said(made_up, "evidence_age", "difference", mean=(low + high) / 2, low=low, high=high)
    sentence = next(line for line in text.split("\n") if "days before the last session" in line)
    assert claim in sentence
    assert "fact" not in sentence


def test_the_claims_about_recency_follow_its_interval_its_ablation_and_the_sweep(made_up):
    settled = copy(made_up)
    weights = settled[WITH_SPEAKER]["weights"]
    (
        weights["all_conversations"]["recency"],
        weights["jackknife_low"]["recency"],
        weights["jackknife_high"]["recency"],
    ) = -0.4, -0.7, -0.1
    settled["ablations"]["recency"]["difference"] = {"mean": -0.002, "low": -0.007, "high": 0.003}
    settled["recency_range"].update(lowest=0.580, highest=0.588)
    settled["recency_sweep"][-1]["answered"] = 0.475
    text = render(settled)
    assert "**Recency gets a negative weight, and the result hardly depends on it.**" in text
    assert "A large positive weight costs a great deal: 47.5% at +4.00." in text
    # An interval that includes zero: the sign is not claimed.
    weights["jackknife_high"]["recency"] = 0.1
    assert "**The result hardly depends on the weight of recency.**" in render(settled)
    # A result that moves by more than a point over the range: nothing is claimed.
    settled["recency_range"].update(lowest=0.560, highest=0.588)
    assert "**Recency.**" in render(settled)
    positive = said(settled, WITH_SPEAKER, "weights", "all_conversations", recency=0.4)
    assert "negative weight" not in positive.split("**Recency")[1].split("\n")[0]


def test_the_conclusions_about_adding_and_learning_follow_the_verdicts(made_up):
    ahead, level = {"mean": 0.05, "low": 0.02, "high": 0.08}, {"mean": 0.0, "low": -0.02, "high": 0.02}
    results = copy(made_up)
    for presentation, (adding, learning) in ((WITH_SPEAKER, (ahead, level)), (TEXT_ONLY, (level, ahead))):
        for cut in ("4", "10"):
            results[presentation]["against"][BM25][SUM][cut] = dict(adding)
            results[presentation]["against"][SUM][LEARNED][cut] = dict(learning)
    text = render(results)
    assert "With the speaker's name, adding the two scores beats the best single method" in text
    assert "It does not hold on bare text" in text
    assert (
        "what gains over BM25 is the adding when the speaker's name is there and the learning when it is not"
        in text
    )
    assert "On bare text the same comparisons come out differently" in text
    # With the same verdicts on bare text, none of that is said.
    for cut in ("4", "10"):
        for reference, name in ((BM25, SUM), (SUM, LEARNED), (BM25, LEARNED)):
            results[TEXT_ONLY]["against"][reference][name][cut] = dict(
                results[WITH_SPEAKER]["against"][reference][name][cut]
            )
    text = render(results)
    assert "It holds on bare text as well" in text
    assert "On bare text the same comparisons come out the same way" in text
    assert "the learning when it is not" not in text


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
    # The benchmark has this method too since it searches statements; it is the same sum in another language.
    "BM25 + sentence model, scores added": SUM,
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
