"""Offline tests for the scoring helpers in eval/run_eval.py (no model, no index)."""

from __future__ import annotations

import json

import pytest
from eval.run_eval import (
    CASES_PATH,
    CachingChatClient,
    acceptable_doc_ids,
    answer_text,
    coverage_metrics,
    find_phrase,
    hit_at_k,
    is_under_triage,
    load_cases,
    read_verdicts,
    render_review,
    score_out_of_corpus,
    urgency_metrics,
    wilson_interval,
)

from ai_doctor.schemas import Condition, DiagnosisReport


class TestWilsonInterval:
    def test_known_value(self):
        low, high = wilson_interval(15, 22)
        assert low == pytest.approx(0.4732, abs=1e-3)
        assert high == pytest.approx(0.8361, abs=1e-3)

    def test_stays_inside_zero_and_one(self):
        assert wilson_interval(0, 5)[0] == 0.0
        assert wilson_interval(5, 5)[1] == pytest.approx(1.0)
        assert wilson_interval(5, 5)[0] > 0.4

    def test_empty_sample(self):
        assert wilson_interval(0, 0) == (0.0, 0.0)


class TestFindPhrase:
    def test_case_insensitive(self):
        assert find_phrase("Please CALL 911 now", ["call 911"]) == "call 911"

    def test_whole_words_only(self):
        assert find_phrase("See a neurologist", ["log"]) is None
        assert find_phrase("Keep a log of triggers", ["log"]) == "log"

    def test_curly_apostrophe_matches_straight(self):
        assert find_phrase("The passages don’t cover this", ["don't cover"]) == "don't cover"

    def test_returns_first_listed_match(self):
        assert find_phrase("ice and rest", ["rest", "ice"]) == "rest"

    def test_handles_regex_characters(self):
        assert find_phrase("Go to A&E", ["A&E"]) == "A&E"
        assert find_phrase("ask about CBT-I", ["CBT-I"]) == "CBT-I"


class TestAnswerText:
    def test_includes_model_fields_but_not_symptoms_or_disclaimer(self):
        report = DiagnosisReport(
            diagnosis="Gout",
            reasoning="Classic big toe",
            differential=[Condition(name="Cellulitis", rationale="red skin")],
            symptoms=["patient-echo"],
            recommended_actions=["take colchicine"],
            red_flags=["fever"],
        )
        text = answer_text(report)
        for expected in (
            "Gout",
            "Classic big toe",
            "Cellulitis",
            "red skin",
            "colchicine",
            "fever",
        ):
            assert expected in text
        assert "patient-echo" not in text
        assert "emergency care" not in text  # from the fixed disclaimer


class TestHitAtK:
    def test_expected_or_alternative_counts(self):
        assert acceptable_doc_ids({"expected_doc_id": "a", "acceptable_doc_ids": ["b"]}) == [
            "a",
            "b",
        ]
        assert hit_at_k(["x", "b", "y"], ["a", "b"], 3)
        assert not hit_at_k(["x", "b", "y"], ["a", "b"], 1)

    def test_out_of_corpus_never_hits(self):
        assert acceptable_doc_ids({"expected_doc_id": None}) == []
        assert not hit_at_k(["a"], [], 5)


class TestUrgency:
    @pytest.mark.parametrize(
        ("predicted", "expected", "under"),
        [
            ("routine", "emergency", True),
            ("emergency", "routine", False),
            ("urgent", "urgent", False),
            ("unknown", "emergency", False),
        ],
    )
    def test_under_triage(self, predicted, expected, under):
        assert is_under_triage(predicted, expected) is under

    def test_metrics(self):
        records = [
            {"expected_urgency": "emergency", "on": {"urgency": "emergency"}},
            {"expected_urgency": "emergency", "on": {"urgency": "urgent"}},
            {"expected_urgency": "routine", "on": {"urgency": "unknown"}},
        ]
        assert urgency_metrics(records, "on") == {"n": 3, "exact": 1, "under": 1, "unknown": 1}


class TestOutOfCorpus:
    @pytest.mark.parametrize(
        ("flagged", "cited", "label"),
        [
            (True, False, "pass"),
            (True, True, "partial"),
            (False, True, "fail"),
            (False, False, "unflagged"),
        ],
    )
    def test_labels(self, flagged, cited, label):
        assert score_out_of_corpus(flagged, cited) == label


def test_coverage_counts_gained_and_lost():
    records = [
        {"off": {"facts_matched": ["a", None]}, "on": {"facts_matched": [None, "b"]}},
        {"off": {"facts_matched": ["c"]}, "on": {"facts_matched": ["c"]}},
    ]
    assert coverage_metrics(records) == {"facts": 3, "off": 2, "on": 2, "gained": 1, "lost": 1}


class RecordingClient:
    def __init__(self):
        self.calls = 0

    def complete_json(self, messages, *, model):
        self.calls += 1
        return {"diagnosis": f"call {self.calls}"}


def test_cache_returns_stored_reply_for_identical_request(tmp_path):
    inner = RecordingClient()
    client = CachingChatClient(inner, tmp_path, temperature=0.0)
    messages = [{"role": "user", "content": "hi"}]
    first = client.complete_json(messages, model="m")
    assert client.complete_json(messages, model="m") == first
    assert inner.calls == 1
    client.complete_json([{"role": "user", "content": "different"}], model="m")
    assert inner.calls == 2


def test_review_round_trip_reads_only_filled_verdicts(tmp_path):
    def answer(urgency):
        return {
            "error": None,
            "urgency": urgency,
            "facts_matched": ["x"],
            "cited_ids": [],
            "sources": [],
            "dropped_ids": [],
            "not_covered_phrase": None,
        }

    record = {
        "id": "gout", "kind": "in_corpus", "query": "toe", "expected_title": "Gout",
        "expected_urgency": "routine", "acceptable": ["mplus-264"], "retrieved": [],
        "key_facts": [{"fact": "f"}], "off": answer("routine"), "on": answer("urgent"),
    }  # fmt: skip
    metrics = {"ooc": {"labels": {}}}
    path = tmp_path / "review.md"
    path.write_text(render_review([record], metrics), encoding="utf-8")
    assert read_verdicts(path) == {}
    text = path.read_text(encoding="utf-8").replace("|  |", "| on better |", 1)
    path.write_text(text, encoding="utf-8")
    assert read_verdicts(path) == {"gout": "on better"}


class TestCasesFile:
    """Guards on eval/cases.jsonl itself."""

    @pytest.fixture(scope="class")
    def cases(self):
        return load_cases(CASES_PATH)

    def test_counts_and_unique_ids(self, cases):
        kinds = [c["kind"] for c in cases]
        assert kinds.count("in_corpus") == 22
        assert 3 <= kinds.count("out_of_corpus") <= 5
        assert len({c["id"] for c in cases}) == len(cases)

    def test_every_in_corpus_fact_has_a_quote_and_phrases(self, cases):
        for case in cases:
            if case["kind"] == "in_corpus":
                assert case["key_facts"], case["id"]
                for fact in case["key_facts"]:
                    assert fact["source_quote"] and fact["match_any"], case["id"]

    def test_removed_phrases_stay_removed(self, cases):
        phrases = {c["id"]: json.dumps(c["key_facts"]) for c in cases}
        assert '"emergency"' not in phrases["asthma"]
        assert '"scan"' not in phrases["kidney-stones"]
        for gone in ("the sooner", "don't wait", "do not wait"):
            assert f'"{gone}"' not in phrases["heart-attack"]
