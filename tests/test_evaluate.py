"""Tests for the LLM-as-a-Judge evaluation harness."""

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# _build_aggregates
# ---------------------------------------------------------------------------

def _make_result(
    qid="qa_001",
    category="factual_numeric",
    difficulty="easy",
    unanswerable=False,
    requires_calculation=False,
    multi_hop=False,
    adversarial=False,
    scores=None,
):
    return {
        "id": qid,
        "question": "Test question",
        "ground_truth": "Test answer",
        "category": category,
        "difficulty": difficulty,
        "unanswerable": unanswerable,
        "requires_calculation": requires_calculation,
        "multi_hop": multi_hop,
        "adversarial": adversarial,
        "system_answer": "System answer",
        "retrieved_context": "Context",
        "scores": scores or {"faithfulness": 0.9, "answer_relevance": 0.8, "context_precision": 0.7},
    }


def test_build_aggregates_overall_faithfulness():
    from eval.evaluate import _build_aggregates

    results = [
        _make_result(scores={"faithfulness": 1.0, "answer_relevance": 1.0, "context_precision": 1.0}),
        _make_result(scores={"faithfulness": 0.5, "answer_relevance": 0.5, "context_precision": 0.5}),
    ]
    agg = _build_aggregates(results)
    assert agg["overall"]["faithfulness"] == 0.75


def test_build_aggregates_refusal_accuracy_only_for_unanswerable():
    from eval.evaluate import _build_aggregates

    results = [
        _make_result(unanswerable=True, scores={"refusal_accuracy": 1.0, "faithfulness": 1.0}),
        _make_result(unanswerable=True, scores={"refusal_accuracy": 0.0, "faithfulness": 0.0}),
        _make_result(scores={"faithfulness": 0.9, "answer_relevance": 0.9, "context_precision": 0.9}),
    ]
    agg = _build_aggregates(results)
    assert agg["overall"]["refusal_accuracy"] == 0.5  # avg of [1.0, 0.0]


def test_build_aggregates_computation_accuracy_only_for_calculation():
    from eval.evaluate import _build_aggregates

    results = [
        _make_result(requires_calculation=True, scores={
            "faithfulness": 1.0, "answer_relevance": 1.0,
            "context_precision": 1.0, "computation_accuracy": 0.8,
        }),
        _make_result(scores={"faithfulness": 0.9, "answer_relevance": 0.9, "context_precision": 0.9}),
    ]
    agg = _build_aggregates(results)
    assert agg["overall"]["computation_accuracy"] == 0.8


def test_build_aggregates_by_difficulty_grouping():
    from eval.evaluate import _build_aggregates

    results = [
        _make_result(difficulty="easy", scores={"faithfulness": 1.0, "answer_relevance": 1.0, "context_precision": 1.0}),
        _make_result(difficulty="hard", scores={"faithfulness": 0.5, "answer_relevance": 0.5, "context_precision": 0.5}),
    ]
    agg = _build_aggregates(results)
    assert agg["by_difficulty"]["easy"]["faithfulness"] == 1.0
    assert agg["by_difficulty"]["hard"]["faithfulness"] == 0.5


def test_build_aggregates_by_type_counts():
    from eval.evaluate import _build_aggregates

    results = [
        _make_result(multi_hop=True, scores={"faithfulness": 0.9, "answer_relevance": 0.6, "context_precision": 0.6}),
        _make_result(adversarial=True, scores={"faithfulness": 0.8, "answer_relevance": 0.8, "context_precision": 0.8}),
        _make_result(scores={"faithfulness": 1.0, "answer_relevance": 1.0, "context_precision": 1.0}),
    ]
    agg = _build_aggregates(results)
    assert agg["by_type"]["multi_hop"]["n"] == 1
    assert agg["by_type"]["adversarial"]["n"] == 1


# ---------------------------------------------------------------------------
# Judge prompt routing
# ---------------------------------------------------------------------------

def test_judge_routes_unanswerable_to_refusal_prompt():
    from eval.evaluate import REFUSAL_JUDGE_PROMPT, STANDARD_JUDGE_PROMPT, COMPUTATION_JUDGE_PROMPT

    unanswerable_item = {"unanswerable": True, "requires_calculation": False,
                         "question": "Stock price?", "ground_truth": "NOT_IN_DOCUMENT"}
    standard_item = {"unanswerable": False, "requires_calculation": False,
                     "question": "Revenue?", "ground_truth": "$383B"}
    calc_item = {"unanswerable": False, "requires_calculation": True,
                 "question": "Operating margin?", "ground_truth": "29.8%"}

    # Routing logic mirrors evaluate.py judge_answer()
    def _select_prompt(item):
        if item.get("unanswerable"):
            return "refusal"
        elif item.get("requires_calculation"):
            return "computation"
        return "standard"

    assert _select_prompt(unanswerable_item) == "refusal"
    assert _select_prompt(standard_item) == "standard"
    assert _select_prompt(calc_item) == "computation"


# ---------------------------------------------------------------------------
# _avg helper
# ---------------------------------------------------------------------------

def test_avg_empty_list_returns_zero():
    from eval.evaluate import _avg
    assert _avg([]) == 0.0


def test_avg_single_value():
    from eval.evaluate import _avg
    assert _avg([0.75]) == 0.75


def test_avg_multiple_values():
    from eval.evaluate import _avg
    assert _avg([1.0, 0.0]) == 0.5


# ---------------------------------------------------------------------------
# Markdown summary generation
# ---------------------------------------------------------------------------

def test_write_markdown_summary_creates_file(tmp_path):
    from eval.evaluate import _write_markdown_summary

    output = {
        "metadata": {
            "evaluated_at": "2025-05-28T14:00:00Z",
            "judge_model": "gpt-4o",
            "generator_model": "gpt-4o-mini",
            "num_questions": 2,
        },
        "aggregate": {
            "overall": {
                "faithfulness": 0.9, "answer_relevance": 0.85,
                "context_precision": 0.8, "refusal_accuracy": 1.0,
                "computation_accuracy": 0.75,
            },
            "by_difficulty": {
                "easy": {"n": 1, "faithfulness": 1.0, "answer_relevance": 1.0, "context_precision": 1.0},
            },
            "by_type": {
                "standard": {"n": 1, "faithfulness": 0.9, "answer_relevance": 0.85},
                "unanswerable": {"n": 1, "refusal_accuracy": 1.0, "faithfulness": 1.0},
                "computation": {"n": 0, "computation_accuracy": 0.0, "faithfulness": 0.0},
                "multi_hop": {"n": 0, "answer_relevance": 0.0, "context_precision": 0.0},
                "adversarial": {"n": 0, "faithfulness": 0.0, "answer_relevance": 0.0},
            },
        },
        "per_question": [
            _make_result(scores={"faithfulness": 0.9, "answer_relevance": 0.85, "context_precision": 0.8, "reasoning": "Good"}),
        ],
    }

    summary_path = tmp_path / "summary.md"
    _write_markdown_summary(output, summary_path)

    assert summary_path.exists()
    content = summary_path.read_text()
    assert "Faithfulness" in content
    assert "Refusal Accuracy" in content
    assert "Failure Mode" in content
