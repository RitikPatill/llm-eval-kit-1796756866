import pytest
from llm_eval_kit import EvalSuite, EvalRunner, RunResult
from pathlib import Path


def make_suite(cases_data: list[dict], threshold: float = 0.8) -> EvalSuite:
    return EvalSuite(
        name="test_suite",
        model="gpt-4o-mini",
        provider="openai",
        threshold=threshold,
        cases=[
            {
                "id": c["id"],
                "prompt": c["prompt"],
                "expected": c["expected"],
                "strategy": c.get("strategy", "exact_match"),
            }
            for c in cases_data
        ],
    )


def test_run_exact_match_all_pass(patched_runner):
    suite = EvalSuite(
        name="test",
        model="gpt-4o-mini",
        provider="openai",
        threshold=0.8,
        cases=[
            {"id": "c1", "prompt": "What is 2+2?", "expected": "4", "strategy": "exact_match"},
            {"id": "c2", "prompt": "Capital of France?", "expected": "Paris", "strategy": "exact_match"},
        ],
    )
    # patched_runner returns a fixed response; we need different responses per case
    # Use a counter to return different responses
    runner = EvalRunner(suite)
    answers = {"What is 2+2?": "4", "Capital of France?": "Paris"}
    runner._call_llm = lambda prompt: answers[prompt]
    result = runner.run()
    assert isinstance(result, RunResult)
    assert result.passed is True
    assert result.aggregate_score == 1.0


def test_run_aggregate_score(patched_runner):
    suite = EvalSuite(
        name="test",
        model="gpt-4o-mini",
        provider="openai",
        threshold=0.8,
        cases=[
            {"id": "c1", "prompt": "Q1", "expected": "correct", "strategy": "exact_match"},
            {"id": "c2", "prompt": "Q2", "expected": "correct", "strategy": "exact_match"},
        ],
    )
    answers = {"Q1": "correct", "Q2": "wrong"}
    runner = EvalRunner(suite)
    runner._call_llm = lambda prompt: answers[prompt]
    result = runner.run()
    assert result.aggregate_score == 0.5
    assert result.passed is False


def test_run_captures_llm_error(patched_runner):
    suite = EvalSuite(
        name="test",
        model="gpt-4o-mini",
        provider="openai",
        threshold=0.8,
        cases=[
            {"id": "c1", "prompt": "Q1", "expected": "4", "strategy": "exact_match"},
        ],
    )
    runner = EvalRunner(suite)

    def raise_error(prompt):
        raise RuntimeError("network failure")

    runner._call_llm = raise_error
    result = runner.run()
    assert len(result.cases) == 1
    assert result.cases[0].error == "network failure"
    assert result.cases[0].score == 0.0


def test_run_id_is_unique(patched_runner):
    suite = EvalSuite(
        name="test",
        model="gpt-4o-mini",
        provider="openai",
        threshold=0.8,
        cases=[
            {"id": "c1", "prompt": "Q1", "expected": "4", "strategy": "exact_match"},
        ],
    )
    runner1 = EvalRunner(suite)
    runner1._call_llm = lambda prompt: "4"
    runner2 = EvalRunner(suite)
    runner2._call_llm = lambda prompt: "4"
    r1 = runner1.run()
    r2 = runner2.run()
    assert r1.run_id != r2.run_id


def test_suite_from_jsonl():
    fixtures_path = Path(__file__).parent.parent / "fixtures" / "qa_suite.jsonl"
    suite = EvalSuite.from_jsonl(fixtures_path)
    assert suite.name == "qa_basic"
    assert len(suite.cases) == 3
