from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from llm_eval_kit.cli import main
from llm_eval_kit.models import CaseResult, RunResult

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
QA_SUITE = str(FIXTURES_DIR / "qa_suite.jsonl")


def _make_case_result(case_id="q1", passed=True, score=1.0) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        prompt="What is 2+2?",
        expected="4",
        actual="4",
        score=score,
        passed=passed,
        strategy="exact_match",
    )


def _make_run_result(passed=True, score=1.0, model="gpt-4o-mini") -> RunResult:
    return RunResult(
        run_id="abc123",
        suite_name="qa_basic",
        model=model,
        provider="openai",
        timestamp="2026-01-01T00:00:00Z",
        cases=[_make_case_result(passed=passed, score=score)],
        aggregate_score=score,
        passed=passed,
    )


@pytest.fixture
def runner():
    return CliRunner()


def test_run_exits_zero_on_pass(runner):
    with patch("llm_eval_kit.runner.EvalRunner.run", return_value=_make_run_result(passed=True, score=1.0)):
        result = runner.invoke(main, ["run", QA_SUITE, "--no-history"])
    assert result.exit_code == 0


def test_run_exits_one_on_fail(runner):
    with patch("llm_eval_kit.runner.EvalRunner.run", return_value=_make_run_result(passed=False, score=0.4)):
        result = runner.invoke(main, ["run", QA_SUITE, "--no-history"])
    assert result.exit_code == 1


def test_run_outputs_table(runner):
    mock_result = _make_run_result(passed=True, score=1.0)

    def fake_run(self_runner, on_case_done=None):
        if on_case_done:
            on_case_done(mock_result.cases[0])
        return mock_result

    with patch("llm_eval_kit.runner.EvalRunner.run", fake_run):
        result = runner.invoke(main, ["run", QA_SUITE, "--no-history"])

    assert "Score" in result.output
    assert "q1" in result.output


def test_run_threshold_override(runner):
    captured_suite = {}

    def fake_run(self_runner, on_case_done=None):
        captured_suite["threshold"] = self_runner.suite.threshold
        return _make_run_result(passed=True, score=0.6)

    with patch("llm_eval_kit.runner.EvalRunner.run", fake_run):
        result = runner.invoke(main, ["run", QA_SUITE, "--threshold", "0.5", "--no-history"])

    assert captured_suite.get("threshold") == pytest.approx(0.5)


def test_diff_shows_both_models(runner):
    result_a = _make_run_result(passed=True, score=0.9, model="gpt-4o")
    result_b = _make_run_result(passed=False, score=0.6, model="claude-3-5-haiku")

    call_count = 0

    def fake_run(self_runner, on_case_done=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return result_a
        return result_b

    with patch("llm_eval_kit.runner.EvalRunner.run", fake_run):
        result = runner.invoke(main, ["diff", QA_SUITE, "--model-a", "gpt-4o", "--model-b", "claude-3-5-haiku"])

    assert result.exit_code == 0
    assert "gpt-4o" in result.output
    assert "claude-3-5-haiku" in result.output
    assert "Winner" in result.output


def test_run_missing_suite(runner):
    result = runner.invoke(main, ["run", "nonexistent_file.jsonl"])
    assert result.exit_code == 2
