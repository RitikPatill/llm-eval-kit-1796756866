from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from starlette.testclient import TestClient

from llm_eval_kit.api import app
from llm_eval_kit.models import CaseResult, RunResult

client = TestClient(app)

_SUITE_PAYLOAD = {
    "name": "qa_basic",
    "model": "gpt-4o-mini",
    "provider": "openai",
    "threshold": 0.8,
    "cases": [
        {
            "id": "q1",
            "prompt": "What is 2+2?",
            "expected": "4",
            "strategy": "exact_match",
        }
    ],
}

_CASE_RESULT = CaseResult(
    case_id="q1",
    prompt="What is 2+2?",
    expected="4",
    actual="4",
    score=1.0,
    passed=True,
    strategy="exact_match",
)

_RUN_RESULT = RunResult(
    run_id="abc123",
    suite_name="qa_basic",
    model="gpt-4o-mini",
    provider="openai",
    timestamp="2026-01-01T00:00:00Z",
    cases=[_CASE_RESULT],
    aggregate_score=1.0,
    passed=True,
)

_RUN_DICT = {
    "run_id": "abc123",
    "suite_name": "qa_basic",
    "model": "gpt-4o-mini",
    "provider": "openai",
    "timestamp": "2026-01-01T00:00:00Z",
    "aggregate_score": 1.0,
    "passed": True,
    "cases": [
        {
            "id": 1,
            "run_id": "abc123",
            "case_id": "q1",
            "prompt": "What is 2+2?",
            "expected": "4",
            "actual": "4",
            "score": 1.0,
            "passed": True,
            "strategy": "exact_match",
            "error": None,
        }
    ],
}


def test_post_run_returns_200():
    with patch("llm_eval_kit.api.EvalRunner.run", return_value=_RUN_RESULT), \
         patch("llm_eval_kit.api.HistoryStore.__init__", return_value=None), \
         patch("llm_eval_kit.api.HistoryStore.save_run", return_value=None):
        response = client.post("/run", json=_SUITE_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["run_id"] == "abc123"


def test_post_run_saves_to_history():
    mock_save = MagicMock()
    with patch("llm_eval_kit.api.EvalRunner.run", return_value=_RUN_RESULT), \
         patch("llm_eval_kit.api.HistoryStore.__init__", return_value=None), \
         patch("llm_eval_kit.api.HistoryStore.save_run", mock_save):
        client.post("/run", json=_SUITE_PAYLOAD)
    # EvalRunner.run calls history_store.save_run internally (runner.py line 95)
    # We patched runner.run to return directly, so we check our endpoint's store path.
    # The runner mock bypasses internal save; the store is passed to runner so
    # the actual save happens inside runner.run — which we mocked. Instead,
    # verify that HistoryStore was constructed (i.e. the endpoint created a store).
    # Re-test: patch save_run on the instance via the class-level patch and confirm
    # the runner received a history_store argument.
    captured = {}

    def fake_runner_init(self, suite, api_key=None, history_store=None):
        captured["history_store"] = history_store

    with patch("llm_eval_kit.api.EvalRunner.__init__", fake_runner_init), \
         patch("llm_eval_kit.api.EvalRunner.run", return_value=_RUN_RESULT), \
         patch("llm_eval_kit.api.HistoryStore.__init__", return_value=None), \
         patch("llm_eval_kit.api.HistoryStore.save_run", return_value=None):
        client.post("/run", json=_SUITE_PAYLOAD)

    assert captured.get("history_store") is not None


def test_get_history_returns_list():
    mock_runs = [
        {"run_id": "r1", "suite_name": "s1", "aggregate_score": 1.0, "passed": True},
        {"run_id": "r2", "suite_name": "s2", "aggregate_score": 0.5, "passed": False},
    ]
    with patch("llm_eval_kit.api.HistoryStore.__init__", return_value=None), \
         patch("llm_eval_kit.api.HistoryStore.get_runs", return_value=mock_runs):
        response = client.get("/history")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    assert data[0]["run_id"] == "r1"


def test_get_report_returns_html():
    mock_runs = [
        {"run_id": "abc123", "aggregate_score": 1.0, "passed": True},
    ]
    with patch("llm_eval_kit.api.HistoryStore.__init__", return_value=None), \
         patch("llm_eval_kit.api.HistoryStore.get_run", return_value=_RUN_DICT), \
         patch("llm_eval_kit.api.HistoryStore.get_runs", return_value=mock_runs):
        response = client.get("/report/abc123")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "qa_basic" in response.text


def test_get_report_404():
    with patch("llm_eval_kit.api.HistoryStore.__init__", return_value=None), \
         patch("llm_eval_kit.api.HistoryStore.get_run", return_value=None):
        response = client.get("/report/nonexistent")
    assert response.status_code == 404
