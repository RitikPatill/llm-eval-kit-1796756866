from __future__ import annotations

from datetime import datetime

import pytest

from llm_eval_kit.history import HistoryStore
from llm_eval_kit.models import CaseResult, RunResult


def make_run_result(run_id: str = "r1", n_cases: int = 2) -> RunResult:
    cases = [
        CaseResult(
            case_id=f"c{i}",
            prompt=f"prompt {i}",
            expected=f"expected {i}",
            actual=f"actual {i}",
            score=1.0,
            passed=True,
            strategy="exact_match",
            error=None,
        )
        for i in range(n_cases)
    ]
    return RunResult(
        run_id=run_id,
        suite_name="test_suite",
        model="gpt-4o-mini",
        provider="openai",
        timestamp=datetime.utcnow().isoformat() + "Z",
        cases=cases,
        aggregate_score=1.0,
        passed=True,
    )


def test_save_and_get_runs(tmp_path):
    store = HistoryStore(tmp_path / "test.db")
    result = make_run_result("r1")
    store.save_run(result)
    runs = store.get_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == "r1"
    assert runs[0]["suite_name"] == "test_suite"
    assert abs(runs[0]["aggregate_score"] - 1.0) < 1e-9


def test_get_run_includes_cases(tmp_path):
    store = HistoryStore(tmp_path / "test.db")
    result = make_run_result("r1", n_cases=2)
    store.save_run(result)
    run = store.get_run("r1")
    assert run is not None
    assert len(run["cases"]) == 2
    case_ids = {c["case_id"] for c in run["cases"]}
    assert case_ids == {"c0", "c1"}


def test_multiple_runs(tmp_path):
    store = HistoryStore(tmp_path / "test.db")
    store.save_run(make_run_result("r1"))
    store.save_run(make_run_result("r2"))
    runs = store.get_runs()
    assert len(runs) == 2


def test_get_run_not_found(tmp_path):
    store = HistoryStore(tmp_path / "test.db")
    assert store.get_run("nonexistent") is None


def test_idempotent_init(tmp_path):
    db = tmp_path / "test.db"
    HistoryStore(db)
    HistoryStore(db)  # should not raise
