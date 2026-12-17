from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from llm_eval_kit.models import RunResult

_DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    suite_name TEXT,
    model TEXT,
    provider TEXT,
    timestamp TEXT,
    aggregate_score REAL,
    passed INTEGER
);

CREATE TABLE IF NOT EXISTS test_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(run_id),
    case_id TEXT,
    prompt TEXT,
    expected TEXT,
    actual TEXT,
    score REAL,
    passed INTEGER,
    strategy TEXT,
    error TEXT
);
"""


class HistoryStore:
    def __init__(self, db_path: str | Path = "eval_history.db"):
        self._db_path = str(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.executescript(_DDL)

    def save_run(self, result: RunResult) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                "INSERT INTO runs (run_id, suite_name, model, provider, timestamp, aggregate_score, passed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    result.run_id,
                    result.suite_name,
                    result.model,
                    result.provider,
                    result.timestamp,
                    result.aggregate_score,
                    int(result.passed),
                ),
            )
            conn.executemany(
                "INSERT INTO test_results (run_id, case_id, prompt, expected, actual, score, passed, strategy, error) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        result.run_id,
                        c.case_id,
                        c.prompt,
                        c.expected,
                        c.actual,
                        c.score,
                        int(c.passed),
                        c.strategy,
                        c.error,
                    )
                    for c in result.cases
                ],
            )

    def get_runs(self) -> list[dict]:
        with sqlite3.connect(self._db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM runs ORDER BY timestamp DESC").fetchall()
            result = []
            for row in rows:
                d = dict(row)
                d["passed"] = bool(d["passed"])
                result.append(d)
            return result

    def get_run(self, run_id: str) -> dict | None:
        with sqlite3.connect(self._db_path) as conn:
            conn.row_factory = sqlite3.Row
            run_row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if run_row is None:
                return None
            run = dict(run_row)
            run["passed"] = bool(run["passed"])
            case_rows = conn.execute(
                "SELECT * FROM test_results WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
            cases = []
            for c in case_rows:
                cd = dict(c)
                cd["passed"] = bool(cd["passed"])
                cases.append(cd)
            run["cases"] = cases
            return run
