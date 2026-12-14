from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class EvalCase(BaseModel):
    id: str
    prompt: str
    expected: str
    strategy: Literal["exact_match", "regex", "llm_judge", "semantic_similarity"]
    strategy_config: dict = {}


class EvalSuite(BaseModel):
    name: str
    model: str
    provider: Literal["openai", "anthropic"]
    threshold: float = 0.8
    cases: list[EvalCase]

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "EvalSuite":
        path = Path(path)
        lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            raise ValueError("JSONL file is empty")
        try:
            header = json.loads(lines[0])
        except json.JSONDecodeError as e:
            raise ValueError(f"Line 1: {e}") from e
        cases = []
        for i, line in enumerate(lines[1:], start=2):
            try:
                cases.append(EvalCase(**json.loads(line)))
            except (json.JSONDecodeError, Exception) as e:
                raise ValueError(f"Line {i}: {e}") from e
        return cls(**header, cases=cases)


class CaseResult(BaseModel):
    case_id: str
    prompt: str
    expected: str
    actual: str
    score: float
    passed: bool
    strategy: str
    error: str | None = None


class RunResult(BaseModel):
    run_id: str
    suite_name: str
    model: str
    provider: str
    timestamp: str
    cases: list[CaseResult]
    aggregate_score: float
    passed: bool
