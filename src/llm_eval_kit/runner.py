from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime

from llm_eval_kit.models import CaseResult, EvalSuite, RunResult
from llm_eval_kit.strategies import STRATEGY_MAP


class EvalRunner:
    def __init__(self, suite: EvalSuite, api_key: str | None = None, history_store=None):
        self.suite = suite
        self._api_key = api_key
        self._history_store = history_store

    def _call_llm(self, prompt: str) -> str:
        suite = self.suite
        if suite.provider == "openai":
            import openai
            import os
            key = self._api_key or os.environ.get("OPENAI_API_KEY")
            client = openai.OpenAI(api_key=key)
            response = client.chat.completions.create(
                model=suite.model,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content
        else:
            import anthropic
            import os
            key = self._api_key or os.environ.get("ANTHROPIC_API_KEY")
            client = anthropic.Anthropic(api_key=key)
            response = client.messages.create(
                model=suite.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text

    def run(self, on_case_done: Callable[[CaseResult], None] | None = None) -> RunResult:
        suite = self.suite
        case_results: list[CaseResult] = []

        for case in suite.cases:
            actual = ""
            score = 0.0
            error = None
            try:
                actual = self._call_llm(case.prompt)
                strategy_fn = STRATEGY_MAP[case.strategy]
                kwargs = dict(case.strategy_config)
                if case.strategy == "llm_judge":
                    kwargs["caller"] = self._call_llm
                elif case.strategy == "semantic_similarity":
                    kwargs.setdefault("api_key", self._api_key)
                score = strategy_fn(
                    actual=actual,
                    expected=case.expected,
                    prompt=case.prompt,
                    **kwargs,
                )
            except Exception as e:
                error = str(e)
                score = 0.0

            result = CaseResult(
                case_id=case.id,
                prompt=case.prompt,
                expected=case.expected,
                actual=actual,
                score=score,
                passed=score >= 1.0 if case.strategy in ("exact_match", "regex") else score > 0.5,
                strategy=case.strategy,
                error=error,
            )
            if on_case_done is not None:
                on_case_done(result)
            case_results.append(result)

        aggregate_score = sum(r.score for r in case_results) / len(case_results) if case_results else 0.0

        result = RunResult(
            run_id=uuid.uuid4().hex,
            suite_name=suite.name,
            model=suite.model,
            provider=suite.provider,
            timestamp=datetime.utcnow().isoformat() + "Z",
            cases=case_results,
            aggregate_score=aggregate_score,
            passed=aggregate_score >= suite.threshold,
        )

        if self._history_store is not None:
            self._history_store.save_run(result)

        return result
