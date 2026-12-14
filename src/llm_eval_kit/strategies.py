from __future__ import annotations

import re
from typing import Callable

DEFAULT_JUDGE_TEMPLATE = (
    "You are an evaluator. Rate how well the ACTUAL answer satisfies the EXPECTED answer for the given PROMPT.\n"
    "PROMPT: {prompt}\n"
    "EXPECTED: {expected}\n"
    "ACTUAL: {actual}\n"
    "Respond with a single float between 0.0 and 1.0 on the first line, then optionally explain."
)


def exact_match(actual: str, expected: str, **_) -> float:
    return 1.0 if actual.strip() == expected.strip() else 0.0


def regex_match(actual: str, expected: str, **_) -> float:
    return 1.0 if re.fullmatch(expected.strip(), actual.strip()) else 0.0


def llm_judge(
    actual: str,
    expected: str,
    prompt: str,
    caller: Callable[[str], str],
    judge_prompt_template: str = DEFAULT_JUDGE_TEMPLATE,
    **_,
) -> float:
    rendered = judge_prompt_template.format(prompt=prompt, expected=expected, actual=actual)
    response = caller(rendered)
    try:
        return float(response.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0.0


STRATEGY_MAP: dict[str, Callable] = {
    "exact_match": exact_match,
    "regex": regex_match,
    "llm_judge": llm_judge,
}
