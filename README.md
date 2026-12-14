# llm-eval-kit

A lightweight, file-based evaluation harness for LLM prompts. Define test suites of `(input, expected_output, eval_strategy)` triples, run them against any OpenAI or Anthropic model, and get reproducible scores — with no cloud dependency and no YAML ceremony.

## What works (M2)

- **Pydantic models**: `EvalCase`, `EvalSuite`, `CaseResult`, `RunResult` with full type annotations
- **JSONL suite format**: `EvalSuite.from_jsonl(path)` loads a suite from a file — first line is metadata, remaining lines are test cases
- **Eval strategies**: `exact_match`, `regex` (fullmatch), `llm_judge` (LLM-as-judge with injected caller)
- **EvalRunner**: calls OpenAI or Anthropic, dispatches strategies, returns structured `RunResult`
- **Offline tests**: pytest suite with mock fixtures — no API keys required
- **Example fixture**: `fixtures/qa_suite.jsonl` with 3 QA cases

## Install

Requires Python 3.11+.

```bash
git clone https://github.com/your-org/llm-eval-kit.git
cd llm-eval-kit
pip install -e ".[dev]"
```

## Quick start

```python
from llm_eval_kit import EvalSuite, EvalRunner

suite = EvalSuite.from_jsonl("fixtures/qa_suite.jsonl")
runner = EvalRunner(suite)  # reads OPENAI_API_KEY from env
result = runner.run()

print(f"Score: {result.aggregate_score:.2f}")
print(f"Passed: {result.passed}")
for case in result.cases:
    status = "PASS" if case.passed else "FAIL"
    print(f"  [{status}] {case.case_id}: {case.actual!r}")
```

## JSONL suite format

```jsonl
{"name": "qa_basic", "model": "gpt-4o-mini", "provider": "openai", "threshold": 0.8}
{"id": "q1", "prompt": "What is 2+2?", "expected": "4", "strategy": "exact_match"}
{"id": "q2", "prompt": "Capital of France?", "expected": "Paris", "strategy": "exact_match"}
{"id": "q3", "prompt": "Summarise in one word: The sky is blue.", "expected": "^\\w+$", "strategy": "regex"}
```

**Fields:**
- Suite header: `name`, `model`, `provider` (`openai` | `anthropic`), `threshold` (default `0.8`)
- Case: `id`, `prompt`, `expected`, `strategy`, `strategy_config` (optional dict)

## Strategies

| Strategy | Description |
|---|---|
| `exact_match` | Strips whitespace, checks equality |
| `regex` | `expected` is a regex pattern; uses `re.fullmatch` |
| `llm_judge` | Asks a second LLM to rate 0–1; returns float |
| `semantic_similarity` | *(M3)* Embedding cosine distance via ChromaDB |

## Running tests

```bash
pytest tests/
```

All tests run offline via mock fixtures — no API keys required.

## Architecture

```
llm-eval-kit/
├── src/
│   └── llm_eval_kit/
│       ├── __init__.py      # public re-exports
│       ├── models.py        # Pydantic dataclasses (EvalSuite, RunResult, …)
│       ├── strategies.py    # exact_match, regex_match, llm_judge, STRATEGY_MAP
│       ├── runner.py        # EvalRunner (OpenAI + Anthropic)
│       └── py.typed         # PEP 561 marker
├── fixtures/
│   └── qa_suite.jsonl       # example QA suite (3 cases)
├── tests/
│   ├── conftest.py          # mock_caller + patched_runner fixtures
│   ├── test_strategies.py   # unit tests for strategy functions
│   ├── test_runner.py       # integration tests for EvalRunner
│   └── test_package.py      # smoke tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Roadmap

| Milestone | Scope | Status |
|-----------|-------|--------|
| M1 | Scaffold + README, packaging, smoke tests | Done |
| M2 | Pydantic models, eval strategies (exact, regex, llm_judge), EvalRunner | Done |
| M3 | Semantic-similarity strategy (ChromaDB embeddings) | Planned |
| M4 | CLI (`llm-eval run`), Rich progress bar, exit codes | Planned |
| M5 | FastAPI REST API (`POST /run`, `GET /history`), SQLite persistence | Planned |
| M6 | HTML report (Jinja2), multi-model diff, example suites | Planned |

## License

MIT — see [LICENSE](LICENSE).
