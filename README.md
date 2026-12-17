# llm-eval-kit

A lightweight, file-based evaluation harness for LLM prompts. Define test suites of `(input, expected_output, eval_strategy)` triples, run them against any OpenAI or Anthropic model, and get reproducible scores — with no cloud dependency and no YAML ceremony.

## What works (M5)

- **Pydantic models**: `EvalCase`, `EvalSuite`, `CaseResult`, `RunResult` with full type annotations
- **JSONL suite format**: `EvalSuite.from_jsonl(path)` loads a suite from a file — first line is metadata, remaining lines are test cases
- **Eval strategies**: `exact_match`, `regex` (fullmatch), `llm_judge` (LLM-as-judge), `semantic_similarity` (embedding cosine similarity via OpenAI + ChromaDB cache)
- **EvalRunner**: calls OpenAI or Anthropic, dispatches strategies, returns structured `RunResult`; optionally persists to SQLite via `HistoryStore`
- **SQLite history**: `HistoryStore` saves every run to a local `eval_history.db`; query with `get_runs()` / `get_run(run_id)`
- **Offline tests**: pytest suite with mock fixtures — no API keys required
- **Example fixtures**: `fixtures/qa.jsonl` (exact match), `fixtures/summarise.jsonl` (llm_judge), `fixtures/json_output.jsonl` (regex)
- **CLI**: `llm-eval run <suite.jsonl>` streams per-case results in a Rich live table, prints aggregate summary panel, exits 1 on failure; `llm-eval diff <suite.jsonl> --model-a <m> --model-b <m>` renders a side-by-side comparison with winner column
- **REST API** (FastAPI): `POST /run` accepts a suite payload and returns structured JSON results; `GET /history` lists past runs; `GET /report/{run_id}` renders an HTML report with per-case pass/fail, aggregate score, and a sparkline trend across the last 10 runs. Served with `uvicorn llm_eval_kit.api:app`

## Install

Requires Python 3.11+.

```bash
git clone https://github.com/your-org/llm-eval-kit.git
cd llm-eval-kit
pip install -e ".[dev]"
```

## Quick start

### CLI

```bash
# Run a suite — streams a Rich live table, prints aggregate summary
llm-eval run fixtures/qa_suite.jsonl

# Override threshold
llm-eval run fixtures/qa_suite.jsonl --threshold 0.6

# Run without saving to history
llm-eval run fixtures/qa_suite.jsonl --no-history

# Diff two models side-by-side
llm-eval diff fixtures/qa_suite.jsonl --model-a gpt-4o --model-b claude-3-5-haiku
```

The `run` command exits with code 0 on pass, 1 on fail — suitable for CI pipelines.

### Python API

```python
from llm_eval_kit import EvalSuite, EvalRunner, HistoryStore

suite = EvalSuite.from_jsonl("fixtures/qa.jsonl")
store = HistoryStore()           # persists to eval_history.db
runner = EvalRunner(suite, history_store=store)  # reads OPENAI_API_KEY from env
result = runner.run()

print(f"Score: {result.aggregate_score:.2f}")
print(f"Passed: {result.passed}")
for case in result.cases:
    status = "PASS" if case.passed else "FAIL"
    print(f"  [{status}] {case.case_id}: {case.actual!r}")

# retrieve history
past_runs = store.get_runs()
print(f"Total runs recorded: {len(past_runs)}")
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
| `semantic_similarity` | OpenAI `text-embedding-3-small` cosine similarity; ChromaDB embedding cache |

## REST API

Start the server with a single command:

```bash
uvicorn llm_eval_kit.api:app --reload
```

Endpoints:

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/run` | Run an eval suite; body mirrors the JSONL format as JSON |
| `GET` | `/history` | List past runs (`?limit=50`, `?db=path/to/evals.db`) |
| `GET` | `/report/{run_id}` | HTML report with per-case pass/fail, score and sparkline |

```bash
# Run a suite via the API
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"name":"qa","model":"gpt-4o-mini","provider":"openai","threshold":0.8,"cases":[...]}'

# View history
curl http://localhost:8000/history

# Open HTML report in browser
open http://localhost:8000/report/<run_id>
```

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
│       ├── api.py           # FastAPI app — POST /run, GET /history, GET /report/{run_id}
│       ├── cli.py           # Click CLI — `llm-eval run` and `llm-eval diff`
│       ├── models.py        # Pydantic dataclasses (EvalSuite, RunResult, …)
│       ├── strategies.py    # exact_match, regex_match, llm_judge, semantic_similarity
│       ├── runner.py        # EvalRunner (OpenAI + Anthropic) with optional HistoryStore
│       ├── history.py       # HistoryStore — SQLite persistence (stdlib sqlite3)
│       ├── templates/
│       │   └── report.html.j2  # Jinja2 HTML report with pass/fail table and sparkline
│       └── py.typed         # PEP 561 marker
├── fixtures/
│   ├── qa_suite.jsonl       # legacy QA fixture (exact_match)
│   ├── qa.jsonl             # QA suite — exact_match
│   ├── summarise.jsonl      # summarisation suite — llm_judge
│   └── json_output.jsonl    # JSON output suite — regex
├── tests/
│   ├── conftest.py                   # mock_caller + patched_runner fixtures
│   ├── test_strategies.py            # unit tests for strategy functions
│   ├── test_runner.py                # integration tests for EvalRunner
│   ├── test_semantic_similarity.py   # mocked embedding tests
│   ├── test_history.py               # SQLite HistoryStore tests
│   ├── test_cli.py                   # CLI tests via CliRunner + mocks
│   ├── test_api.py                   # FastAPI endpoint tests via TestClient
│   └── test_package.py               # smoke tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Roadmap

| Milestone | Scope | Status |
|-----------|-------|--------|
| M1 | Scaffold + README, packaging, smoke tests | Done |
| M2 | Pydantic models, eval strategies (exact, regex, llm_judge), EvalRunner | Done |
| M3 | Semantic-similarity strategy (ChromaDB embeddings) + SQLite history + example fixtures | Done |
| M4 | CLI (`llm-eval run`, `llm-eval diff`), Rich live table, configurable threshold, exit codes | Done |
| M5 | FastAPI REST API (`POST /run`, `GET /history`, `GET /report/{run_id}`) + Jinja2 HTML report | Done |
| M6 | Multi-model diff via API, authentication, OpenAPI docs polish | Planned |

## License

MIT — see [LICENSE](LICENSE).
