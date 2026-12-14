# llm-eval-kit

A lightweight, file-based evaluation harness for LLM prompts. Define test suites of `(input, expected_output, eval_strategy)` triples, run them against any OpenAI or Anthropic model, and get reproducible scores — with no cloud dependency and no YAML ceremony.

## What works (M1)

The repository scaffold is in place and the package is installable:

- **Installable package**: `import llm_eval_kit` resolves; `__version__` is `"0.1.0"`
- **Typed package**: `py.typed` marker present (PEP 561)
- **Build config**: `pyproject.toml` with hatchling backend; all runtime dependencies declared
- **CLI entry point**: `llm-eval` registered in `pyproject.toml` (implementation ships in M4)
- **Smoke tests**: version check and importability pass via `pytest`

## Planned features

- **Eval strategies**: exact-match, regex, semantic-similarity (embeddings via ChromaDB), and LLM-as-judge
- **CLI**: `llm-eval run <suite.json>` streams results with a Rich progress bar; exits non-zero on failure threshold
- **REST API** (FastAPI): `POST /run` accepts a suite payload, returns structured JSON; `GET /history` lists past runs from SQLite
- **HTML report**: Jinja2 template renders pass/fail per test case, aggregate score, model metadata, and a sparkline trend
- **Multi-model diff**: run the same suite against two models side-by-side and get a diff table
- **Example suites**: three bundled JSONL fixtures (QA, summarisation, tool-call JSON output)

## Install

Requires Python 3.11+.

```bash
# Clone and install in editable mode with dev extras
git clone https://github.com/your-org/llm-eval-kit.git
cd llm-eval-kit
pip install -e ".[dev]"
```

## Quick start

> **Note:** The CLI and API are implemented in later milestones. The package is importable now.

```python
import llm_eval_kit
print(llm_eval_kit.__version__)  # 0.1.0
```

Once the CLI is available (M4):

```bash
export OPENAI_API_KEY=sk-...
llm-eval run examples/qa_suite.jsonl
```

## Architecture

```
llm-eval-kit/
├── src/
│   └── llm_eval_kit/       # installable package
│       ├── __init__.py     # exposes __version__
│       └── py.typed        # PEP 561 marker
├── tests/
│   └── test_package.py     # smoke tests
├── pyproject.toml          # build config, runtime deps, entry points
├── requirements.txt        # pinned runtime dependencies
└── LICENSE                 # MIT
```

Upcoming modules (M2+): `models.py` (Pydantic schemas), `strategies/` (eval implementations), `cli.py` (Click), `api.py` (FastAPI), `report.py` (Jinja2).

## Roadmap

| Milestone | Scope | Status |
|-----------|-------|--------|
| M1 | Scaffold + README, packaging, smoke tests | Done |
| M2 | Core data models (Pydantic), eval strategy interfaces | Planned |
| M3 | Exact-match, regex, semantic-similarity, LLM-as-judge implementations | Planned |
| M4 | CLI (`llm-eval run`), Rich progress bar, exit codes | Planned |
| M5 | FastAPI REST API (`POST /run`, `GET /history`), SQLite persistence | Planned |
| M6 | HTML report (Jinja2), multi-model diff, example suites | Planned |

## Contributing

```bash
pip install -e ".[dev]"
pytest tests/
```

## License

MIT — see [LICENSE](LICENSE).
