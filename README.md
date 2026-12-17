# LLM Eval Kit

![CI](https://github.com/RitikPatill/llm-eval-kit-1796756866/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

> Lightweight regression-testing framework for LLM prompts — catch regressions, compare models, track quality over time.

<!-- TODO: replace with a 5-10 second demo gif. Record with ScreenToGif on
     Windows or peek on macOS. Save to docs/demo.gif and update path here. -->
![demo](demo/demo.svg)

## What it is

LLM Eval Kit is a file-based evaluation harness for language model prompts. You define test suites as JSONL files — each containing `(prompt, expected_output, eval_strategy)` triples — then run them against any OpenAI or Anthropic model to get a reproducible pass/fail score. Results are persisted to a local SQLite database so you can track score trends over time.

The tool ships with four evaluation strategies (exact match, regex, semantic similarity via embeddings, and LLM-as-judge), a CLI that streams a live results table and exits non-zero on failure, a FastAPI REST endpoint for programmatic use, and an HTML report with a per-run sparkline. It has no cloud dependency, no config file, and no YAML ceremony — a single JSONL file is enough to start.

## Quickstart

```bash
git clone https://github.com/RitikPatill/llm-eval-kit-1796756866.git
cd llm-eval-kit-1796756866
pip install -e ".[dev]"

export OPENAI_API_KEY="sk-..."          # required for OpenAI models and semantic_similarity
export ANTHROPIC_API_KEY="sk-ant-..."   # required only for Anthropic models

# run the bundled QA fixture against gpt-4o-mini
llm-eval run fixtures/qa.jsonl
```

The `run` command streams a Rich live table, prints an aggregate summary panel, and exits with code 1 if the suite score falls below its threshold — suitable for CI.

## Usage

**CLI — run a suite:**

```bash
llm-eval run fixtures/qa.jsonl
llm-eval run fixtures/qa.jsonl --threshold 0.6
llm-eval run fixtures/qa.jsonl --no-history
```

**CLI — diff two models side-by-side:**

```bash
llm-eval diff fixtures/qa.jsonl --model-a gpt-4o --model-b claude-3-5-haiku
```

The diff command runs the same suite against both models and renders a comparison table with per-case scores and an overall winner line.

**REST API — start the server:**

```bash
uvicorn llm_eval_kit.api:app --reload
```

Then submit a suite and inspect results:

```bash
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"name":"qa","model":"gpt-4o-mini","provider":"openai","threshold":0.8,"cases":[...]}'

curl http://localhost:8000/history
# open http://localhost:8000/report/<run_id> in a browser for the HTML report
```

## Architecture

```
 JSONL file  ─── CLI (cli.py)  ─┐
                                 │
 POST /run  ─── API (api.py)  ──┼──► EvalRunner (runner.py)
                                 │        │            │
                                 │        ▼            ▼
                                 │   LLM API       Strategies
                                 │   OpenAI /      exact_match
                                 │   Anthropic     regex
                                 │                 llm_judge
                                 │                 semantic_similarity
                                 │                 └─ OpenAI embeddings
                                 │                 └─ ChromaDB cache
                                 │
                                 └──► HistoryStore (SQLite)
                                           │
                                           └──► HTML report (Jinja2)
```

## Project structure

```
llm-eval-kit/
├── .github/workflows/ci.yml    # GitHub Actions — pytest on Python 3.11 + 3.12
├── demo/                       # demo SVG and recording script
├── fixtures/                   # bundled JSONL suites (qa, summarise, json_output)
├── src/llm_eval_kit/
│   ├── models.py               # Pydantic types: EvalCase, EvalSuite, RunResult
│   ├── strategies.py           # exact_match, regex, llm_judge, semantic_similarity
│   ├── runner.py               # EvalRunner — calls model, dispatches strategies
│   ├── history.py              # HistoryStore — SQLite persistence (stdlib only)
│   ├── cli.py                  # Click CLI: `llm-eval run` and `llm-eval diff`
│   ├── api.py                  # FastAPI: POST /run, GET /history, GET /report/{id}
│   └── templates/report.html.j2  # Jinja2 HTML report with sparkline
├── tests/                      # pytest suite — all tests run offline via mocks
├── pyproject.toml
└── LICENSE
```

## Roadmap

- [ ] Async batch execution to run cases concurrently and reduce wall-clock time
- [ ] `llm-eval watch` mode — re-run suite on file change during prompt development
- [ ] Additional built-in strategies: BLEU/ROUGE for summarisation, JSON-schema validation
- [ ] Export run history to CSV for analysis in external tools
- [ ] GitHub Actions template for drop-in CI eval gating

## License

MIT — see [LICENSE](LICENSE).

---

Built autonomously by [autodev](https://github.com/RitikPatill/autodev),
a multi-agent orchestrator I designed. Each commit in this repo was
authored by me; the implementation work was performed by Sonnet under
the orchestrator's control. Read the orchestrator's README to see how.
