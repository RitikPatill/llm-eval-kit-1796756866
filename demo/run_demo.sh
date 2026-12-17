#!/usr/bin/env bash
# Record: asciinema rec demo/demo.cast -c "bash demo/run_demo.sh"
# Convert to SVG: svg-term --cast demo/demo.cast --out demo/demo.svg --window
# Convert to GIF: agg demo/demo.cast demo/demo.gif
set -e
echo "=== llm-eval-kit demo ==="

# 1. Show help
llm-eval --help

# 2. Run the QA suite (exact_match — fast, cheap)
llm-eval run fixtures/qa.jsonl

# 3. Second run, skip history persistence
llm-eval run fixtures/qa.jsonl --no-history

# 4. Start API (background) and curl report
uvicorn llm_eval_kit.api:app --port 8000 &
sleep 2
curl -s http://localhost:8000/history | python3 -m json.tool | head -30
kill %1
