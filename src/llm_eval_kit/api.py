from __future__ import annotations

import asyncio
import os
from typing import Any

import jinja2
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from llm_eval_kit.history import HistoryStore
from llm_eval_kit.models import EvalCase, EvalSuite, RunResult
from llm_eval_kit.runner import EvalRunner

app = FastAPI(title="llm-eval-kit")

_jinja_env = jinja2.Environment(
    loader=jinja2.PackageLoader("llm_eval_kit", "templates"),
    autoescape=jinja2.select_autoescape(["html"]),
)


def _default_db() -> str:
    return os.environ.get("LLM_EVAL_DB", "evals.db")


class RunRequest(BaseModel):
    name: str
    model: str
    provider: str
    threshold: float = 0.8
    cases: list[dict[str, Any]]
    api_key: str | None = None
    db_path: str = "evals.db"


@app.post("/run", response_model=RunResult)
async def run_suite(req: RunRequest) -> RunResult:
    suite = EvalSuite(
        name=req.name,
        model=req.model,
        provider=req.provider,  # type: ignore[arg-type]
        threshold=req.threshold,
        cases=[EvalCase(**c) for c in req.cases],
    )
    store = HistoryStore(req.db_path)
    runner = EvalRunner(suite, api_key=req.api_key, history_store=store)
    result: RunResult = await asyncio.to_thread(runner.run)
    return result


@app.get("/history")
async def list_history(
    limit: int = 50,
    db: str = Query(default="evals.db"),
) -> list[dict]:
    db_path = db or _default_db()
    store = HistoryStore(db_path)
    runs = store.get_runs()
    return runs[:limit]


@app.get("/report/{run_id}", response_class=HTMLResponse)
async def get_report(
    run_id: str,
    db: str = Query(default="evals.db"),
) -> str:
    db_path = db or _default_db()
    store = HistoryStore(db_path)
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")

    all_runs = store.get_runs()
    # get_runs() returns descending order; take last 10, reverse to oldest-first
    recent = all_runs[:10]
    scores = [r["aggregate_score"] for r in reversed(recent)]

    template = _jinja_env.get_template("report.html.j2")
    html = template.render(run=run, scores=scores)
    return html
