from __future__ import annotations

import hashlib
import os
import re
from typing import Callable

import openai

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


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _chroma_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def semantic_similarity(
    actual: str,
    expected: str,
    api_key: str | None = None,
    embedding_model: str = "text-embedding-3-small",
    chroma_persist_dir: str | None = None,
    **_,
) -> float:
    import chromadb

    resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
    client = openai.OpenAI(api_key=resolved_key)

    if chroma_persist_dir is not None:
        chroma_client = chromadb.PersistentClient(path=chroma_persist_dir)
    else:
        chroma_client = chromadb.EphemeralClient()

    collection = chroma_client.get_or_create_collection("llm_eval_embeddings")

    def get_embedding(text: str) -> list[float]:
        key = _chroma_key(text)
        result = collection.get(ids=[key], include=["embeddings"])
        if result["embeddings"] and len(result["embeddings"]) > 0:
            return result["embeddings"][0]
        vec = client.embeddings.create(input=[text], model=embedding_model).data[0].embedding
        collection.add(ids=[key], embeddings=[vec], documents=[text])
        return vec

    vec_actual = get_embedding(actual)
    vec_expected = get_embedding(expected)
    return _cosine(vec_actual, vec_expected)


STRATEGY_MAP: dict[str, Callable] = {
    "exact_match": exact_match,
    "regex": regex_match,
    "llm_judge": llm_judge,
    "semantic_similarity": semantic_similarity,
}
