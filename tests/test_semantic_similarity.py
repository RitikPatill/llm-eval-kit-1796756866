from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from llm_eval_kit.strategies import semantic_similarity


def _make_chroma_mock(shared_cache: dict | None = None):
    """Return a (chroma_mod, cache_dict) where cache_dict is shared between calls."""
    cache: dict = shared_cache if shared_cache is not None else {}

    collection = MagicMock()

    def collection_get(ids, include=None):
        key = ids[0]
        if key in cache:
            return {"embeddings": [cache[key]]}
        return {"embeddings": []}

    def collection_add(ids, embeddings, documents=None):
        cache[ids[0]] = embeddings[0]

    collection.get.side_effect = collection_get
    collection.add.side_effect = collection_add

    chroma_mod = MagicMock()
    chroma_client = MagicMock()
    chroma_client.get_or_create_collection.return_value = collection
    chroma_mod.EphemeralClient.return_value = chroma_client
    chroma_mod.PersistentClient.return_value = chroma_client
    return chroma_mod, cache


@patch("llm_eval_kit.strategies.openai.OpenAI")
def test_identical_texts_score_1(mock_cls):
    chroma_mod, _ = _make_chroma_mock()
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    vec = [0.5, 0.5, 0.707]
    mock_client.embeddings.create.return_value.data = [MagicMock(embedding=vec)]

    with patch.dict(sys.modules, {"chromadb": chroma_mod}):
        score = semantic_similarity("hello", "hello", api_key="test-key")

    assert abs(score - 1.0) < 1e-6


@patch("llm_eval_kit.strategies.openai.OpenAI")
def test_orthogonal_texts_score_0(mock_cls):
    chroma_mod, _ = _make_chroma_mock()
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    vec_a = [1.0, 0.0, 0.0]
    vec_b = [0.0, 1.0, 0.0]
    mock_client.embeddings.create.side_effect = [
        MagicMock(data=[MagicMock(embedding=vec_a)]),
        MagicMock(data=[MagicMock(embedding=vec_b)]),
    ]

    with patch.dict(sys.modules, {"chromadb": chroma_mod}):
        score = semantic_similarity("cat", "dog", api_key="test-key")

    assert abs(score) < 1e-6


@patch("llm_eval_kit.strategies.openai.OpenAI")
def test_similar_texts_high_score(mock_cls):
    chroma_mod, _ = _make_chroma_mock()
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    vec_a = [0.9, 0.1]
    vec_b = [0.85, 0.15]
    mock_client.embeddings.create.side_effect = [
        MagicMock(data=[MagicMock(embedding=vec_a)]),
        MagicMock(data=[MagicMock(embedding=vec_b)]),
    ]

    with patch.dict(sys.modules, {"chromadb": chroma_mod}):
        score = semantic_similarity("car", "automobile", api_key="test-key")

    assert score > 0.9


@patch("llm_eval_kit.strategies.openai.OpenAI")
def test_missing_api_key_raises(mock_cls, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    chroma_mod, _ = _make_chroma_mock()
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    mock_client.embeddings.create.side_effect = Exception("No API key")

    with patch.dict(sys.modules, {"chromadb": chroma_mod}):
        with pytest.raises(Exception, match="No API key"):
            semantic_similarity("a", "b", api_key=None)


@patch("llm_eval_kit.strategies.openai.OpenAI")
def test_chroma_cache_avoids_second_api_call(mock_cls):
    # Shared cache simulates persistent storage across two calls
    shared_cache: dict = {}
    chroma_mod, _ = _make_chroma_mock(shared_cache)

    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    vec = [0.6, 0.8]
    mock_client.embeddings.create.return_value.data = [MagicMock(embedding=vec)]

    with patch.dict(sys.modules, {"chromadb": chroma_mod}):
        # First call — embeds "hello" once (same text hashes to same key)
        score1 = semantic_similarity("hello", "hello", api_key="test-key")

        # Reset; second call should find both texts in the shared cache
        mock_client.embeddings.create.reset_mock()
        score2 = semantic_similarity("hello", "hello", api_key="test-key")

    assert mock_client.embeddings.create.call_count == 0, (
        "Cache should prevent API calls on second run"
    )
    assert abs(score1 - score2) < 1e-6
