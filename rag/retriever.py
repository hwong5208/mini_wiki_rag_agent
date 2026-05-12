"""retrieve_passages — ADK tool function.

Lazy-initializes the embedder and vector store on first call.
This is critical: ADK imports all tool modules at agent startup,
so module-level initialization would load model weights unconditionally.
"""
import sys
import os

# Ensure repo root is on path when imported as a tool by ADK
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import logging

logger = logging.getLogger(__name__)

_embedder = None
_store = None


def _init():
    global _embedder, _store
    if _embedder is None:
        from config import get_embedder
        logger.info("retriever._init: creating embedder")
        _embedder = get_embedder()
        logger.info("retriever._init: embedder=%s", type(_embedder).__name__)
    if _store is None:
        from config import get_vector_store
        logger.info("retriever._init: creating vector store")
        _store = get_vector_store()
        logger.info("retriever._init: store=%s", type(_store).__name__)


def retrieve_passages(query: str, top_k: int = 5) -> list[dict]:
    """Retrieve the most relevant Wikipedia passages for the given query.

    Use this tool whenever the user asks a factual question. It searches a
    vector database of ~5,000 Wikipedia passages and returns the most
    semantically similar ones. Always call this before answering factual
    questions — never answer from memory alone.

    Args:
        query: The user's question or search phrase.
        top_k: Number of passages to return (default 5, max 10).

    Returns:
        List of dicts with keys:
          - text  (str): passage content
          - score (float): relevance 0–1, higher is better
          - meta  (dict): passage metadata (title, etc.)
    """
    _init()
    top_k = min(max(top_k, 1), 10)
    embedding = _embedder.embed([query])[0]
    return _store.query(embedding, top_k=top_k)
