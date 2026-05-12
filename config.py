"""Backend factory — reads BACKEND env var and returns correct implementations.

Set BACKEND=local (default) for local dev with ChromaDB + sentence-transformers + LM Studio.
Set BACKEND=gcp for production with BigQuery + Vertex AI embeddings + Gemini.

Auto-detection: if BACKEND is not set explicitly but GOOGLE_GENAI_USE_VERTEXAI=1
(always set by ADK's Cloud Run Dockerfile), we infer GCP mode automatically.
"""
import logging
import os

logger = logging.getLogger(__name__)


_VALID_BACKENDS = ("gcp", "local")


def _detect_backend() -> str:
    """Detect backend at call time — never cache at module level.

    Checked live in every function because ADK's load_dotenv_for_agent()
    may run AFTER config.py is first imported (module-level caching broke
    Cloud Run deploys where import order differs from local).
    """
    raw = os.environ.get("BACKEND", "")
    explicit = raw.strip().lower()
    logger.info(
        "_detect_backend: raw BACKEND=%r (len=%d) explicit=%r valid=%s",
        raw, len(raw), explicit, explicit in _VALID_BACKENDS,
    )
    if explicit in _VALID_BACKENDS:
        return explicit
    # ADK's Dockerfile always sets GOOGLE_GENAI_USE_VERTEXAI=1 on Cloud Run
    if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI") == "1":
        logger.info("_detect_backend: using VERTEXAI auto-detection -> gcp")
        return "gcp"
    return "local"


def _gcp_project() -> str:
    return (
        os.environ.get("GCP_PROJECT")
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
        or ""
    )


def _gcp_region() -> str:
    return (
        os.environ.get("GCP_REGION")
        or os.environ.get("GOOGLE_CLOUD_LOCATION")
        or "us-central1"
    )


def get_embedder():
    backend = _detect_backend()
    if backend == "gcp":
        from rag.embedder import VertexEmbedder
        return VertexEmbedder(project=_gcp_project(), location=_gcp_region())
    from rag.embedder import LocalEmbedder
    return LocalEmbedder()


def get_vector_store():
    backend = _detect_backend()
    if backend == "gcp":
        from rag.vector_store import BigQueryStore
        return BigQueryStore(
            project=_gcp_project(),
            dataset=os.environ.get("BQ_DATASET", "wiki_rag"),
            table=os.environ.get("BQ_TABLE", "passages"),
        )
    from rag.vector_store import ChromaStore
    return ChromaStore(persist_dir=os.environ.get("CHROMA_DIR", "./chroma_db"))


def get_llm_model():
    backend = _detect_backend()
    logger.info(
        "get_llm_model: backend=%r  BACKEND=%r  VERTEXAI=%r",
        backend,
        os.environ.get("BACKEND"),
        os.environ.get("GOOGLE_GENAI_USE_VERTEXAI"),
    )
    if backend == "gcp":
        return "gemini-2.5-flash"
    from google.adk.models.lite_llm import LiteLlm
    return LiteLlm(
        model=os.environ.get(
            "LM_STUDIO_MODEL",
            "openai/qwen3.5-9b-uncensored-hauhaucs-aggressive",
        ),
        api_base=os.environ.get("LM_STUDIO_BASE", "http://192.168.56.1:1234/v1"),
        api_key="lm-studio",
    )
