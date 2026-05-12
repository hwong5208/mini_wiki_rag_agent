"""Embedder implementations.

LocalEmbedder  — sentence-transformers on local GPU (3080).
VertexEmbedder — Vertex AI text-embedding-004 (GCP).
"""
from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of strings, return list of float vectors."""
        ...


class LocalEmbedder(BaseEmbedder):
    """Uses sentence-transformers/all-MiniLM-L6-v2 on CUDA (384-dim)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name, device="cuda")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(
            texts,
            batch_size=128,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return vecs.tolist()


class VertexEmbedder(BaseEmbedder):
    """Uses Vertex AI text-embedding-004 (768-dim). Requires GCP auth."""

    def __init__(self, project: str, location: str = "us-central1", model: str = "text-embedding-004"):
        from google.cloud import aiplatform
        from vertexai.preview.language_models import TextEmbeddingModel
        aiplatform.init(project=project, location=location)
        self._model = TextEmbeddingModel.from_pretrained(model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Vertex AI limit: 20k tokens per call (~50 passages to stay safe)
        import time
        results = []
        for i in range(0, len(texts), 50):
            batch = texts[i : i + 50]
            for attempt in range(5):
                try:
                    embeddings = self._model.get_embeddings(batch)
                    results.extend([e.values for e in embeddings])
                    break
                except Exception as e:
                    if attempt == 4:
                        raise
                    wait = 2 ** attempt
                    print(f"  Vertex AI error (attempt {attempt+1}/5), retrying in {wait}s: {e}")
                    time.sleep(wait)
        return results
