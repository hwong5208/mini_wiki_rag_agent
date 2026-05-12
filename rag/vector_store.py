"""Vector store implementations.

ChromaStore   — local persistent ChromaDB (cosine similarity).
BigQueryStore — GCP BigQuery with VECTOR_SEARCH (zero idle cost).
"""
import json
from abc import ABC, abstractmethod


class BaseVectorStore(ABC):
    @abstractmethod
    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        ...

    @abstractmethod
    def query(self, embedding: list[float], top_k: int = 5) -> list[dict]:
        """Return top_k passages as list of {text, meta, score}."""
        ...


class ChromaStore(BaseVectorStore):
    """Persistent local ChromaDB using cosine similarity."""

    def __init__(self, persist_dir: str = "./chroma_db"):
        import chromadb
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._col = self._client.get_or_create_collection(
            "wiki_passages",
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, ids, embeddings, documents, metadatas):
        self._col.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def query(self, embedding, top_k=5):
        res = self._col.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        passages = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            # Chroma cosine distance: 0=identical, 2=opposite → convert to similarity
            passages.append({"text": doc, "meta": meta, "score": round(1 - dist, 4)})
        return passages


class BigQueryStore(BaseVectorStore):
    """BigQuery vector store using VECTOR_SEARCH — zero idle cost, on-demand billing."""

    def __init__(self, project: str, dataset: str, table: str):
        from google.cloud import bigquery
        self._client = bigquery.Client(project=project)
        self._table_id = f"{project}.{dataset}.{table}"

    def upsert(self, ids, embeddings, documents, metadatas):
        rows = [
            {
                "passage_id": id_,
                "embedding": emb,
                "text": doc,
                "title": meta.get("title", ""),
            }
            for id_, emb, doc, meta in zip(ids, embeddings, documents, metadatas)
        ]
        # BQ streaming insert in chunks of 500
        for i in range(0, len(rows), 500):
            errors = self._client.insert_rows_json(self._table_id, rows[i : i + 500])
            if errors:
                raise RuntimeError(f"BigQuery insert errors: {errors}")

    def query(self, embedding, top_k=5):
        # VECTOR_SEARCH requires embedding as JSON array literal — not parameterizable
        emb_str = json.dumps(embedding)
        sql = f"""
        SELECT base.text, base.title, distance
        FROM VECTOR_SEARCH(
          TABLE `{self._table_id}`,
          'embedding',
          (SELECT {emb_str} AS embedding),
          top_k => {top_k},
          distance_type => 'COSINE'
        )
        ORDER BY distance ASC
        """
        results = []
        for row in self._client.query(sql).result():
            results.append({
                "text": row.text,
                "meta": {"title": row.title},
                "score": round(1 - row.distance, 4),
            })
        return results
