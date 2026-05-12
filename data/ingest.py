"""Download rag-mini-wikipedia, embed all passages, store in the configured backend.

Usage:
    # Local (default)
    python data/ingest.py

    # GCP
    BACKEND=gcp GCP_PROJECT=your-project python data/ingest.py

The script is idempotent — ChromaDB uses upsert, BigQuery overwrites on re-run
(truncate the BQ table manually if you need a clean reload for GCP).
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from datasets import load_dataset
from config import get_embedder, get_vector_store

DATASET_NAME = "rag-datasets/rag-mini-wikipedia"
DATASET_CONFIG = "text-corpus"
DATASET_SPLIT = "passages"
_LOCAL_BATCH = 512   # safe for 3080 10GB with all-MiniLM-L6-v2
_GCP_BATCH   = 50    # Vertex AI: ~50 passages keeps well under 20k token limit


def main():
    print(f"Loading dataset {DATASET_NAME!r}...")
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split=DATASET_SPLIT)
    print(f"  {len(ds)} passages loaded.")

    embedder = get_embedder()
    store = get_vector_store()

    backend = os.environ.get("BACKEND", "local").lower()
    batch_size = _GCP_BATCH if backend == "gcp" else _LOCAL_BATCH

    texts = [row["passage"] for row in ds]
    ids = [str(row["id"]) for row in ds]
    metadatas = [
        {
            "title": row.get("title", ""),
            "wiki_id": str(row.get("wiki_id", "")),
        }
        for row in ds
    ]

    print(f"Embedding {len(texts)} passages (batch size {batch_size})...")
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        batch_texts = texts[start:end]
        batch_ids = ids[start:end]
        batch_meta = metadatas[start:end]

        embeddings = embedder.embed(batch_texts)
        store.upsert(batch_ids, embeddings, batch_texts, batch_meta)
        print(f"  [{end}/{len(texts)}] stored")

    print("Ingestion complete.")


if __name__ == "__main__":
    main()
