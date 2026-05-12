# Mini Wiki RAG Agent

**Live Demo**: [https://mini-wiki-rag-agent-1003640045325.us-central1.run.app](https://mini-wiki-rag-agent-1003640045325.us-central1.run.app)

A production RAG (Retrieval-Augmented Generation) agent built on **Google ADK**, backed by a Wikipedia passage index (~5,000 passages). The agent retrieves semantically relevant passages before every answer — it never answers from model memory alone.

A single `BACKEND` env var switches all backends between local dev and GCP production. The agent code never changes.

---

## Architecture

```mermaid
flowchart TD
    subgraph Local ["Local Dev (BACKEND=local)"]
        LM[LM Studio\nQwen / any GGUF]
        ST[sentence-transformers\nall-MiniLM-L6-v2\n384-dim]
        CH[(ChromaDB\nPersistent\ncosine similarity)]
    end

    subgraph GCP ["GCP Production (BACKEND=gcp)"]
        GM[Gemini 2.5 Flash]
        VE[Vertex AI\ntext-embedding-004\n768-dim]
        BQ[(BigQuery\nVECTOR_SEARCH\nzero idle cost)]
    end

    subgraph Agent ["Google ADK Agent"]
        RA[root_agent\nmini_wiki_rag_agent]
        RT[retrieve_passages\nADK Tool]
    end

    User((User)) -->|question| RA
    RA -->|"1 · always retrieve first"| RT
    RT -->|embed query| ST
    RT -->|embed query| VE
    ST -->|cosine search| CH
    VE -->|VECTOR_SEARCH| BQ
    CH -->|top-k passages| RT
    BQ -->|top-k passages| RT
    RT -->|passages + scores| RA
    RA -->|"2 · synthesize grounded answer"| LM
    RA -->|"2 · synthesize grounded answer"| GM
    LM -->|answer| User
    GM -->|answer| User

    classDef gcp fill:#1a73e8,stroke:#0d47a1,stroke-width:2px,color:#fff;
    classDef local fill:#34a853,stroke:#1e7e34,stroke-width:2px,color:#fff;
    classDef agent fill:#6366f1,stroke:#4f46e5,stroke-width:2px,color:#fff;
    classDef actor fill:#ea4335,stroke:#c62828,stroke-width:2px,color:#fff;

    class GM,VE,BQ gcp;
    class LM,ST,CH local;
    class RA,RT agent;
    class User actor;
```

---

## Tech Stack

| Layer | Local (`BACKEND=local`) | GCP (`BACKEND=gcp`) |
|---|---|---|
| **LLM** | LM Studio (LiteLLM proxy, any GGUF model) | Gemini 2.5 Flash |
| **Embeddings** | sentence-transformers `all-MiniLM-L6-v2` (384-dim, CUDA) | Vertex AI `text-embedding-004` (768-dim) |
| **Vector Store** | ChromaDB (cosine, persistent) | BigQuery `VECTOR_SEARCH` |
| **Agent Framework** | Google ADK 1.31.0 | Google ADK 1.31.0 |
| **Dataset** | `rag-datasets/rag-mini-wikipedia` (~5k passages) | same |
| **Serving** | `adk web` (local) | Cloud Run (scale-to-zero) |

---

## Eval Results

Evaluated on 127 factual QA pairs from `rag-mini-wikipedia` (73 yes/no questions skipped):

| Metric | Score |
|---|---|
| **Recall@5** | **0.70** |
| Backend | GCP (text-embedding-004) |
| Hits | 89 / 127 |

> Recall@5: fraction of questions where the correct answer appears in the top-5 retrieved passages (token overlap ≥ 40%).

---

## Project Structure

```
mini_wiki_rag_agent/
├── config.py               ← backend factory (get_embedder, get_vector_store, get_llm_model)
├── agent/
│   ├── __init__.py         ← exposes root_agent for ADK discovery
│   └── agent.py            ← ADK root_agent with retrieve_passages tool
├── rag/
│   ├── embedder.py         ← LocalEmbedder + VertexEmbedder
│   ├── vector_store.py     ← ChromaStore + BigQueryStore
│   └── retriever.py        ← lazy-init retrieve_passages() ADK tool
├── data/
│   ├── ingest.py           ← download dataset → embed → store
│   └── create_table.sql    ← BigQuery table schema
├── eval/
│   ├── evaluate.py         ← Recall@k on QA pairs
│   └── results.json        ← latest eval results
├── scripts/
│   └── predeploy_check.py  ← pre-deploy QA checks (7 checks)
├── requirements.txt
├── .env.example
└── .gcloudignore
```

---

## Quick Start — Local Dev

### Prerequisites
- Python 3.11+
- CUDA GPU recommended (RTX 3080 used during dev)
- [LM Studio](https://lmstudio.ai/) running with any GGUF model on `http://localhost:1234`

### 1 · Install dependencies

```bash
python -m venv venv && venv/Scripts/activate   # Windows
# source venv/bin/activate                      # Linux/Mac

pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install google-adk==1.31.0 litellm==1.83.7 sentence-transformers==3.4.1 \
    chromadb==1.5.9 datasets==3.6.0 huggingface-hub==0.30.2 rouge-score==0.1.2
```

### 2 · Configure environment

```bash
cp .env.example .env
# Edit .env — set BACKEND=local, point LM_STUDIO_BASE to your LM Studio URL
```

### 3 · Ingest Wikipedia passages

```bash
BACKEND=local python data/ingest.py
# Downloads ~5k passages, embeds with MiniLM (~30s on 3080), persists to ./chroma_db/
```

### 4 · Run the agent

```bash
adk web .
# Open http://localhost:8000 → select "agent" → ask a factual question
```

---

## GCP Production

### One-time setup

```bash
# Enable required APIs
gcloud services enable bigquery.googleapis.com aiplatform.googleapis.com \
    run.googleapis.com cloudbuild.googleapis.com

# Create BigQuery table
bq query --use_legacy_sql=false < data/create_table.sql
```

### Ingest to BigQuery

```bash
BACKEND=gcp GCP_PROJECT=<your-project> GOOGLE_GENAI_USE_VERTEXAI=1 python data/ingest.py
# Embeds with text-embedding-004 (~$0.002 one-time cost) and loads to BigQuery
```

### Pre-deploy checks

```bash
python scripts/predeploy_check.py
# Runs 7 checks: venv location, .env vars, requirements, project size,
# agent import simulation, Cloud Run env vars, BigQuery row count
```

### Deploy to Cloud Run

```bash
adk deploy cloud_run \
    --project=<your-project> \
    --region=us-central1 \
    --service_name=mini-wiki-rag-agent \
    --app_name=agent \
    --with_ui \
    /path/to/mini_wiki_rag_agent

# Set env vars on the deployed service
gcloud run services update mini-wiki-rag-agent \
    --set-env-vars BACKEND=gcp,GCP_PROJECT=<your-project>,GOOGLE_GENAI_USE_VERTEXAI=1 \
    --region=us-central1 --project=<your-project>
```

### Smoke test

```bash
# 1. Create a session
curl -s -X POST https://<service-url>/apps/agent/users/u1/sessions \
    -H "Content-Type: application/json" -d '{}'

# 2. Send a question (use session ID from step 1)
curl -s -X POST https://<service-url>/run \
    -H "Content-Type: application/json" \
    -d '{"app_name":"agent","user_id":"u1","session_id":"<session-id>",
         "new_message":{"role":"user","parts":[{"text":"Who invented the telephone?"}]}}'
```

---

## Eval

```bash
# Local
BACKEND=local python eval/evaluate.py --top-k 5 --max-samples 200

# GCP
BACKEND=gcp GCP_PROJECT=<your-project> GOOGLE_GENAI_USE_VERTEXAI=1 \
    python eval/evaluate.py --top-k 5 --max-samples 200
```

Results saved to `eval/results.json`.

---

## Cost Estimate (GCP)

| Resource | Cost |
|---|---|
| BigQuery storage (~30 MB) | ~$0.0005 / month |
| Vertex AI embeddings (query-time) | ~$0.00002 / query |
| Cloud Run | $0.00 idle (scale-to-zero) |
| **Total** | **< $1 / month** |

---

## Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Vector store (GCP) | BigQuery `VECTOR_SEARCH` | Zero idle cost, no provisioned infra |
| Embedding (local) | `all-MiniLM-L6-v2` | Fast on GPU, 384-dim, zero cost |
| Embedding (GCP) | `text-embedding-004` | Higher quality (~+7% Recall@5 vs MiniLM) |
| LLM (local) | LM Studio via LiteLLM | Reuse existing setup, zero cost |
| LLM (GCP) | Gemini 2.5 Flash | Fast, cheap per token |
| Agent framework | Google ADK 1.31.0 | Native Cloud Run deploy, tool calling |
| Lazy init | `retriever._init()` on first call | ADK imports all tools at startup — module-level init loads model weights unconditionally |
