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
│   ├── embedder.py         ← LocalEmbedder (MiniLM/CUDA) + VertexEmbedder (text-embedding-004)
│   ├── vector_store.py     ← ChromaStore (cosine) + BigQueryStore (VECTOR_SEARCH)
│   └── retriever.py        ← lazy-init retrieve_passages() ADK tool
├── data/
│   ├── ingest.py           ← download dataset → embed → store
│   └── create_table.sql    ← BigQuery table schema
├── eval/
│   ├── evaluate.py         ← Recall@k on QA pairs
│   └── results.json        ← latest eval results
├── scripts/
│   └── predeploy_check.py  ← 7-point pre-deploy QA checks
├── .env.example            ← all env vars documented
├── requirements.txt
└── .gcloudignore
```

---

## Step-by-Step: Local Dev

### Step 1 — Clone and create virtualenv

```bash
git clone https://github.com/<your-username>/mini_wiki_rag_agent.git
cd mini_wiki_rag_agent

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac
```

### Step 2 — Install dependencies

```bash
# PyTorch with CUDA (for GPU embedding — skip --index-url for CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# All other deps
pip install google-adk==1.31.0 litellm==1.83.7 sentence-transformers==3.4.1 \
    chromadb==1.5.9 datasets==3.6.0 huggingface-hub==0.30.2 rouge-score==0.1.2
```

### Step 3 — Configure environment

```bash
cp .env.example .env
```

Edit `.env`:

```env
BACKEND=local
CHROMA_DIR=./chroma_db
LM_STUDIO_BASE=http://localhost:1234/v1   # your LM Studio URL
LM_STUDIO_MODEL=openai/your-model-name   # must use openai/ prefix
```

> LM Studio must be running with a GGUF model loaded and the local server enabled.

### Step 4 — Download and embed the dataset

The dataset is [`rag-datasets/rag-mini-wikipedia`](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia) from Hugging Face — no Kaggle account required, `datasets` downloads it automatically.

```bash
python data/ingest.py
```

What this does:
1. Downloads ~5,000 Wikipedia passages via `datasets.load_dataset()`
2. Embeds them in batches of 512 using `sentence-transformers/all-MiniLM-L6-v2` on CUDA (~30s on RTX 3080)
3. Persists the vector index to `./chroma_db/` using ChromaDB (cosine similarity, HNSW)

Expected output:
```
Loading dataset 'rag-datasets/rag-mini-wikipedia'...
  5000 passages loaded.
Embedding 5000 passages (batch size 512)...
  [512/5000] stored
  [1024/5000] stored
  ...
  [5000/5000] stored
Ingestion complete.
```

Verify the index was created:
```bash
python -c "
from rag.retriever import retrieve_passages
results = retrieve_passages('moon landing', top_k=3)
for r in results:
    print(r['score'], r['meta']['title'], r['text'][:80])
"
```

### Step 5 — Run the agent locally

```bash
adk web .
```

Open [http://localhost:8000](http://localhost:8000), select **agent** from the dropdown, and ask a factual question. You'll see the `retrieve_passages` tool call in the Events trace before the answer.

### Step 6 — Run the eval

```bash
python eval/evaluate.py --top-k 5 --max-samples 200
```

Results are saved to `eval/results.json`. Expected Recall@5 ≈ 0.65–0.72 for MiniLM locally.

---

## Step-by-Step: GCP Production

### Step 1 — GCP project setup (one-time)

```bash
# Set your project
export GCP_PROJECT=your-project-id

# Enable required APIs
gcloud services enable bigquery.googleapis.com aiplatform.googleapis.com \
    run.googleapis.com cloudbuild.googleapis.com \
    --project=$GCP_PROJECT

# Authenticate for local GCP calls
gcloud auth application-default login
```

### Step 2 — Create the BigQuery table

```bash
bq query --use_legacy_sql=false --project=$GCP_PROJECT < data/create_table.sql
```

This creates `your-project.wiki_rag.passages` with schema:

```sql
passage_id  STRING
embedding   ARRAY<FLOAT64>   -- 768-dim (text-embedding-004)
text        STRING
title       STRING
```

Verify:
```bash
bq show $GCP_PROJECT:wiki_rag.passages
```

### Step 3 — Ingest to BigQuery

```bash
BACKEND=gcp GCP_PROJECT=$GCP_PROJECT GOOGLE_GENAI_USE_VERTEXAI=1 python data/ingest.py
```

What this does:
1. Downloads the same ~5,000 passages from Hugging Face
2. Embeds in batches of 50 using Vertex AI `text-embedding-004` (768-dim)
3. Streams rows into BigQuery in chunks of 500

> **Cost**: ~$0.002 one-time (5k passages × 768-dim via Vertex AI Embeddings API)

Verify row count:
```bash
bq query --use_legacy_sql=false \
    "SELECT COUNT(*) as rows FROM \`$GCP_PROJECT.wiki_rag.passages\`"
# Expected: ~5000
```

### Step 4 — Run the eval on GCP

```bash
BACKEND=gcp GCP_PROJECT=$GCP_PROJECT GOOGLE_GENAI_USE_VERTEXAI=1 \
    python eval/evaluate.py --top-k 5 --max-samples 200
```

Expected Recall@5 ≈ 0.70–0.75 (text-embedding-004 outperforms MiniLM).

### Step 5 — Pre-deploy checks

```bash
python scripts/predeploy_check.py
```

This runs 7 checks before deploying:
1. `venv/` not inside project (would cause ~3 GB upload)
2. `.env` exists at repo root with required vars
3. `requirements.txt` has no local-only packages (`litellm`, `torch`, etc.)
4. Project size < 100 MB
5. `root_agent` importable under Cloud Run env vars (simulates container)
6. `.env` excluded from upload via `.gcloudignore`
7. BigQuery table exists and has rows

Fix any `[FAIL]` before continuing.

### Step 6 — Deploy to Cloud Run

```bash
adk deploy cloud_run \
    --project=$GCP_PROJECT \
    --region=us-central1 \
    --service_name=mini-wiki-rag-agent \
    --app_name=agent \
    --with_ui \
    /path/to/mini_wiki_rag_agent
```

After the build completes, set the required env vars on the running service:

```bash
gcloud run services update mini-wiki-rag-agent \
    --set-env-vars BACKEND=gcp,GCP_PROJECT=$GCP_PROJECT,GOOGLE_GENAI_USE_VERTEXAI=1 \
    --region=us-central1 \
    --project=$GCP_PROJECT
```

> **Why this step?** ADK's deploy copies `.env` into the container (`.gcloudignore` is ignored by ADK). To avoid secrets in the image and prevent `.env` from overriding Cloud Run env vars, the required vars must be set directly on the service.

### Step 7 — Smoke test

The ADK API server requires a session before running. Create one, then query:

```bash
BASE_URL=https://mini-wiki-rag-agent-<hash>.us-central1.run.app

# 1. Create a session
SESSION=$(curl -s -X POST $BASE_URL/apps/agent/users/u1/sessions \
    -H "Content-Type: application/json" -d '{}' | python -c "import sys,json; print(json.load(sys.stdin)['id'])")

echo "Session: $SESSION"

# 2. Ask a question
curl -s -X POST $BASE_URL/run \
    -H "Content-Type: application/json" \
    -d "{\"app_name\":\"agent\",\"user_id\":\"u1\",\"session_id\":\"$SESSION\",
         \"new_message\":{\"role\":\"user\",\"parts\":[{\"text\":\"Who invented the telephone?\"}]}}" \
    | python -m json.tool
```

Or open the service URL in a browser for the ADK web UI.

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
| Vector store (GCP) | BigQuery `VECTOR_SEARCH` | Zero idle cost — no provisioned infra like Pinecone or Vertex AI Vector Search |
| Embedding (local) | `all-MiniLM-L6-v2` | Fast on GPU, 384-dim, zero cost |
| Embedding (GCP) | `text-embedding-004` | Higher quality (~+7% Recall@5 vs MiniLM) |
| LLM (local) | LM Studio via LiteLLM | Reuse existing setup, zero cost |
| LLM (GCP) | Gemini 2.5 Flash | Fast, cheap per token |
| Agent framework | Google ADK 1.31.0 | Native Cloud Run deploy, tool calling |
| Lazy init | `retriever._init()` on first call | ADK imports all tools at startup — module-level init would load model weights unconditionally |
| Backend detection | Whitelist + VERTEXAI fallback | `.env` parsed as single line on Cloud Run — whitelist prevents corrupted value from selecting wrong backend |
