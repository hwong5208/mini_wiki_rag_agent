CREATE OR REPLACE TABLE `mini-wiki-rag-agent.wiki_rag.passages` (
  passage_id STRING,
  embedding ARRAY<FLOAT64>,
  text STRING,
  title STRING
)
