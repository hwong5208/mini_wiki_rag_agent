from rag.retriever import retrieve_passages

results = retrieve_passages("moon landing", 3)
for r in results:
    print(f"[{r['score']:.3f}] {r['text'][:120]}")
    print()
