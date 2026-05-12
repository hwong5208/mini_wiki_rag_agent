"""Evaluate retrieval Recall@k on the rag-mini-wikipedia QA pairs.

Metric: Recall@k — for each question, check if any of the top-k retrieved
passages contains enough of the ground-truth answer's key terms (≥40% overlap).

Usage:
    # Local
    python eval/evaluate.py

    # GCP
    BACKEND=gcp GCP_PROJECT=your-project python eval/evaluate.py

    # Options
    python eval/evaluate.py --top-k 5 --max-samples 200
"""
import sys
import os
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from datasets import load_dataset
from rag.retriever import retrieve_passages

STOPWORDS = {
    "the", "a", "an", "is", "was", "were", "are", "of", "in", "to",
    "and", "or", "it", "its", "that", "this", "with", "for", "on",
    "at", "by", "from", "be", "has", "had", "have",
}


def answer_tokens(answer: str) -> set[str]:
    tokens = set(answer.lower().split())
    return tokens - STOPWORDS


YES_NO = {"yes", "no"}


def recall_hit(question: str, answer: str, top_k: int) -> bool:
    """True if any retrieved passage contains ≥40% of the answer's key tokens."""
    passages = retrieve_passages(question, top_k=top_k)
    key_tokens = answer_tokens(answer)
    if not key_tokens or key_tokens <= YES_NO:
        return False
    for p in passages:
        passage_lower = p["text"].lower()
        overlap = sum(1 for t in key_tokens if t in passage_lower)
        if overlap / len(key_tokens) >= 0.4:
            return True
    return False


def main(top_k: int = 5, max_samples: int = 200, debug_misses: int = 0):
    print("Loading QA dataset...")
    ds = load_dataset(
        "rag-datasets/rag-mini-wikipedia",
        "question-answer",
        split="test",
    )
    samples = list(ds)[:max_samples]
    print(f"  Evaluating {len(samples)} QA pairs at Recall@{top_k}...\n")

    hits = 0
    skipped = 0
    results = []
    misses_shown = 0

    for i, row in enumerate(samples):
        q = row["question"]
        a = row["answer"]
        key_tokens = answer_tokens(a)

        if not key_tokens or key_tokens <= YES_NO:
            skipped += 1
            results.append({"question": q, "answer": a, "hit": None, "skipped": True})
            continue

        passages = retrieve_passages(q, top_k=top_k)
        hit = False
        for p in passages:
            passage_lower = p["text"].lower()
            overlap = sum(1 for t in key_tokens if t in passage_lower)
            if overlap / len(key_tokens) >= 0.4:
                hit = True
                break

        hits += int(hit)
        results.append({"question": q, "answer": a, "hit": hit, "skipped": False})

        if not hit and misses_shown < debug_misses:
            misses_shown += 1
            best_overlap = 0
            best_passage = ""
            for p in passages:
                pl = p["text"].lower()
                ov = sum(1 for t in key_tokens if t in pl) / len(key_tokens)
                if ov > best_overlap:
                    best_overlap = ov
                    best_passage = p["text"]
            print(f"\n--- MISS #{misses_shown} ---")
            print(f"  Q: {q}")
            print(f"  A: {a}  (tokens: {key_tokens})")
            print(f"  Best overlap: {best_overlap:.2f}")
            print(f"  Best passage: {best_passage[:200]}")
            print()

        evaluated = i + 1 - skipped
        if (i + 1) % 20 == 0:
            running_recall = hits / evaluated if evaluated else 0
            print(f"  [{i+1:>3}/{len(samples)}] running Recall@{top_k}: {running_recall:.3f}  (skipped {skipped} yes/no)")

    evaluated = len(samples) - skipped
    recall = hits / evaluated if evaluated else 0
    print(f"\nFinal Recall@{top_k}: {recall:.4f}  ({hits}/{evaluated} factual hits, {skipped} yes/no skipped)")

    output = {
        "recall_at_k": round(recall, 4),
        "top_k": top_k,
        "hits": hits,
        "n_evaluated": evaluated,
        "n_skipped_yesno": skipped,
        "backend": os.environ.get("BACKEND", "local"),
    }

    os.makedirs("eval", exist_ok=True)
    with open("eval/results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to eval/results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval recall.")
    parser.add_argument("--top-k", type=int, default=5, help="Passages to retrieve per question")
    parser.add_argument("--max-samples", type=int, default=200, help="QA pairs to evaluate")
    parser.add_argument("--debug-misses", type=int, default=0, help="Print N failing cases for inspection")
    args = parser.parse_args()
    main(args.top_k, args.max_samples, args.debug_misses)
