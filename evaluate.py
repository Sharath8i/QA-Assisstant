"""Compare chunk sizes: which setting finds the right text most often?

For each test question we know a few words the correct chunk must contain.
For every chunk size we rebuild the index (in memory) and check whether those
words appear in the top-k retrieved chunks. No Claude calls, so it is free.

Usage:
    python evaluate.py
    python evaluate.py --sizes 300 500 800 1200 --k 3
"""
import argparse
import json

import config
from rag.ingest import find_pdfs, load_pdfs, split_documents
from rag.store import build_vector_store, get_embeddings


def is_hit(chunks_text: str, keywords: list[str]) -> bool:
    text = chunks_text.lower()
    return all(word.lower() in text for word in keywords)


def evaluate(pages, questions, embeddings, chunk_size, overlap, k):
    chunks = split_documents(pages, chunk_size, overlap)
    store = build_vector_store(chunks, embeddings, persist_dir=None)
    hits = 0
    misses = []
    for item in questions:
        results = store.similarity_search(item["question"], k=k)
        if is_hit(" ".join(doc.page_content for doc in results), item["expected_keywords"]):
            hits += 1
        else:
            misses.append(item["question"])
    return len(chunks), hits, misses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="data/sample_docs")
    parser.add_argument("--questions", default="data/eval_questions.json")
    parser.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800, 1200])
    parser.add_argument("--overlap-ratio", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=config.TOP_K)
    args = parser.parse_args()

    pages = load_pdfs(find_pdfs(args.docs))
    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)
    embeddings = get_embeddings()

    print(f"{len(questions)} questions, top-k = {args.k}\n")
    print(f"{'Chunk size':>10} | {'Chunks':>6} | {'Hit rate':>8}")
    print("-" * 32)
    best = None
    for size in args.sizes:
        overlap = int(size * args.overlap_ratio)
        n_chunks, hits, misses = evaluate(pages, questions, embeddings, size, overlap, args.k)
        rate = hits / len(questions)
        print(f"{size:>10} | {n_chunks:>6} | {rate:>7.0%}")
        for q in misses:
            print(f"{'':>13}missed: {q}")
        if best is None or rate > best[1]:
            best = (size, rate)
    print(f"\nBest chunk size here: {best[0]} ({best[1]:.0%} of questions found the right text)")


if __name__ == "__main__":
    main()
