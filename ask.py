"""Ask questions from the terminal (run ingest.py first).

Usage:
    python ask.py                              # interactive
    python ask.py "How many leave days do I get?"
"""
import sys

from rag.qa import answer_question, get_llm
from rag.store import count_chunks, get_embeddings, load_vector_store


def show(result: dict) -> None:
    print("\nAnswer:\n" + result["answer"])
    if result["sources"]:
        print("\nSources:")
        for s in result["sources"]:
            print(f"  [{s['number']}] {s['source']}, page {s['page']} (similarity {s['score']})")
    print()


def main() -> None:
    store = load_vector_store(get_embeddings())
    if count_chunks(store) == 0:
        sys.exit("The knowledge base is empty. Run:  python ingest.py")
    llm = get_llm()

    if len(sys.argv) > 1:
        show(answer_question(" ".join(sys.argv[1:]), store, llm))
        return

    print("Ask a question about your documents (type 'exit' to quit).")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        show(answer_question(question, store, llm))


if __name__ == "__main__":
    main()
