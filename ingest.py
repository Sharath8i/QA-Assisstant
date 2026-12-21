"""Build the knowledge base from a folder of PDFs.

Usage:
    python ingest.py                      # uses data/sample_docs
    python ingest.py path/to/your/pdfs
"""
import sys

import config
from rag.ingest import find_pdfs, load_pdfs, split_documents
from rag.store import build_vector_store, count_chunks, get_embeddings


def main() -> None:
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/sample_docs"
    pdfs = find_pdfs(folder)
    if not pdfs:
        sys.exit(f"No PDF files found in '{folder}'.")

    print(f"1) Reading {len(pdfs)} PDF file(s) from '{folder}' ...")
    pages = load_pdfs(pdfs)
    print(f"   {len(pages)} page(s) with text")

    print(f"2) Splitting into chunks (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}) ...")
    chunks = split_documents(pages, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    print(f"   {len(chunks)} chunk(s)")

    print(f"3) Creating embeddings with '{config.EMBEDDING_MODEL}' and saving to ChromaDB ...")
    store = build_vector_store(chunks, get_embeddings())
    print(f"   Saved {count_chunks(store)} chunk(s) to '{config.CHROMA_DIR}/'")
    print("Done. Now run:  python ask.py   or   streamlit run app.py")


if __name__ == "__main__":
    main()
