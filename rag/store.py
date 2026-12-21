"""Step 2 of RAG: turn chunks into embeddings and save them in ChromaDB."""
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import config


def get_embeddings(model_name: str = config.EMBEDDING_MODEL) -> Embeddings:
    """Load the Sentence Transformers model that converts text into vectors."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def _open_store(embeddings: Embeddings, persist_dir: str | None) -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_dir,  # None = keep in memory only
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_vector_store(
    chunks: list[Document],
    embeddings: Embeddings,
    persist_dir: str | None = config.CHROMA_DIR,
) -> Chroma:
    """Create a fresh vector database from the chunks (old data is cleared first)."""
    store = _open_store(embeddings, persist_dir)
    store.reset_collection()
    if chunks:
        store.add_documents(chunks)
    return store


def load_vector_store(
    embeddings: Embeddings, persist_dir: str = config.CHROMA_DIR
) -> Chroma:
    """Open the vector database that was saved earlier."""
    return _open_store(embeddings, persist_dir)


def count_chunks(store: Chroma) -> int:
    return store._collection.count()
