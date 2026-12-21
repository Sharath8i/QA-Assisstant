"""Streamlit web app: upload PDFs, build the knowledge base, and chat with it.

Run:  streamlit run app.py
"""
import os
from pathlib import Path

import streamlit as st

import config
from rag.ingest import find_pdfs, load_pdfs, split_documents
from rag.qa import answer_question, get_llm
from rag.store import build_vector_store, count_chunks, get_embeddings, load_vector_store

UPLOAD_DIR = Path("data/uploads")
SAMPLE_DIR = Path("data/sample_docs")

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model ...")
def cached_embeddings():
    return get_embeddings()


@st.cache_resource
def cached_llm():
    return get_llm()


def build_knowledge_base(pdf_paths, chunk_size, chunk_overlap):
    pages = load_pdfs(pdf_paths)
    chunks = split_documents(pages, chunk_size, chunk_overlap)
    st.session_state.store = build_vector_store(chunks, cached_embeddings())
    st.session_state.messages = []
    st.session_state.files = [Path(p).name for p in pdf_paths]
    return len(pages), len(chunks)


# ---------- Sidebar: documents and settings ----------
with st.sidebar:
    st.header("1. Add documents")
    uploads = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)

    with st.expander("Settings"):
        chunk_size = st.slider("Chunk size (characters)", 200, 2000, config.CHUNK_SIZE, 100)
        chunk_overlap = st.slider("Chunk overlap", 0, 400, config.CHUNK_OVERLAP, 25)
        top_k = st.slider("Chunks sent to Claude (top-k)", 1, 10, config.TOP_K)

    col1, col2 = st.columns(2)
    if col1.button("Build", type="primary", disabled=not uploads, use_container_width=True):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        paths = []
        for f in uploads:
            path = UPLOAD_DIR / Path(f.name).name
            path.write_bytes(f.getbuffer())
            paths.append(path)
        with st.spinner("Reading, chunking and embedding ..."):
            n_pages, n_chunks = build_knowledge_base(paths, chunk_size, chunk_overlap)
        st.success(f"Ready: {n_pages} pages → {n_chunks} chunks")

    if col2.button("Use sample", use_container_width=True):
        with st.spinner("Building from the sample handbook ..."):
            n_pages, n_chunks = build_knowledge_base(find_pdfs(SAMPLE_DIR), chunk_size, chunk_overlap)
        st.success(f"Ready: {n_pages} pages → {n_chunks} chunks")

    if st.session_state.get("files"):
        st.caption("Loaded: " + ", ".join(st.session_state.files))

# Re-open the saved database after a page refresh
if "store" not in st.session_state and Path(config.CHROMA_DIR).exists():
    saved = load_vector_store(cached_embeddings())
    if count_chunks(saved) > 0:
        st.session_state.store = saved
st.session_state.setdefault("messages", [])

# ---------- Main area: chat ----------
st.title("📄 Document Q&A Assistant")
st.write("Ask questions about your PDFs. Answers come only from the documents, with sources.")

if not os.getenv("ANTHROPIC_API_KEY"):
    st.error("ANTHROPIC_API_KEY is missing. Add it to your .env file and restart the app.")
    st.stop()

if "store" not in st.session_state:
    st.info("Upload PDFs and click **Build**, or click **Use sample** to try it.")
    st.stop()


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['number']}] {s['source']} — page {s['page']}** · similarity {s['score']}")
            st.caption(s["text"][:600] + ("…" if len(s["text"]) > 600 else ""))


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources"))

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and asking Claude ..."):
            try:
                result = answer_question(question, st.session_state.store, cached_llm(), k=top_k)
            except Exception as err:  # show API/network errors in the app instead of crashing
                result = {"answer": f"Something went wrong: {err}", "sources": []}
        st.markdown(result["answer"])
        show_sources(result["sources"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    )
