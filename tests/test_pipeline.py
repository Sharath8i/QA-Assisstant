"""Offline tests: no internet, no API key needed.

A simple word-count embedding stands in for Sentence Transformers,
and a fake model stands in for Claude, so we can test our own logic.
Run:  pytest -q
"""
import hashlib
import math
import re
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.ingest import find_pdfs, load_pdfs, split_documents  # noqa: E402
from rag.qa import NOT_FOUND, answer_question, build_context, retrieve  # noqa: E402
from rag.store import build_vector_store, count_chunks  # noqa: E402

SAMPLE_DIR = ROOT / "data" / "sample_docs"


class WordEmbeddings(Embeddings):
    """Turns text into a vector of hashed word counts (good enough for tests)."""

    dim = 512

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) > 2:
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class FakeClaude:
    """Records the prompt it receives and returns a fixed reply."""

    def __init__(self, reply="Employees get 18 days of earned leave [1]."):
        self.reply = reply
        self.last_messages = None

    def invoke(self, messages):
        self.last_messages = messages
        return AIMessage(content=self.reply)


@pytest.fixture(scope="module")
def chunks():
    pages = load_pdfs(find_pdfs(SAMPLE_DIR))
    return split_documents(pages, chunk_size=500, chunk_overlap=100)


@pytest.fixture(scope="module")
def store(chunks):
    return build_vector_store(chunks, WordEmbeddings(), persist_dir=None)


def test_pdf_is_loaded_with_page_numbers():
    pages = load_pdfs(find_pdfs(SAMPLE_DIR))
    assert len(pages) == 3
    assert [p.metadata["page"] for p in pages] == [1, 2, 3]
    assert pages[0].metadata["source"] == "employee_handbook_sample.pdf"


def test_chunks_respect_size_and_keep_metadata(chunks):
    assert len(chunks) > 5
    assert all(len(c.page_content) <= 500 for c in chunks)
    assert all("source" in c.metadata and "page" in c.metadata for c in chunks)


def test_smaller_chunks_make_more_chunks():
    pages = load_pdfs(find_pdfs(SAMPLE_DIR))
    assert len(split_documents(pages, 300, 50)) > len(split_documents(pages, 1200, 200))


def test_store_holds_every_chunk(store, chunks):
    assert count_chunks(store) == len(chunks)


def test_retrieval_finds_the_right_chunk(store):
    results = retrieve(store, "How many days of paid earned leave per year?", k=3, min_score=0.0)
    assert any("18 days of paid earned leave" in doc.page_content for doc, _ in results)


def test_context_is_numbered_with_sources(store):
    results = retrieve(store, "password length", k=2, min_score=0.0)
    context = build_context(results)
    assert context.startswith("[1] (employee_handbook_sample.pdf, page ")
    assert "[2]" in context


def test_answer_includes_sources_and_sends_excerpts_to_model(store):
    llm = FakeClaude()
    result = answer_question("How many earned leave days do I get?", store, llm, k=3, min_score=0.0)
    assert result["answer"] == "Employees get 18 days of earned leave [1]."
    assert len(result["sources"]) == 3
    assert result["sources"][0]["number"] == 1
    system, human = llm.last_messages
    assert "ONLY" in system[1]
    assert "Question: How many earned leave days do I get?" in human[1]
    assert "Document excerpts" in human[1]


def test_no_relevant_chunks_means_no_model_call(store):
    llm = FakeClaude()
    result = answer_question("quantum chromodynamics", store, llm, min_score=0.99)
    assert result == {"answer": NOT_FOUND, "sources": []}
    assert llm.last_messages is None
