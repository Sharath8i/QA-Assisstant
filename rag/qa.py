"""Step 3 of RAG: find the most relevant chunks and ask Claude to answer from them."""
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

import config

NOT_FOUND = "I couldn't find this in the uploaded documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the document excerpts you are given.

Rules:
- Use only facts from the excerpts. Do not add outside knowledge or guesses.
- After each fact, cite the excerpt it came from, like [1] or [2].
- If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND}"
- Keep the answer short, clear and in plain language."""


def get_llm(model: str = config.CLAUDE_MODEL) -> BaseChatModel:
    """Create the Claude chat model. Needs ANTHROPIC_API_KEY in your .env file."""
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model, temperature=0, max_tokens=1024)


def retrieve(
    store: Chroma, question: str, k: int = config.TOP_K, min_score: float = config.MIN_SCORE
) -> list[tuple[Document, float]]:
    """Return the top-k chunks most similar to the question, dropping weak matches."""
    results = store.similarity_search_with_relevance_scores(question, k=k)
    return [(doc, score) for doc, score in results if score >= min_score]


def build_context(results: list[tuple[Document, float]]) -> str:
    """Number each excerpt so Claude can cite it as [1], [2], ..."""
    parts = []
    for i, (doc, _score) in enumerate(results, start=1):
        where = f"{doc.metadata.get('source', 'unknown')}, page {doc.metadata.get('page', '?')}"
        parts.append(f"[{i}] ({where})\n{doc.page_content.strip()}")
    return "\n\n".join(parts)


def _message_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if isinstance(block, dict))


def answer_question(
    question: str,
    store: Chroma,
    llm: BaseChatModel,
    k: int = config.TOP_K,
    min_score: float = config.MIN_SCORE,
) -> dict:
    """Full RAG answer: retrieve -> build prompt -> ask Claude -> return answer + sources."""
    results = retrieve(store, question, k=k, min_score=min_score)

    # Nothing relevant found: say so instead of letting the model guess.
    if not results:
        return {"answer": NOT_FOUND, "sources": []}

    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Document excerpts:\n\n{build_context(results)}\n\nQuestion: {question}"),
    ]
    answer = _message_text(llm.invoke(messages)).strip()

    sources = [
        {
            "number": i,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "?"),
            "score": round(score, 3),
            "text": doc.page_content.strip(),
        }
        for i, (doc, score) in enumerate(results, start=1)
    ]
    return {"answer": answer, "sources": sources}
