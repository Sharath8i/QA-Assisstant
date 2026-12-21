"""Step 1 of RAG: read PDF files and split them into small chunks."""
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def find_pdfs(folder: str | Path) -> list[Path]:
    """Return every PDF inside a folder (including sub-folders)."""
    return sorted(Path(folder).rglob("*.pdf"))


def load_pdfs(paths: list[str | Path]) -> list[Document]:
    """Read each PDF page as one Document and remember the file name and page number."""
    pages: list[Document] = []
    for path in paths:
        path = Path(path)
        for number, page in enumerate(PdfReader(path).pages, start=1):
            text = page.extract_text() or ""
            if not text.strip():
                continue  # skip empty or image-only (scanned) pages
            pages.append(
                Document(page_content=text, metadata={"source": path.name, "page": number})
            )
    return pages


def split_documents(
    pages: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Cut pages into overlapping chunks.

    The splitter tries to break at paragraphs first, then lines, then sentences,
    so each chunk keeps a complete idea where possible. The overlap stops an
    answer from being lost when it falls on the border between two chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks
