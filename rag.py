"""A small PDF RAG system based on the Instagram carousel screenshots.

Commands:
    python rag.py index handbook.pdf
    python rag.py ask "How many vacation days?"
    python rag.py chat

The implementation uses OpenAI for embeddings and generation, and ChromaDB
for local vector storage.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()


def positive_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero.")
    return value


def non_negative_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer.") from exc
    if value < 0:
        raise RuntimeError(f"{name} must be zero or greater.")
    return value


EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "handbook")
CHUNK_SIZE = positive_int_env("CHUNK_SIZE", 300)
CHUNK_OVERLAP = non_negative_int_env("CHUNK_OVERLAP", 50)
TOP_K = positive_int_env("TOP_K", 3)

if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise RuntimeError("CHUNK_OVERLAP must be at least 0 and smaller than CHUNK_SIZE.")


def get_openai_client() -> OpenAI:
    """Create the API client and provide a clear error if the key is missing."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to a .env file or your environment."
        )
    return OpenAI()


def get_collection():
    """Return a persistent Chroma collection (it survives program restarts)."""
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    return db.get_or_create_collection(name=COLLECTION_NAME)


def load_pdf(pdf_path: str | Path) -> list[dict[str, int | str]]:
    """Extract one text string per PDF page, retaining its 1-based page number."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path.resolve()}")

    reader = PdfReader(str(path))
    pages: list[dict[str, int | str]] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text, "page": page_number})

    if not pages:
        raise ValueError(
            "No extractable text was found. The PDF may be scanned; run OCR first."
        )
    return pages


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks, as in the carousel."""
    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Chunk overlap must be at least 0 and smaller than chunk size.")

    step = size - overlap
    return [text[start : start + size] for start in range(0, len(text), step)]


def make_chunks(pages: Iterable[dict[str, int | str]]) -> list[dict[str, int | str]]:
    chunks: list[dict[str, int | str]] = []
    for page in pages:
        page_number = int(page["page"])
        for piece in chunk_text(str(page["text"])):
            if piece.strip():
                chunks.append({"text": piece, "page": page_number})
    return chunks


def embed_texts(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts in one API request."""
    if not texts:
        return []
    result = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    # Preserve the original input order using each embedding's index.
    return [item.embedding for item in sorted(result.data, key=lambda item: item.index)]


def index_pdf(pdf_path: str | Path) -> int:
    """Read, chunk, embed, and store a PDF in ChromaDB."""
    client = get_openai_client()
    pdf_path = Path(pdf_path).resolve()
    pages = load_pdf(pdf_path)
    chunks = make_chunks(pages)

    if not chunks:
        raise ValueError("The PDF produced no non-empty text chunks.")

    vectors = embed_texts(client, [str(chunk["text"]) for chunk in chunks])
    collection = get_collection()
    source = str(pdf_path)

    # Remove the previous index of this same PDF so re-indexing does not leave
    # outdated chunks behind. Other PDFs in the collection are left untouched.
    collection.delete(where={"source": source})

    ids = [f"{source}::chunk-{i}" for i in range(len(chunks))]
    documents = [str(chunk["text"]) for chunk in chunks]
    metadatas = [
        {"page": int(chunk["page"]), "source": source, "chunk": i}
        for i, chunk in enumerate(chunks)
    ]

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors,
    )

    print(f"Indexed {len(pages)} text pages into {len(chunks)} chunks.")
    print(f"Chroma collection: {COLLECTION_NAME} ({CHROMA_PATH})")
    return len(chunks)


def search(question: str, k: int = TOP_K) -> tuple[list[str], list[dict]]:
    """Find the k nearest chunks to a question using vector similarity."""
    if not question.strip():
        raise ValueError("Please enter a non-empty question.")
    if k <= 0:
        raise ValueError("The number of retrieved chunks must be greater than zero.")

    client = get_openai_client()
    collection = get_collection()
    document_count = collection.count()
    if document_count == 0:
        raise RuntimeError("The vector database is empty. Run the index command first.")

    query_vector = embed_texts(client, [question])[0]
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(k, document_count),
    )
    documents = result.get("documents", [[]])[0] or []
    metadatas = result.get("metadatas", [[]])[0] or []
    return documents, metadatas


def build_prompt(documents: list[str], question: str, metadatas: list[dict]) -> str:
    """Build a grounded prompt and include the PDF page for each chunk."""
    context_parts = []
    for document, metadata in zip(documents, metadatas):
        page_number = metadata.get("page", "unknown")
        context_parts.append(f"[PDF page {page_number}]\n{document}")
    context = "\n\n---\n\n".join(context_parts)

    return f"""Answer only from the context below.
If the answer is not in the context, say \"I don't know based on this PDF.\"
Do not invent details. When possible, cite the PDF page number shown in the context.

Context:
{context}

Question: {question}
"""


def answer(prompt: str) -> str:
    """Generate an answer from the retrieved context."""
    client = get_openai_client()
    response = client.responses.create(
        model=CHAT_MODEL,
        input=prompt,
    )
    return response.output_text.strip()


def rag(question: str) -> str:
    """Run retrieval + prompt construction + generation for one question."""
    documents, metadatas = search(question)
    if not documents:
        return "I don't know based on this PDF. No relevant text was retrieved."
    prompt = build_prompt(documents, question, metadatas)
    generated_answer = answer(prompt)

    pages = sorted({metadata.get("page") for metadata in metadatas if metadata.get("page")})
    page_note = ", ".join(str(page) for page in pages) if pages else "unknown"
    return f"{generated_answer}\n\nSources: PDF page(s) {page_note}."


def run_chat() -> None:
    print("PDF RAG chat. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("\nYou: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            print("\nAssistant:", rag(question))
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break
        except Exception as exc:  # Keep the CLI usable after a failed query.
            print(f"Error: {exc}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="A small PDF RAG system")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index a PDF into ChromaDB")
    index_parser.add_argument("pdf", help="Path to the PDF file")

    ask_parser = subparsers.add_parser("ask", help="Ask one question about the indexed PDF")
    ask_parser.add_argument("question", help="Your question")

    subparsers.add_parser("chat", help="Start an interactive question-answering session")

    args = parser.parse_args()
    try:
        if args.command == "index":
            index_pdf(args.pdf)
        elif args.command == "ask":
            print(rag(args.question))
        elif args.command == "chat":
            run_chat()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
