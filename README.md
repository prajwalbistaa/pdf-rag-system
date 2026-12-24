# PDF RAG system

A command-line retrieval-augmented generation (RAG) application for asking questions about the text in a PDF. It extracts PDF pages, creates overlapping chunks, stores OpenAI embeddings in a local ChromaDB collection, retrieves relevant chunks, and generates grounded answers with page citations.

## 1. Requirements

- Python 3.10 or newer
- An OpenAI API key with API billing/credits enabled
- A text-based PDF (scanned image-only PDFs need OCR before indexing)

## 2. Setup

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

Create your environment file:

```bash
# Windows PowerShell
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Open `.env` and replace `your_openai_api_key_here` with your OpenAI API key. Never commit `.env` or share your key. The repository ignores `.env`.

## 3. Add your PDF

Put your PDF in this folder or provide its path. The sample command below assumes the file is named `handbook.pdf`.

## 4. Index the PDF

```bash
python rag.py index handbook.pdf
```

The text chunks and their embeddings are saved locally in `chroma_db/`. Re-indexing the same PDF replaces its earlier chunks in the collection.

## 5. Ask a question

One question:

```bash
python rag.py ask "How many vacation days?"
```

Interactive chat:

```bash
python rag.py chat
```

Type `exit` to stop the chat.

## How the RAG pipeline works

1. **Load:** `pypdf` extracts text page by page.
2. **Chunk:** each page is divided into 300-character pieces with 50 characters of overlap. The page number is retained as metadata.
3. **Embed:** `text-embedding-3-small` turns each chunk into a vector.
4. **Store:** ChromaDB stores the vectors, text, and page metadata on disk.
5. **Retrieve:** the question is embedded and ChromaDB returns the three nearest chunks.
6. **Prompt:** retrieved text is added to a prompt that tells the model not to invent missing information.
7. **Generate:** `gpt-4.1-mini` produces an answer using the retrieved context.

## Environment variables

| Variable | Default | Purpose |
|---|---:|---|
| `OPENAI_API_KEY` | required | OpenAI API credential |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-4.1-mini` | Answer-generation model |
| `CHROMA_PATH` | `./chroma_db` | Local ChromaDB directory |
| `CHROMA_COLLECTION` | `handbook` | Collection name |
| `CHUNK_SIZE` | `300` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `TOP_K` | `3` | Number of chunks retrieved |

## Troubleshooting

- **`OPENAI_API_KEY is missing`**: create `.env` from `.env.example` and add a valid key.
- **`No extractable text was found`**: the PDF is likely scanned or image-only; OCR it before indexing.
- **`The vector database is empty`**: run `python rag.py index handbook.pdf` first.
- **Invalid model or authentication errors**: verify the model names and API key in `.env`, and ensure the OpenAI account has API billing enabled.

