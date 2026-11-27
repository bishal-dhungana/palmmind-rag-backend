# PalmMind RAG Backend

Backend for the PalmMind AI/ML Intern hiring task. Two REST APIs built with
FastAPI — no UI, no LangChain, no FAISS/Chroma, no RetrievalQAChain. The
whole RAG pipeline is hand-written in plain, typed Python so every line can
be explained in an interview.

1. **Document Ingestion API** — upload `.pdf` / `.txt` files, extract text,
   split with one of two selectable chunking strategies, embed with
   `text-embedding-3-large`, store vectors in **Qdrant**, metadata in
   **SQLite**.
2. **Conversational RAG API** — ask questions over the uploaded documents
   (custom RAG: embed → retrieve top-k → answer with GPT-6.2 Astra, using
   only the retrieved context), with **Redis** chat memory for multi-turn
   conversations and LLM-driven **interview booking** (name, email, date,
   time) stored in SQLite.

LLM: **GPT-6.2 Astra** (chat) + **text-embedding-3-large** (embeddings) on
Azure AI Foundry (Azure OpenAI). See `ARCHITECTURE.md` for a plain-words
tour of every module.

## Quickstart (local demo, no servers needed)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export AZURE_OPENAI_API_KEY="your-azure-openai-api-key"
export QDRANT_URL=memory      # in-process Qdrant (data lost on restart)
export REDIS_URL=memory       # in-process chat memory
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive API docs.

## Environment variables

| Variable | Default | What it does |
|---|---|---|
| `AZURE_OPENAI_API_KEY` | _(required)_ | Azure OpenAI API key (`api-key` header). |
| `AZURE_OPENAI_ENDPOINT` | `https://careers-8180-resource.services.ai.azure.com` | Foundry resource endpoint. |
| `AZURE_OPENAI_API_VERSION` | `2024-10-21` | Azure OpenAI API version. |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | `gpt-6.2-astra` | Chat deployment name. |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | `text-embedding-3-large` | Embeddings deployment name. |
| `EMBEDDING_DIM` | `3072` | Embedding vector size (must match the model). |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant URL, or `memory` for in-process. |
| `QDRANT_COLLECTION` | `documents` | Qdrant collection name. |
| `REDIS_URL` | `redis://localhost:6379` | Redis URL, or `memory` for in-process. |
| `SESSION_TTL_SECONDS` | `3600` | Chat session expiry (1 hour). |
| `DATABASE_PATH` | `data/palmmind.db` | SQLite file for metadata + bookings. |
| `TOP_K` | `5` | Chunks retrieved per question. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Chunking, in characters. |

## API 1 — Documents

```bash
# Upload a file (strategy: "fixed" or "recursive")
curl -X POST http://127.0.0.1:8000/api/v1/documents/upload \
  -F "file=@notes.txt" -F "strategy=recursive"

# List ingested documents
curl http://127.0.0.1:8000/api/v1/documents

# Delete a document (metadata + all its chunks)
curl -X DELETE http://127.0.0.1:8000/api/v1/documents/<document_id>
```

## API 2 — Chat

```bash
# Ask a question (answers come only from uploaded documents)
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "message": "What does PalmMind build?"}'

# Book an interview (multi-turn: give details across messages)
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "message": "I want to book an interview."}'
# -> asks for name, email, date, time; reply with them over the next turns
# -> when all four are known and valid, the booking is saved and confirmed.
```

`session_id` groups turns into one conversation. Send the same id for
follow-ups; use a new id to start a fresh conversation.

## Running it properly (Qdrant Cloud + Redis Cloud free tiers)

```bash
export AZURE_OPENAI_API_KEY="your-azure-openai-api-key"
export QDRANT_URL="https://<your-cluster>.qdrant.io:6333"
export QDRANT_API_KEY="..."        # if your cluster needs one (see below)
export REDIS_URL="rediss://default:<password>@<your-host>:6379"
export DATABASE_PATH="data/palmmind.db"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Notes:

- **Qdrant Cloud**: create a free cluster, copy its URL. If the cluster
  needs an API key, set `QDRANT_API_KEY` — the code reads it automatically.
  (The current code passes the key only when the env var is set.)
- **Redis Cloud**: create a free database, copy its `rediss://` URL.
- **SQLite** stays local: it holds only document metadata and bookings.
- The `memory` modes exist for demos and tests only — they lose all data
  when the process stops.

## Tests

```bash
pytest
```

34 tests, no live services needed: in-memory Qdrant, in-memory sessions,
temp SQLite, a deterministic stub LLM, and an `httpx.MockTransport` test
for the Azure client itself.

## Project structure

```
app/
  main.py            FastAPI app, routers, /health
  config.py          settings from environment variables
  deps.py            wiring: builds clients/services at startup
  db.py              SQLite: documents + bookings tables
  llm/azure_client.py  GPT-6.2 Astra chat + text-embedding-3-large (httpx)
  ingestion/         extract.py (PDF/TXT), chunking.py (fixed/recursive),
                     service.py (extract -> chunk -> embed -> store)
  rag/               vector_store.py (Qdrant), memory.py (Redis sessions),
                     service.py (the RAG loop + booking handoff)
  booking/service.py LLM slot extraction + validation for interviews
  api/               documents.py + chat.py (HTTP routes)
tests/               pytest suite (chunkers, extraction, booking, Azure
                     client, full API end-to-end)
```

## Design decisions (short version)

- **No LangChain.** The pipeline is ~600 lines of readable code; every step
  (chunk, embed, retrieve, prompt, extract) is visible and explainable.
- **Custom RAG, no RetrievalQAChain.** Retrieval is an explicit embed +
  Qdrant search; the answer prompt is a plain system message that says
  "answer only from this context, say when you don't know".
- **Two chunkers, both from scratch.** `fixed` = sliding character window
  with overlap; `recursive` = paragraphs → sentences → words, packed into
  chunks. Picked per upload with the `strategy` form field.
- **Booking is a conversation.** The LLM extracts the four fields from the
  chat history in JSON mode; missing fields are asked for over following
  turns; the booking is only written to SQLite when all four are present
  and valid (email format, real date, future date, HH:MM time).
```

