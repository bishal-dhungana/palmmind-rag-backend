# Architecture — in plain words

How a question gets answered, and where every piece of data lives. Read
this top to bottom; each paragraph is one module.

## The big picture

A user uploads documents, then chats. Uploaded text is cut into chunks,
each chunk is turned into numbers (an embedding) by Azure OpenAI, and the
numbers are stored in Qdrant. When the user asks a question, the question
is embedded the same way, Qdrant returns the most similar chunks, and
GPT-6.2 Astra writes an answer using only those chunks. Chat history lives
in Redis so follow-up questions make sense. Interview bookings are pulled
out of the conversation by the LLM and saved in SQLite. That is the whole
system.

## `app/main.py` — the front door

Creates the FastAPI app, mounts the two routers, and adds `/health` (used
by anything that needs to know the server is up) and `/` (a pointer to the
docs). Nothing else lives here.

## `app/config.py` — settings

One frozen dataclass, filled from environment variables with defaults.
The API key is the only secret and it only ever comes from the environment.
Changing a deployment name, the chunk size or the Qdrant URL is a one-line
env change, never a code change.

## `app/deps.py` — wiring

At startup (the lifespan) it builds one of each shared client — SQLite,
Qdrant, Redis sessions, Azure OpenAI — and stores them on `app.state`.
Each request gets them through small `get_*` functions. Tests replace
`app.state` with in-memory/fake versions, which is how the API is tested
without any live service. If the Azure key is missing, the server still
boots and `/health` works; chat and upload answer 503 until a key is set.

## `app/llm/azure_client.py` — talking to Azure

Two methods, both plain HTTP with httpx: `chat()` posts to the
`gpt-6.2-astra` deployment, `embed()` posts a list of texts to the
`text-embedding-3-large` deployment and returns one 3072-number vector per
text. The key travels in the `api-key` header. GPT-6.2 Astra is a reasoning
model, so the chat call sends no `temperature` and no `max_tokens` — only
`max_completion_tokens`. There is also a `parse_json_reply` helper that
pulls a JSON object out of a model reply (used by booking).

## `app/ingestion/extract.py` — reading files

`.txt` is decoded as UTF-8. `.pdf` is read page by page with pypdf and the
pages joined. Anything else, or a file with no text in it, is rejected with
a clear error — an empty document would produce nothing to search.

## `app/ingestion/chunking.py` — the two chunking strategies

`fixed` slides a window of 1000 characters over the text, stepping 800
characters at a time, so each chunk repeats the previous chunk's last 200
characters. `recursive` first splits on blank lines (paragraphs), then on
sentence ends, then on words if a single sentence is still too long, and
packs those pieces into 1000-character chunks — so chunks keep whole
paragraphs and sentences whenever they fit. Both are ~40 lines, written
from scratch.

## `app/ingestion/service.py` — the upload pipeline

`ingest()` runs the whole pipeline: extract text, chunk it with the chosen
strategy, embed the chunks in batches of 100, store one Qdrant point per
chunk, and write one row to the SQLite `documents` table. `delete()`
removes the row and every Qdrant point for that document.

## `app/rag/vector_store.py` — Qdrant

Each chunk is one Qdrant point: the vector is the embedding, the payload
is the document id, file name, chunking strategy, chunk index and the chunk
text itself. `search()` embeds the question, asks Qdrant for the closest
points by cosine similarity, and returns them with scores. The collection
is created lazily on first use so the server boots even if Qdrant is not
reachable yet.

## `app/rag/memory.py` — Redis chat memory

One session is a `session_id` string the client sends with every message.
History is a Redis list of `{"role", "content"}` turns; a half-finished
booking is a Redis key holding the details collected so far. Both expire
after an hour. An in-memory twin of the same interface exists for demos
and tests (`REDIS_URL=memory`).

## `app/booking/service.py` — interview booking

Three jobs: (1) notice booking intent — keywords like "book" or
"interview", or a pending booking already in the session; (2) extract the
four fields (name, email, date, time) by asking the LLM in JSON mode to
read the conversation so far, normalising dates to YYYY-MM-DD and times to
24-hour HH:MM; (3) validate — email shape, real date, date not in the past,
real time. Missing fields are asked for over the next turns; only a
complete, valid booking is saved.

## `app/rag/service.py` — the chat turn

One message in, one reply out. First it checks the booking path: if the
user is booking (or cancelling), that flow runs and returns. Otherwise it
embeds the question, retrieves the top 5 chunks, and asks GPT-6.2 Astra to
answer using only that context plus the last few turns of history. If
nothing was retrieved it says so plainly instead of inventing an answer.
Every turn is appended to the session history.

## `app/db.py` — SQLite

Two tables: `documents` (id, filename, chunking strategy, chunk count,
created at) and `bookings` (id, name, email, date, time, session id,
created at). Standard-library `sqlite3`, one connection, a lock around
writes. It holds metadata and bookings only — vectors live in Qdrant.

## `app/api/documents.py` and `app/api/chat.py` — HTTP routes

Thin wrappers: parse the request, call a service, return the response.
Upload takes a multipart file plus a `strategy` form field; chat takes
`{session_id, message}` and returns `{answer, sources, booking_status,
booking}`. Validation errors are 400s, a missing document is a 404, a
missing API key is a 503.

## Data flow, end to end

Upload: file → text → chunks → embeddings → Qdrant points + SQLite row.
Chat: message → (booking? extract → validate → ask/save) or (embed →
Qdrant top-5 → prompt with context + history → GPT-6.2 Astra answer) →
reply + sources, history saved to Redis.
