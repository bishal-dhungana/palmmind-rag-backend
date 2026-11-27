"""End-to-end API tests through the real FastAPI app (stub LLM, in-memory
Qdrant, in-memory sessions, temp SQLite)."""

from tests.test_extraction import make_sample_pdf

PALMMIND_TEXT = (
    "PalmMind is a conversational AI company in Pulchowk. "
    "PalmMind builds RAG pipelines with Python and FastAPI, "
    "using vector databases and large language models. "
    "PalmMind's team works on chatbots and AI agents for clients."
)


def test_health():
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_upload_txt_fixed_strategy(client):
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", PALMMIND_TEXT.encode(), "text/plain")},
        data={"strategy": "fixed"},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "notes.txt"
    assert body["chunking_strategy"] == "fixed"
    assert body["chunk_count"] >= 1
    assert body["id"]


def test_upload_pdf_recursive_strategy(client):
    pdf = make_sample_pdf("PalmMind interview guide for candidates.")
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("guide.pdf", pdf, "application/pdf")},
        data={"strategy": "recursive"},
    )
    assert response.status_code == 201
    assert response.json()["chunking_strategy"] == "recursive"


def test_upload_rejects_unsupported_type_and_bad_strategy(client):
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("photo.png", b"\x89PNG", "image/png")},
        data={"strategy": "fixed"},
    )
    assert response.status_code == 400
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"strategy": "semantic"},
    )
    assert response.status_code == 400


def test_list_and_delete_documents(client):
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", PALMMIND_TEXT.encode(), "text/plain")},
        data={"strategy": "fixed"},
    )
    doc_id = upload.json()["id"]

    listed = client.get("/api/v1/documents").json()
    assert len(listed) == 1
    assert listed[0]["id"] == doc_id

    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 204
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 404
    assert client.get("/api/v1/documents").json() == []


def test_chat_without_documents_says_so(client):
    response = client.post(
        "/api/v1/chat", json={"session_id": "s1", "message": "What is PalmMind?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert "couldn't find anything" in body["answer"]
    assert body["sources"] == []


def test_chat_rag_answers_from_uploaded_document(client):
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", PALMMIND_TEXT.encode(), "text/plain")},
        data={"strategy": "fixed"},
    )
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "What does PalmMind build?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "stubbed answer" in body["answer"]
    assert body["sources"], "expected retrieved chunks as sources"
    assert body["sources"][0]["filename"] == "notes.txt"
    assert "PalmMind" in body["sources"][0]["text"]


def test_chat_multi_turn_keeps_history(client, sessions):
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", PALMMIND_TEXT.encode(), "text/plain")},
        data={"strategy": "fixed"},
    )
    client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "What does PalmMind build?"},
    )
    client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "Tell me more about it."},
    )
    history = sessions.get_history("s1")
    assert len(history) == 4  # two user turns + two assistant turns
    assert history[0]["content"] == "What does PalmMind build?"
    assert history[2]["content"] == "Tell me more about it."


def test_chat_booking_flow_three_turns(client, db):
    # Turn 1: intent only -> asks for all four fields.
    first = client.post(
        "/api/v1/chat",
        json={"session_id": "book1", "message": "I want to book an interview."},
    ).json()
    assert first["booking_status"] == "needs_info"
    assert "name" in first["answer"] and "email" in first["answer"]

    # Turn 2: name + email -> still needs date and time.
    second = client.post(
        "/api/v1/chat",
        json={
            "session_id": "book1",
            "message": "My name is Bishal Dhungana, my email is bishal@example.com",
        },
    ).json()
    assert second["booking_status"] == "needs_info"
    assert "date" in second["answer"] and "time" in second["answer"]

    # Turn 3: date + time -> confirmed and stored in SQLite.
    third = client.post(
        "/api/v1/chat",
        json={"session_id": "book1", "message": "2026-12-02 at 14:30"},
    ).json()
    assert third["booking_status"] == "confirmed"
    assert third["booking"]["name"] == "Bishal Dhungana"
    assert third["booking"]["email"] == "bishal@example.com"
    assert third["booking"]["date"] == "2026-12-02"
    assert third["booking"]["time"] == "14:30"
    assert "booked for 2026-12-02 at 14:30" in third["answer"]

    bookings = db.list_bookings()
    assert len(bookings) == 1
    assert bookings[0].name == "Bishal Dhungana"
    assert bookings[0].session_id == "book1"


def test_chat_booking_cancel(client):
    client.post(
        "/api/v1/chat",
        json={"session_id": "book2", "message": "I want to book an interview."},
    )
    cancelled = client.post(
        "/api/v1/chat",
        json={"session_id": "book2", "message": "Actually, cancel that."},
    ).json()
    assert cancelled["booking_status"] == "cancelled"
    assert "cancelled" in cancelled["answer"].lower()
