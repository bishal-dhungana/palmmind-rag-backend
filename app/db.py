"""SQLite storage for document metadata and interview bookings.

Two small tables, both written with the standard-library sqlite3 module:

* ``documents`` -- one row per uploaded file (the chunks themselves live in
  Qdrant; this table is the catalogue).
* ``bookings`` -- one row per confirmed interview booking.

A single connection is shared (``check_same_thread=False``) and every write
is guarded by a lock, which is plenty for this service's load.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class DocumentRecord:
    """One row of the ``documents`` table."""

    id: str
    filename: str
    chunking_strategy: str
    chunk_count: int
    created_at: str


@dataclass
class BookingRecord:
    """One row of the ``bookings`` table."""

    id: str
    name: str
    email: str
    date: str  # YYYY-MM-DD
    time: str  # HH:MM, 24-hour
    session_id: str
    created_at: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Tiny wrapper around a SQLite file with the two tables above."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._create_tables()

    def _create_tables(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    chunking_strategy TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS bookings (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    date TEXT NOT NULL,
                    time TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    # -- documents ---------------------------------------------------------

    def insert_document(self, record: DocumentRecord) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO documents (id, filename, chunking_strategy, chunk_count, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.filename,
                    record.chunking_strategy,
                    record.chunk_count,
                    record.created_at,
                ),
            )
            self._conn.commit()

    def list_documents(self) -> list[DocumentRecord]:
        rows = self._conn.execute(
            "SELECT * FROM documents ORDER BY created_at DESC"
        ).fetchall()
        return [DocumentRecord(**dict(row)) for row in rows]

    def get_document(self, document_id: str) -> DocumentRecord | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        return DocumentRecord(**dict(row)) if row is not None else None

    def delete_document(self, document_id: str) -> bool:
        """Delete a document row; returns True if a row was deleted."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM documents WHERE id = ?", (document_id,)
            )
            self._conn.commit()
            return cursor.rowcount > 0

    # -- bookings ----------------------------------------------------------

    def insert_booking(self, record: BookingRecord) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO bookings (id, name, email, date, time, session_id, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.name,
                    record.email,
                    record.date,
                    record.time,
                    record.session_id,
                    record.created_at,
                ),
            )
            self._conn.commit()

    def list_bookings(self) -> list[BookingRecord]:
        rows = self._conn.execute(
            "SELECT * FROM bookings ORDER BY created_at DESC"
        ).fetchall()
        return [BookingRecord(**dict(row)) for row in rows]

    def close(self) -> None:
        self._conn.close()


def new_document_record(
    document_id: str, filename: str, strategy: str, chunk_count: int
) -> DocumentRecord:
    return DocumentRecord(
        id=document_id,
        filename=filename,
        chunking_strategy=strategy,
        chunk_count=chunk_count,
        created_at=_utc_now_iso(),
    )


def new_booking_record(
    booking_id: str, name: str, email: str, date: str, time: str, session_id: str
) -> BookingRecord:
    return BookingRecord(
        id=booking_id,
        name=name,
        email=email,
        date=date,
        time=time,
        session_id=session_id,
        created_at=_utc_now_iso(),
    )
