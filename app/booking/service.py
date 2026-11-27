"""Interview booking: extract, validate and store booking details.

Booking is a conversation, not a form. The user might say everything at
once ("Book me an interview, I'm Bishal, bishal@example.com, Dec 2 at
2:30pm") or one detail per message. So this module does three things:

1. ``extract_booking_details`` -- asks the LLM (JSON mode) to pull the four
   fields -- name, email, date, time -- out of the conversation so far,
   normalising dates to YYYY-MM-DD and times to 24-hour HH:MM.
2. ``missing_fields`` / ``validate_booking`` -- check what is still missing
   or invalid, so the chat can ask a follow-up instead of guessing.
3. The RAG service merges the extracted fields with any partially collected
   booking already in the session, and only writes to SQLite once all four
   fields are present and valid.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

from app.llm.azure_client import LLMClient, parse_json_reply

# Words that suggest the user wants to book an interview (checked
# case-insensitively). A pending booking in the session also triggers the
# booking flow, so follow-up answers like "Dec 2" are picked up too.
BOOKING_KEYWORDS = ("book", "interview", "schedule", "appointment", "slot")

CANCEL_WORDS = ("cancel", "forget it", "never mind", "nevermind", "don't book")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@dataclass
class BookingDetails:
    """The four fields of an interview booking; None means not yet known."""

    name: str | None = None
    email: str | None = None
    date: str | None = None  # YYYY-MM-DD
    time: str | None = None  # HH:MM, 24-hour

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "email": self.email,
            "date": self.date,
            "time": self.time,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BookingDetails":
        return cls(
            name=_clean(data.get("name")),
            email=_clean(data.get("email")),
            date=_clean(data.get("date")),
            time=_clean(data.get("time")),
        )

    def merge(self, other: "BookingDetails") -> "BookingDetails":
        """Return a copy where ``other``'s known fields override mine."""
        merged = self.to_dict()
        for key, value in other.to_dict().items():
            if value:
                merged[key] = value
        return BookingDetails.from_dict(merged)


def _clean(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def looks_like_booking(message: str) -> bool:
    """True when a message sounds like the user wants to book."""
    lowered = message.lower()
    return any(word in lowered for word in BOOKING_KEYWORDS)


def looks_like_cancel(message: str) -> bool:
    """True when the user is calling off a booking in progress."""
    lowered = message.lower()
    return any(word in lowered for word in CANCEL_WORDS)


def extract_booking_details(
    llm: LLMClient, conversation: str, today: str
) -> BookingDetails:
    """Ask the LLM to extract booking fields from the conversation.

    The model replies in JSON mode, so the result parses directly. Any
    failure to parse is treated as "nothing extracted" -- the chat then asks
    the user for the details instead of crashing.
    """
    system_prompt = (
        "You extract interview booking details from a conversation. "
        "Reply with ONLY a JSON object with these keys: "
        '"name", "email", "date", "time". '
        "Use null for any field that is not stated. "
        f"Today is {today}. Normalize dates to YYYY-MM-DD "
        "(resolve relative dates like 'tomorrow' against today) and times "
        "to 24-hour HH:MM (for example '2:30 pm' becomes '14:30')."
    )
    reply = llm.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": conversation},
        ],
        max_completion_tokens=300,
        response_format={"type": "json_object"},
    )
    try:
        return BookingDetails.from_dict(parse_json_reply(reply))
    except (ValueError, TypeError):
        return BookingDetails()


def missing_fields(details: BookingDetails) -> list[str]:
    """Field names that are still unknown, in the order to ask for them."""
    return [key for key in ("name", "email", "date", "time") if not getattr(details, key)]


def validate_booking(details: BookingDetails, today: date | None = None) -> list[str]:
    """Check the four fields; returns a list of problems (empty = valid).

    A field that is still missing is not a problem here -- ``missing_fields``
    handles that. These checks only catch values that are present but wrong.
    """
    problems: list[str] = []
    if details.email and not _EMAIL_RE.match(details.email):
        problems.append(f"the email {details.email!r} does not look valid")
    if details.date:
        try:
            parsed = datetime.strptime(details.date, "%Y-%m-%d").date()
            if today is not None and parsed < today:
                problems.append(f"the date {details.date} is in the past")
        except ValueError:
            problems.append(
                f"the date {details.date!r} is not a valid date (use YYYY-MM-DD)"
            )
    if details.time:
        try:
            datetime.strptime(details.time, "%H:%M")
        except ValueError:
            problems.append(
                f"the time {details.time!r} is not a valid time (use HH:MM, 24-hour)"
            )
    return problems


def format_missing_question(missing: list[str]) -> str:
    """One friendly question asking for the fields that are still missing."""
    labels = {
        "name": "your full name",
        "email": "your email address",
        "date": "the date (YYYY-MM-DD)",
        "time": "the time (HH:MM, 24-hour)",
    }
    return "To book your interview I still need " + ", ".join(
        labels[field] for field in missing
    ) + ". Could you share that?"
