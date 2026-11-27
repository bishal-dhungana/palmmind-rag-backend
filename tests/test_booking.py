"""Tests for interview booking: extraction, validation, missing fields."""

from datetime import date

from app.booking.service import (
    BookingDetails,
    extract_booking_details,
    missing_fields,
    validate_booking,
)
from tests.conftest import StubLLM


def _extract(conversation: str) -> BookingDetails:
    return extract_booking_details(StubLLM(), conversation, "2026-11-27")


def test_extract_all_fields_at_once():
    details = _extract(
        "Hi, I am Bishal Dhungana, bishal@example.com, "
        "I want to book an interview on 2026-12-02 at 14:30."
    )
    assert details.name == "Bishal Dhungana"
    assert details.email == "bishal@example.com"
    assert details.date == "2026-12-02"
    assert details.time == "14:30"


def test_extract_partial_details():
    details = _extract("My name is Bishal Dhungana.")
    assert details.name == "Bishal Dhungana"
    assert details.email is None
    assert missing_fields(details) == ["email", "date", "time"]


def test_extract_nothing_when_no_details():
    details = _extract("I want to book an interview.")
    assert missing_fields(details) == ["name", "email", "date", "time"]


def test_merge_prefers_new_values():
    pending = BookingDetails(name="Bishal", email="old@example.com")
    merged = pending.merge(BookingDetails(email="new@example.com", date="2026-12-02"))
    assert merged.name == "Bishal"
    assert merged.email == "new@example.com"
    assert merged.date == "2026-12-02"
    assert merged.time is None


def test_validate_accepts_a_good_booking():
    details = BookingDetails(
        name="Bishal Dhungana",
        email="bishal@example.com",
        date="2026-12-02",
        time="14:30",
    )
    assert validate_booking(details, date(2026, 11, 27)) == []


def test_validate_catches_bad_email_past_date_and_bad_time():
    details = BookingDetails(
        name="Bishal", email="not-an-email", date="2026-01-01", time="25:99"
    )
    problems = validate_booking(details, date(2026, 11, 27))
    assert len(problems) == 3
    assert any("email" in p for p in problems)
    assert any("past" in p for p in problems)
    assert any("time" in p for p in problems)


def test_validate_ignores_missing_fields():
    # Missing fields are the chat's job (ask a follow-up), not a validation
    # error: validate only complains about values that are present but wrong.
    assert validate_booking(BookingDetails(), date(2026, 11, 27)) == []
