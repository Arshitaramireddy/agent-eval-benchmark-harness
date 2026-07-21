"""
mock_bookings.py

A fake in-memory "bookings database" and the two booking-related tool
functions the agent can call: check_booking_status and cancel_booking.

WHY MOCK DATA, NOT A REAL BOOKING SYSTEM:
The point of this project is to prove out agent + eval + benchmarking
infrastructure, not to build a real airline backend. Mock data with
known, fixed values means we know the "correct" answer to any test
question in advance — required for hand-verifying the eval set later,
same reasoning as the synthetic policy docs and Project 1's synthetic
ToC test.

These two functions are deliberately pure Python logic with no LLM or
API involvement — they're the "hands" the agent can use, not the agent
itself. This means they can be tested completely independently of any
OpenAI call (see self-test below).
"""

# Fixed mock booking records, keyed by booking reference. Deliberately
# includes a few different states (confirmed, already cancelled, not
# found) to exercise different code paths in testing.
MOCK_BOOKINGS = {
    "BK1001": {
        "booking_ref": "BK1001",
        "customer_name": "Jordan Lee",
        "status": "confirmed",
        "flight": "AA204",
        "date": "2026-08-15",
        "fare_type": "standard",
    },
    "BK1002": {
        "booking_ref": "BK1002",
        "customer_name": "Priya Nair",
        "status": "confirmed",
        "flight": "UA817",
        "date": "2026-08-20",
        "fare_type": "basic_economy",
    },
    "BK1003": {
        "booking_ref": "BK1003",
        "customer_name": "Sam Okafor",
        "status": "cancelled",
        "flight": "DL552",
        "date": "2026-07-30",
        "fare_type": "standard",
    },
}


def check_booking_status(booking_ref: str) -> dict:
    """
    Look up a booking by its reference code.

    Returns a dict with either the booking details, or an explicit
    "not_found" flag — the agent needs to be able to tell the customer
    clearly if a booking reference doesn't exist, rather than the
    function crashing or returning something ambiguous.
    """
    booking_ref = booking_ref.strip().upper()
    booking = MOCK_BOOKINGS.get(booking_ref)
    if booking is None:
        return {"found": False, "booking_ref": booking_ref}
    return {"found": True, **booking}


def cancel_booking(booking_ref: str) -> dict:
    """
    Cancel a booking by its reference code.

    Mutates MOCK_BOOKINGS in place (simulating a real write to a
    database). Returns a result dict describing what happened, including
    distinct outcomes for "not found" vs "already cancelled" vs
    "successfully cancelled" — these are three genuinely different
    situations the agent needs to describe differently to the customer.
    """
    booking_ref = booking_ref.strip().upper()
    booking = MOCK_BOOKINGS.get(booking_ref)

    if booking is None:
        return {"success": False, "reason": "not_found", "booking_ref": booking_ref}

    if booking["status"] == "cancelled":
        return {"success": False, "reason": "already_cancelled", "booking_ref": booking_ref}

    booking["status"] = "cancelled"
    return {"success": True, "reason": "cancelled", "booking_ref": booking_ref}


# ---------------------------------------------------------------------------
# Self-test — pure logic, no API calls needed
# ---------------------------------------------------------------------------
def _run_self_test():
    # Looking up an existing, confirmed booking
    result = check_booking_status("bk1001")  # lowercase on purpose, tests normalization
    assert result["found"] is True, "FAILED: BK1001 should be found"
    assert result["status"] == "confirmed", "FAILED: BK1001 should be confirmed"
    assert result["customer_name"] == "Jordan Lee", "FAILED: wrong customer for BK1001"

    # Looking up a booking that doesn't exist
    result = check_booking_status("BK9999")
    assert result["found"] is False, "FAILED: BK9999 should not be found"

    # Cancelling a confirmed booking — should succeed
    result = cancel_booking("BK1002")
    assert result["success"] is True, "FAILED: cancelling BK1002 should succeed"
    assert result["reason"] == "cancelled"
    # Confirm the mutation actually happened
    followup = check_booking_status("BK1002")
    assert followup["status"] == "cancelled", "FAILED: BK1002 status did not update after cancellation"

    # Cancelling an already-cancelled booking — should fail with the right reason
    result = cancel_booking("BK1003")
    assert result["success"] is False, "FAILED: BK1003 was already cancelled, should not succeed"
    assert result["reason"] == "already_cancelled", "FAILED: wrong reason for double-cancellation"

    # Cancelling a booking that doesn't exist
    result = cancel_booking("BK9999")
    assert result["success"] is False
    assert result["reason"] == "not_found"

    print("Self-test PASSED (all booking lookup/cancellation logic verified).")


if __name__ == "__main__":
    _run_self_test()