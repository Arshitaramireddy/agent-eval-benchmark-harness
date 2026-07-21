"""
policy_docs.py

Synthetic customer-support policy documents used as the RAG knowledge
base for the support agent's `search_policy` tool.

Why synthetic, not scraped real policies: full control over ground truth
means we know exactly what the "correct" answer to any policy question
is, which is required to hand-verify the eval set later (same reasoning
Project 1 used for its synthetic ToC test).

Each doc is short and self-contained (one policy topic per doc) so that
retrieval can return one clearly-relevant document per query, rather
than needing to synthesize across multiple chunks.
"""

POLICY_DOCS = [
    {
        "id": "refund_policy",
        "title": "Refund Policy",
        "text": (
            "Customers may request a full refund within 24 hours of booking, "
            "regardless of the reason. After 24 hours, refunds are only "
            "available for cancellations made at least 7 days before the "
            "travel date, and are subject to a 10% processing fee. No "
            "refunds are issued within 48 hours of the travel date, except "
            "in cases of documented medical emergencies or flight "
            "cancellations initiated by the airline."
        ),
    },
    {
        "id": "cancellation_policy",
        "title": "Cancellation Policy",
        "text": (
            "Bookings can be cancelled online or by contacting support at "
            "any time before departure. Cancelling more than 7 days before "
            "travel incurs no cancellation fee beyond the standard refund "
            "processing fee. Cancelling between 2 and 7 days before travel "
            "incurs a 25% cancellation fee. Cancelling within 48 hours of "
            "travel incurs a 50% cancellation fee and the remainder is "
            "issued as a travel credit, not a cash refund."
        ),
    },
    {
        "id": "baggage_policy",
        "title": "Baggage Policy",
        "text": (
            "Each passenger is allowed one carry-on bag and one personal "
            "item free of charge. Checked baggage fees are $35 for the "
            "first bag and $50 for the second bag on domestic flights. "
            "Bags exceeding 50 lbs incur an overweight fee of $100. "
            "International flights include one free checked bag up to 50 "
            "lbs as part of the base fare."
        ),
    },
    {
        "id": "rebooking_policy",
        "title": "Rebooking and Date Changes",
        "text": (
            "Date changes can be made online for a $50 change fee plus any "
            "fare difference, provided the request is made more than 24 "
            "hours before the original departure time. Same-day changes are "
            "subject to availability and a $75 fee. Basic Economy fares are "
            "not eligible for date changes under any circumstances and must "
            "be cancelled and rebooked as a new reservation."
        ),
    },
    {
        "id": "flight_delay_policy",
        "title": "Flight Delay and Cancellation Compensation",
        "text": (
            "If a flight is delayed more than 3 hours due to reasons within "
            "the airline's control, affected passengers receive a meal "
            "voucher and, if the delay extends overnight, a hotel "
            "accommodation. If the airline cancels a flight, passengers may "
            "choose between a full refund or free rebooking on the next "
            "available flight at no additional cost. Weather-related delays "
            "are not eligible for compensation."
        ),
    },
    {
        "id": "hotel_cancellation_policy",
        "title": "Hotel Booking Cancellation Policy",
        "text": (
            "Hotel reservations booked as 'flexible rate' can be cancelled "
            "free of charge up until 6 PM local hotel time on the day of "
            "check-in. Reservations booked as 'non-refundable rate' cannot "
            "be cancelled or modified after booking, and no refund will be "
            "issued for early departure or no-shows."
        ),
    },
    {
        "id": "loyalty_program_policy",
        "title": "Loyalty Program Points Policy",
        "text": (
            "Loyalty points are earned at a rate of 5 points per dollar "
            "spent on flights and 3 points per dollar spent on hotels. "
            "Points expire 24 months after the date they were earned if the "
            "account has no activity during that period. Points cannot be "
            "transferred between accounts and are forfeited if a booking "
            "earning those points is later cancelled and refunded."
        ),
    },
    {
        "id": "pet_travel_policy",
        "title": "Pet Travel Policy",
        "text": (
            "Small pets under 20 lbs may travel in the cabin in an "
            "airline-approved carrier for a $125 fee, subject to a limit of "
            "one pet carrier per flight. Larger pets must travel as checked "
            "cargo for a $250 fee and require a health certificate issued "
            "within 10 days of travel. Pets are not permitted on flights "
            "longer than 8 hours."
        ),
    },
    {
        "id": "unaccompanied_minor_policy",
        "title": "Unaccompanied Minor Policy",
        "text": (
            "Children ages 5-11 traveling alone must be enrolled in the "
            "unaccompanied minor program for a $150 fee per flight segment. "
            "This includes escort service from check-in to the gate and "
            "from arrival gate to the designated guardian. Children under 5 "
            "may not travel unaccompanied under any circumstances."
        ),
    },
    {
        "id": "seat_selection_policy",
        "title": "Seat Selection Policy",
        "text": (
            "Standard seat selection is included free of charge at the time "
            "of booking for all fare types except Basic Economy. "
            "Preferred and extra-legroom seats can be selected for a fee "
            "ranging from $15 to $75 depending on route length. Seat "
            "selection is not guaranteed and may be reassigned due to "
            "aircraft changes."
        ),
    },
    {
        "id": "travel_credit_policy",
        "title": "Travel Credit Policy",
        "text": (
            "Travel credits issued from cancellations are valid for 12 "
            "months from the date of issue and can be applied toward any "
            "future booking of equal or greater value. Travel credits "
            "cannot be redeemed for cash and are non-transferable. Unused "
            "credit balances after applying to a new booking remain "
            "available until the original expiration date."
        ),
    },
    {
        "id": "group_booking_policy",
        "title": "Group Booking Policy",
        "text": (
            "Bookings of 10 or more passengers on the same reservation "
            "qualify for group rates and require a 20% non-refundable "
            "deposit at the time of booking. Full payment is due 45 days "
            "before travel. Individual passenger names within a group "
            "booking can be changed up to 14 days before travel at no "
            "charge."
        ),
    },
]


def get_all_docs() -> list[dict]:
    """Return the full list of policy documents."""
    return POLICY_DOCS


def get_doc_by_id(doc_id: str) -> dict | None:
    """Look up a single policy document by its id, or None if not found."""
    for doc in POLICY_DOCS:
        if doc["id"] == doc_id:
            return doc
    return None