"""Per-claim-type configuration: required fields, money thresholds, fraud guidance.

Amounts are in CURRENCY units. Edit thresholds here to tune the system, no other code changes needed.
"""
from dataclasses import dataclass

CURRENCY = "₹"


@dataclass(frozen=True)
class TypeConfig:
    label: str
    required: tuple          # fields that must be present, else the claim is incomplete
    flag_amount: float       # at or above this, add an "unusually high amount" risk flag
    review_amount: float     # at or above this, a human must decide (no auto approve/reject)
    guidance: str            # what the fraud analyst prompt should look for


COMMON = ("policy_number", "incident_date", "amount", "description")

CONFIGS = {
    "auto": TypeConfig(
        "auto", COMMON + ("location",), 150_000, 500_000,
        "- Does the damage match the described accident?\n"
        "- Theft, injury or major damage should have a police report/FIR.\n"
        "- Staged-accident signs: no witnesses, changing stories, policy bought very recently.\n"
        "- Vehicle recently advertised for sale, or an unusually quick total-loss claim.",
    ),
    "health": TypeConfig(
        "health", COMMON + ("provider",), 200_000, 500_000,
        "- Are the treatments consistent with the stated diagnosis?\n"
        "- Cosmetic or non-medical items billed as medical treatment.\n"
        "- Treatment soon after the policy started (possible pre-existing condition).\n"
        "- Inflated or non-itemised bills, unknown providers.",
    ),
    "property": TypeConfig(
        "property", COMMON + ("location",), 300_000, 1_000_000,
        "- Does the stated cause of loss fit the damage?\n"
        "- Coverage increased shortly before the loss.\n"
        "- Empty property, financial distress, delay in notifying authorities.\n"
        "- Items or photos that conflict with earlier claims.",
    ),
    "travel": TypeConfig(
        "travel", COMMON + ("provider",), 50_000, 150_000,
        "- Do airline/hotel/provider records support the incident?\n"
        "- Repeated claims within a short period.\n"
        "- Expensive items in checked baggage with no receipts.\n"
        "- Cancellations without documentary evidence.",
    ),
    "other": TypeConfig(
        "general", COMMON, 100_000, 300_000,
        "- Is the story consistent and plausible?\n"
        "- Is there supporting evidence?\n"
        "- Any sign of exaggeration, repetition or prior similar claims?",
    ),
}


def get_config(claim_type: str) -> TypeConfig:
    return CONFIGS.get(claim_type, CONFIGS["other"])
