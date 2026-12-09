"""Deterministic business rules (no LLM, no DB) so they are fast to run and easy to unit-test."""
from datetime import date, datetime

from .claim_types import CURRENCY, get_config

LOW_RISK = 3
HIGH_RISK = 7
LATE_REPORTING_DAYS = 180
RULE_FLAG_WEIGHT = 1.0  # each rule flag adds this much to the LLM's risk score


def parse_date(value):
    if not value:
        return None
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def check_validity(claim_type: str, e: dict, today: date | None = None) -> dict:
    """missing_fields -> ask for more info; problems -> claim is invalid."""
    today = today or date.today()
    cfg = get_config(claim_type)
    missing = [f for f in cfg.required if e.get(f) in (None, "", [])]
    problems = []
    raw = e.get("incident_date")
    d = parse_date(raw)
    if raw and d is None:
        problems.append("incident date is not a valid date")
    elif d and d > today:
        problems.append("incident date is in the future")
    amount = e.get("amount")
    if amount is not None and amount <= 0:
        problems.append("amount must be positive")
    return {"is_valid": not missing and not problems, "missing_fields": missing, "problems": problems}


def rule_flags(claim_type: str, e: dict, today: date | None = None) -> list[str]:
    today = today or date.today()
    cfg = get_config(claim_type)
    flags = []
    d = parse_date(e.get("incident_date"))
    if d and (today - d).days > LATE_REPORTING_DAYS:
        flags.append(f"late reporting ({(today - d).days} days after the incident)")
    amount = e.get("amount")
    if amount is not None and amount >= cfg.flag_amount:
        flags.append(f"unusually high amount for a {cfg.label} claim ({CURRENCY}{amount:,.0f})")
    if not e.get("supporting_docs"):
        flags.append("no supporting documents")
    return flags


def final_risk(llm_score: float, flags: list[str]) -> float:
    """Hybrid score: LLM judgement plus a fixed penalty per rule flag, capped at 10."""
    return round(min(10.0, max(0.0, llm_score) + RULE_FLAG_WEIGHT * len(flags)), 1)


def auto_decision(claim_type: str, score: float, validity: dict, amount: float | None) -> tuple[str, str]:
    """Policy ladder. Order matters: validity, completeness, amount limit, then risk score."""
    cfg = get_config(claim_type)
    if validity["problems"]:
        return "reject", "Invalid claim: " + "; ".join(validity["problems"]) + "."
    if validity["missing_fields"]:
        return "request_info", "Incomplete claim. Missing: " + ", ".join(validity["missing_fields"]) + "."
    if amount is not None and amount >= cfg.review_amount:
        return "review", (f"Amount {CURRENCY}{amount:,.0f} is at or above the {CURRENCY}{cfg.review_amount:,.0f} "
                          f"auto-decision limit for {cfg.label} claims.")
    if score < LOW_RISK:
        return "approve", f"Low risk score ({score})."
    if score > HIGH_RISK:
        return "reject", f"High risk score ({score})."
    return "review", f"Medium risk score ({score}) needs a human decision."
