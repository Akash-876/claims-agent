"""Turns the values typed into the web form into the claim text the agent reads."""
from .claim_types import CURRENCY


def compose_claim(claim_type, policy="", incident_date=None, amount=None, location="",
                  provider="", description="", docs=None) -> str:
    """Blank fields are left out, so the agent can tell what the user did not provide."""
    lines = [f"Claim Type: {claim_type}"]

    def add(label, value):
        if value not in (None, "", []):
            lines.append(f"{label}: {value}")

    add("Policy No", (policy or "").strip())
    add("Date", incident_date.isoformat() if incident_date else None)
    add("Location", (location or "").strip())
    add("Provider", (provider or "").strip())
    add("Description", (description or "").strip())
    add("Amount", f"{CURRENCY}{amount:,.2f}" if amount else None)
    add("Supporting", ", ".join(docs) if docs else None)
    return "\n".join(lines) if len(lines) > 1 else ""
