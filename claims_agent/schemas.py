from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field

ClaimType = Literal["auto", "health", "property", "travel", "other"]
Decision = Literal["approve", "reject", "review", "request_info"]


class ExtractedClaim(BaseModel):
    """Structured fields pulled from the free-text claim. Null means 'not stated'."""
    claim_type: ClaimType
    policy_number: Optional[str] = None
    incident_date: Optional[str] = Field(default=None, description="YYYY-MM-DD")
    amount: Optional[float] = Field(default=None, description="Claimed amount as a plain number")
    description: Optional[str] = None
    location: Optional[str] = Field(default=None, description="Where it happened / property address")
    provider: Optional[str] = Field(default=None, description="Hospital, clinic, airline, hotel or repair shop")
    supporting_docs: list[str] = Field(default_factory=list)


class LLMRisk(BaseModel):
    score: float = Field(ge=0, le=10, description="0 = clearly legitimate, 10 = very suspicious")
    reasoning: str = Field(description="2-3 sentences explaining the score")
    red_flags: list[str] = Field(default_factory=list)


class ClaimState(TypedDict, total=False):
    claim: str
    claim_type: str
    extracted: dict
    validity: dict   # is_valid, missing_fields, problems
    risk: dict       # score (final), llm_score, reasoning, red_flags, rule_flags
    similar: list
    decision: str
    decided_by: str  # agent | human
    rationale: str
