from enum import Enum
from pydantic import BaseModel


class Route(str, Enum):
    STRAIGHT_THROUGH = "straight_through"
    ADJUSTER_REVIEW = "adjuster_review"


class ClaimFacts(BaseModel):
    claim_id: str
    policy_number: str
    loss_date: str
    peril: str
    description: str
    estimated_amount: float | None = None
    photo_count: int = 0


class Coverage(BaseModel):
    active: bool
    peril_covered: bool
    deductible: float


class Scores(BaseModel):
    severity: str  # low | medium | high
    fraud_score: float


class Decision(BaseModel):
    route: Route
    reasons: list[str]
    summary: str
