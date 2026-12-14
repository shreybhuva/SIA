"""Deterministic routing. The model never decides the route on its own."""
from .schemas import Coverage, Route, Scores, Decision, ClaimFacts

STP_MAX_AMOUNT = 5000
STP_MAX_FRAUD = 0.2


def route(facts: ClaimFacts, cov: Coverage, scores: Scores, summary: str) -> Decision:
    reasons = []
    if not cov.active or not cov.peril_covered:
        reasons.append("coverage issue: adjuster must decide")  # never auto-deny
        return Decision(route=Route.ADJUSTER_REVIEW, reasons=reasons, summary=summary)
    if scores.fraud_score > STP_MAX_FRAUD:
        reasons.append(f"fraud score {scores.fraud_score:.2f} above {STP_MAX_FRAUD}")
    if scores.severity != "low":
        reasons.append(f"severity {scores.severity}")
    if (facts.estimated_amount or 0) > STP_MAX_AMOUNT:
        reasons.append("amount above straight-through limit")
    if reasons:
        return Decision(route=Route.ADJUSTER_REVIEW, reasons=reasons, summary=summary)
    return Decision(route=Route.STRAIGHT_THROUGH, reasons=["low severity, low fraud, covered"], summary=summary)
