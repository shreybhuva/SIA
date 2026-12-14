from claims_agent.router import route
from claims_agent.schemas import ClaimFacts, Coverage, Scores, Route


def facts(amount=1000):
    return ClaimFacts(claim_id="C1", policy_number="P1", loss_date="2025-01-01", peril="water",
                      description="leak", estimated_amount=amount)


def test_low_risk_goes_straight_through():
    d = route(facts(), Coverage(active=True, peril_covered=True, deductible=500), Scores(severity="low", fraud_score=0.05), "")
    assert d.route == Route.STRAIGHT_THROUGH


def test_coverage_problem_never_auto_denied():
    d = route(facts(), Coverage(active=False, peril_covered=False, deductible=0), Scores(severity="low", fraud_score=0.0), "")
    assert d.route == Route.ADJUSTER_REVIEW
