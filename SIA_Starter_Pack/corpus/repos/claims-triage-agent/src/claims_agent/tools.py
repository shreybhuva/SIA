import os
import psycopg
from .schemas import Coverage

DSN = os.environ.get("CLAIMS_DB", "postgresql://localhost/claims")


def lookup_coverage(policy_number: str, peril: str) -> Coverage:
    with psycopg.connect(DSN) as conn:
        row = conn.execute(
            "SELECT status, covered_perils, deductible FROM policies WHERE policy_number = %s",
            (policy_number,)).fetchone()
    if not row:
        return Coverage(active=False, peril_covered=False, deductible=0)
    status, perils, deductible = row
    return Coverage(active=status == "active", peril_covered=peril in perils, deductible=float(deductible))
