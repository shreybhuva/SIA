INTAKE = """You extract claim facts from a first notice of loss.
Return JSON with: policy_number, loss_date (ISO), peril, description, estimated_amount (number or null).
Only use information present in the message. If a field is missing, return null."""

SEVERITY = """Classify the severity of this claim as low, medium or high, using the estimated amount,
peril and description. Explain in one sentence."""

FRAUD = """Score the fraud risk of this claim from 0 to 1. Consider late reporting, inconsistent dates,
recent policy changes and prior claims. Return JSON {"fraud_score": number, "signals": [string]}."""

SUMMARY = """Write a five-line summary of this claim for an adjuster: facts, coverage, severity,
fraud signals, recommended next step. Do not recommend denial."""
