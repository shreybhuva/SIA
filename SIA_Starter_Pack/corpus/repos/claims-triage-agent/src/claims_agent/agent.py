"""Claims triage orchestrator."""
import asyncio
import json
import os
import sys

import httpx

from . import prompts
from .router import route
from .schemas import ClaimFacts, Scores
from .tools import lookup_coverage

LLM_URL = os.environ.get("LLM_URL", "https://llm.example.com/v1/generate")


async def llm(system: str, user: str) -> str:
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(LLM_URL, json={"system": system, "input": user},
                         headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"})
        r.raise_for_status()
        return r.json()["output"]


async def triage(claim_id: str, fnol_text: str):
    facts = ClaimFacts(claim_id=claim_id, **json.loads(await llm(prompts.INTAKE, fnol_text)))
    cov = lookup_coverage(facts.policy_number, facts.peril)
    sev, fraud = await asyncio.gather(llm(prompts.SEVERITY, facts.model_dump_json()),
                                      llm(prompts.FRAUD, facts.model_dump_json()))
    scores = Scores(severity=sev.split()[0].lower(), fraud_score=json.loads(fraud)["fraud_score"])
    summary = await llm(prompts.SUMMARY, json.dumps({"facts": facts.model_dump(), "coverage": cov.model_dump(),
                                                      "scores": scores.model_dump()}))
    return route(facts, cov, scores, summary)


if __name__ == "__main__":
    text = open(sys.argv[1]).read()
    print(asyncio.run(triage("CLM-LOCAL", text)).model_dump_json(indent=2))
