# claims-triage-agent

Multi-agent triage for property and casualty insurance claims (first notice of loss), built for
engagement ER-2105.

The orchestrator runs an intake agent (extracts facts from FNOL emails, forms and photos), a coverage tool,
and severity and fraud scoring agents in parallel. A deterministic router decides between straight-through
processing and adjuster review. **The router can never deny a claim**: denials always go to a human adjuster.

## Layout

```
src/claims_agent/
  agent.py     orchestrator
  tools.py     policy and coverage lookups (PostgreSQL)
  prompts.py   prompts for intake, severity, fraud and summary agents
  schemas.py   typed claim and decision objects
  router.py    deterministic routing rules
tests/
```

## Run

```bash
pip install -e .
export LLM_API_KEY=...
python -m claims_agent.agent samples/fnol_email_01.eml
```

Requires Python 3.11 and a PostgreSQL database with the `policies` table (see `tools.py`).
