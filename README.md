# Insurance Claims Agent (multi-type, LangGraph)

An AI system that triages insurance claims for **auto, health, property and travel** insurance.
It extracts structured data from a free-text claim, scores fraud risk with an LLM **plus** deterministic rules,
applies a per-type policy, and routes uncertain cases to a human reviewer.

## Features
| Area | What it does |
|---|---|
| Multi-type | Claim type is detected automatically. Each type has its own required fields, amount limits and fraud checklist (`claims_agent/claim_types.py`). |
| Extraction | LLM converts free text into structured fields (Pydantic schema). |
| Hybrid risk | LLM risk score (0-10) + 1 point per rule flag (late reporting, high amount, no documents). |
| Decisions | `approve`, `reject`, `request_info` (incomplete), `review` (human decides). |
| Human-in-the-loop | LangGraph `interrupt`: the graph pauses, the reviewer approves/rejects, it resumes. |
| Memory | Past decisions stored in ChromaDB per claim type, used as context for new claims. |
| Audit + dashboard | SQLite log of every decision; Streamlit dashboard with charts and CSV export. |
| Evaluation | 24 labeled claims + `evaluate.py` → accuracy, precision/recall, confusion matrix. |
| Tests | Unit tests for all business rules (no API key needed). |

## Workflow
```
START → extract → ┬→ assess_risk (LLM + rule flags) ┬→ decide → [human_review] → finalize → END
                  └→ validate (rules only)          ┘
```

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env         # Windows  (Mac/Linux: cp .env.example .env)
                                  # then open .env and paste your key after OPENAI_API_KEY=
streamlit run app.py
```
Use the **"Load a sample claim"** dropdown in the app for ready-made demo claims of every type.

## Evaluate it
```bash
python evaluate.py --check     # validates the dataset, no API key needed
python evaluate.py             # full run on 24 claims -> evaluation/results.md + results.csv
pytest                         # rule unit tests (or: python -m pytest)
```
Evaluation runs with memory and audit logging off, so results are repeatable.

## Project layout
```
app.py                 Streamlit UI (evaluate tab, dashboard tab, how-it-works tab)
evaluate.py            evaluation harness and report generator
claims_agent/
  graph.py             LangGraph workflow and nodes
  claim_types.py       per-type config: required fields, thresholds, fraud guidance
  rules.py             deterministic validity, flags, risk combination, decision ladder
  schemas.py           Pydantic models and graph state
  store.py             ChromaDB memory          audit.py   SQLite audit log
  samples.py           loads the labeled dataset
evaluation/dataset.json   24 labeled claims (6 per type)
docs/PROJECT_REPORT.md    report skeleton + viva questions
tests/test_rules.py
```

## Configuration
- Model: `CLAIMS_MODEL` env var (default `gpt-4o-mini`).
- Currency, thresholds, required fields: `claims_agent/claim_types.py`.
- Risk cut-offs (3 and 7) and flag weight: top of `claims_agent/rules.py`.
