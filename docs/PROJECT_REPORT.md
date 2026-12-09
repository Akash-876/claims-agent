# Project Report: AI-Based Insurance Claims Processing Agent

> Fill in the bracketed parts. Numbers in section 7 must come from your own `python evaluate.py` run.

## 1. Abstract
Insurance companies receive large numbers of claims, and most are reviewed manually, which is slow and inconsistent.
This project builds an AI agent that reads a free-text claim, identifies its type (auto, health, property, travel),
extracts key fields, estimates fraud risk using a large language model combined with deterministic business rules,
and then approves, rejects, requests more information, or escalates to a human reviewer. Every decision is logged
for audit. The system is evaluated on a labeled set of 24 claims. [Add one sentence with your accuracy result.]

## 2. Problem statement
Manual claim triage is slow, costly and inconsistent between reviewers. Fully automatic AI decisions are risky
because LLMs can be wrong and cannot be audited on their own. The goal is a system that automates clear cases,
explains its reasoning, and keeps a human in control of uncertain or high-value cases.

## 3. Objectives
1. Automatically classify claims into types and extract structured data.
2. Apply type-specific completeness checks and fraud heuristics.
3. Combine LLM judgement with transparent rules into one risk score.
4. Route uncertain and high-value claims to a human reviewer.
5. Keep an audit trail and provide an analytics dashboard.
6. Measure accuracy on a labeled dataset.

## 4. Technology stack
Python · LangGraph (workflow + human-in-the-loop) · LangChain/OpenAI (LLM + embeddings) · Pydantic (structured output) ·
ChromaDB (vector memory) · SQLite (audit log) · Streamlit (UI + dashboard) · pytest.

## 5. System design
```mermaid
flowchart LR
  A[Free-text claim] --> B[Extract and classify]
  B --> C[Risk: LLM + rule flags]
  B --> D[Validity: rules]
  C --> E[Policy decision]
  D --> E
  E -->|approve / reject / request info| G[Finalize]
  E -->|review| F[Human reviewer]
  F --> G
  G --> H[(Audit log + memory)]
```
**Decision ladder (in order):** invalid (future date, non-positive amount) → reject; missing required fields → request info;
amount above the type's limit → human review; risk < 3 → approve; risk > 7 → reject; otherwise → human review.

**Risk score** = LLM score (0-10) + 1 × number of rule flags, capped at 10.
Rule flags: late reporting (> 180 days), unusually high amount for the type, no supporting documents.

**Design choices worth explaining:**
- Rules are plain Python, so they are deterministic, testable and explainable. The LLM only does what rules can't (understanding text, judging plausibility).
- The LLM is told not to penalise missing documents, because rules already do that; this avoids counting the same issue twice.
- High-value claims always go to a human, even when the AI is confident, because the cost of an error is larger.
- Memory is filtered by claim type, so an auto claim is only compared with past auto claims.

## 6. Implementation summary
[One short paragraph per module: graph.py, claim_types.py, rules.py, store.py, audit.py, app.py, evaluate.py. Add 3-4 screenshots: evaluate tab, human-review panel, dashboard, workflow graph.]

## 7. Results
Dataset: 24 labeled claims, 6 per type. Labels per type: 2 approve, 2 reject, 1 request-info, 1 human-review.
Run `python evaluate.py` and paste `evaluation/results.md` here:

| Metric | Value |
|---|---|
| Decision accuracy | [ ] |
| Claim-type accuracy | [ ] |
| Fraudulent claims wrongly approved | [ ] |
| Legitimate claims wrongly rejected | [ ] |

Discuss the misclassified samples: why did the model disagree with the label? (Borderline risk scores are the usual cause.)

## 8. Limitations (be honest, examiners like this)
- The dataset is small (24) and hand-written, so accuracy figures are indicative, not statistically strong.
- Labels for "reject" depend on judgement; real claims data is not public.
- Depends on an external LLM API (cost, latency, privacy of claim data).
- Does not read documents or images (PDF, photos, bills) yet.
- Human review is single-user; no login or roles.

## 9. Future scope
Document/image upload with OCR, fraud-ring detection across claimants, a larger evaluation set, role-based reviewer queue,
REST API (FastAPI) with Postgres, self-hosted open-source model for privacy.

## 10. Likely viva questions
1. **Why LangGraph instead of one prompt?** Explicit states and routing, parallel steps, and built-in pause/resume for human review.
2. **Why not let the LLM decide everything?** It is non-deterministic and hard to audit. Rules handle policy; the LLM handles language and plausibility.
3. **What if the LLM returns a wrong format?** Structured output with a Pydantic schema validates fields and ranges.
4. **How do you handle incomplete claims?** Per-type required fields; missing ones produce a "request info" decision, not a rejection.
5. **How is the risk score computed?** LLM score plus one point per rule flag, capped at 10. Thresholds 3 and 7 are configurable.
6. **Where is the human in the loop?** Medium risk or high amount triggers a LangGraph interrupt; the reviewer's decision resumes the graph and is logged as "human".
7. **What is the memory for?** Similar past claims of the same type, with outcomes, are given to the LLM as context.
8. **How did you evaluate it?** Labeled dataset, accuracy, per-class precision/recall, confusion matrix, and a count of costly errors (fraud approved, legitimate rejected).
9. **What is the most serious error type?** Approving a fraudulent claim; reported separately.
10. **How would you improve it?** More data, document understanding, fraud-ring detection, and fine-tuned or self-hosted models.
