import json
import os
from datetime import date

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import audit, rules, store
from .claim_types import get_config
from .schemas import ClaimState, ExtractedClaim, LLMRisk

_llm = None


def llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model=os.getenv("CLAIMS_MODEL", "gpt-4o-mini"), temperature=0)
    return _llm


def structured(schema):
    return llm().with_structured_output(schema, method="function_calling")


EXTRACT_PROMPT = ChatPromptTemplate.from_template(
    """Extract structured data from this insurance claim. Today's date is {today}.
Classify claim_type as auto, health, property, travel or other.
Use null for anything not stated. Do not guess. Dates must be YYYY-MM-DD.

CLAIM:
{claim}"""
)

RISK_PROMPT = ChatPromptTemplate.from_template(
    """You are an insurance fraud analyst reviewing a {label} claim.
Score suspicion from 0 (clearly legitimate) to 10 (very suspicious). Judge only what the claim says:
consistency, plausibility, contradictions and the red flags below. Do NOT penalise missing fields
or missing documents; those are checked separately by rules.

What to look for in {label} claims:
{guidance}

CLAIM:
{claim}

STRUCTURED DATA:
{extracted}

SIMILAR PAST {label} CLAIMS AND THEIR OUTCOMES:
{examples}"""
)


def build_graph(checkpointer=None, persist: bool = True):
    """persist=False: no memory lookups/writes and no audit log (used by evaluate.py)."""

    def extract(state: ClaimState) -> dict:
        e = (EXTRACT_PROMPT | structured(ExtractedClaim)).invoke({"claim": state["claim"], "today": date.today().isoformat()})
        data = e.model_dump()
        return {"extracted": data, "claim_type": data["claim_type"]}

    def validate(state: ClaimState) -> dict:
        return {"validity": rules.check_validity(state["claim_type"], state["extracted"])}

    def assess_risk(state: ClaimState) -> dict:
        ctype = state["claim_type"]
        cfg = get_config(ctype)
        similar = store.similar(state["claim"], ctype) if persist else []
        examples = "\n---\n".join(
            f"[{s.get('decision', '?')} / risk {s.get('risk_score', '?')}] {s['claim']}" for s in similar
        ) or "None yet."
        res = (RISK_PROMPT | structured(LLMRisk)).invoke({
            "label": cfg.label, "guidance": cfg.guidance, "claim": state["claim"],
            "extracted": json.dumps(state["extracted"], ensure_ascii=False), "examples": examples,
        })
        flags = rules.rule_flags(ctype, state["extracted"])
        return {
            "similar": similar,
            "risk": {
                "score": rules.final_risk(res.score, flags), "llm_score": res.score,
                "reasoning": res.reasoning, "red_flags": res.red_flags, "rule_flags": flags,
            },
        }

    def decide(state: ClaimState) -> dict:
        decision, why = rules.auto_decision(
            state["claim_type"], state["risk"]["score"], state["validity"], state["extracted"].get("amount")
        )
        return {"decision": decision, "decided_by": "agent", "rationale": why}

    def human_review(state: ClaimState) -> dict:
        # Pauses the graph until the app resumes with Command(resume={"decision", "note"}).
        answer = interrupt({"claim": state["claim"], "risk": state["risk"], "validity": state["validity"]})
        return {
            "decision": answer["decision"],
            "decided_by": "human",
            "rationale": answer.get("note") or "Decided by human reviewer.",
        }

    def finalize(state: ClaimState) -> dict:
        if persist:
            if state["decision"] in ("approve", "reject"):  # incomplete claims are not useful memory
                store.remember(state["claim"], state["claim_type"], state["decision"], state["risk"]["score"])
            audit.log(state)
        return {}

    def route_after_decide(state: ClaimState) -> str:
        return "human_review" if state["decision"] == "review" else "finalize"

    g = StateGraph(ClaimState)
    for name, fn in [("extract", extract), ("validate", validate), ("assess_risk", assess_risk),
                     ("decide", decide), ("human_review", human_review), ("finalize", finalize)]:
        g.add_node(name, fn)

    g.add_edge(START, "extract")
    g.add_edge("extract", "assess_risk")   # risk (LLM) and validity (rules) run in parallel
    g.add_edge("extract", "validate")
    g.add_edge(["assess_risk", "validate"], "decide")
    g.add_conditional_edges("decide", route_after_decide, ["human_review", "finalize"])
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
