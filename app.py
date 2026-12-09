import uuid

import pandas as pd
import streamlit as st
from langgraph.types import Command

from claims_agent import audit, samples
from claims_agent.claim_types import CURRENCY, get_config
from claims_agent.graph import build_graph
from claims_agent.intake import compose_claim

st.set_page_config(page_title="Claims Agent", page_icon="📄", layout="wide")


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()
SAMPLES = {f"{s['id']} · {s['claim_type']}": s for s in samples.load()}
NONE = "— write my own —"


def cfg():
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def load_sample():
    choice = st.session_state.sample_choice
    if choice != NONE:
        st.session_state.claim_text_input = samples.render(SAMPLES[choice])
        st.session_state.pop("result", None)


st.title("📄 Insurance Claims Agent")
st.caption("Auto · Health · Property · Travel — extraction, rules + LLM risk scoring, human review, audit trail")
tab_eval, tab_dash, tab_about = st.tabs(["Evaluate a claim", "Dashboard", "How it works"])

# ---------------------------------------------------------------- evaluate
with tab_eval:
    mode = st.radio("How do you want to enter the claim?", ["Fill in a form", "Paste free text"], horizontal=True)
    claim_text = None

    if mode == "Fill in a form":
        with st.form("claim_form"):
            c1, c2 = st.columns(2)
            ctype = c1.selectbox("Claim type", ["Auto", "Health", "Property", "Travel", "Other"])
            policy = c2.text_input("Policy number", placeholder="e.g. AUT-20114")
            incident = c1.date_input("Incident date", value=None, format="YYYY-MM-DD")
            amount = c2.number_input(f"Claimed amount ({CURRENCY})", min_value=0.0, value=None,
                                     step=500.0, placeholder="e.g. 45000")
            location = c1.text_input("Location (where it happened / property address)")
            provider = c2.text_input("Provider (hospital, airline, hotel, repair shop)")
            description = st.text_area("What happened?", height=120)
            docs_text = st.text_input("Supporting documents (comma separated)",
                                      placeholder="Police report #123, photos, repair invoice")
            uploads = st.file_uploader("Or attach supporting documents (file names are recorded; "
                                       "contents are not read yet)", accept_multiple_files=True)
            submitted = st.form_submit_button("Submit claim", type="primary")
        if submitted:
            docs = [d.strip() for d in docs_text.split(",") if d.strip()] + [u.name for u in uploads or []]
            text = compose_claim(ctype, policy, incident, amount, location, provider, description, docs)
            if not (description.strip() or amount or policy.strip()):
                st.error("Please fill in at least the description, amount or policy number.")
            else:
                claim_text = text
    else:
        st.selectbox("Load a sample claim", [NONE] + list(SAMPLES), key="sample_choice", on_change=load_sample)
        claim = st.text_area(
            "Claim details (free text)", key="claim_text_input", height=220,
            placeholder="Claim Type, Policy No, Date, Location/Provider, Description, Amount, Supporting documents...",
        )
        if st.button("Submit claim", type="primary") and claim.strip():
            claim_text = claim

    if claim_text:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.submitted_text = claim_text
        with st.spinner("Extracting, scoring and applying policy rules..."):
            st.session_state.result = graph.invoke({"claim": claim_text}, cfg())

    result = st.session_state.get("result")
    if result:
        risk, validity, ex = result["risk"], result["validity"], result["extracted"]
        ctype = result["claim_type"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Claim type", get_config(ctype).label.title())
        amount = ex.get("amount")
        c2.metric("Amount", f"{CURRENCY}{amount:,.0f}" if amount is not None else "—")
        c3.metric("Risk score", risk["score"], help=f"LLM {risk['llm_score']} + {len(risk['rule_flags'])} rule flag(s)")
        c4.metric("Complete?", "Yes" if validity["is_valid"] else "No")

        st.markdown(f"**Why this risk score:** {risk['reasoning']}")
        if risk["red_flags"]:
            st.markdown("**AI red flags:** " + "; ".join(risk["red_flags"]))
        if risk["rule_flags"]:
            st.markdown("**Rule flags:** " + "; ".join(risk["rule_flags"]))
        if validity["missing_fields"]:
            st.markdown("**Missing fields:** " + ", ".join(validity["missing_fields"]))
        if validity["problems"]:
            st.markdown("**Problems:** " + "; ".join(validity["problems"]))

        with st.expander("Claim as submitted"):
            st.text(st.session_state.get("submitted_text", ""))
        with st.expander("Extracted structured data"):
            st.json(ex)
        if result.get("similar"):
            with st.expander("Similar past claims used as context"):
                st.dataframe(pd.DataFrame(result["similar"]), use_container_width=True)

        if result.get("__interrupt__"):
            st.warning(f"Needs human review — {result['rationale']}")
            note = st.text_input("Reviewer note (optional)")
            b1, b2 = st.columns(2)
            for col, label, value in ((b1, "✅ Approve", "approve"), (b2, "❌ Reject", "reject")):
                if col.button(label):
                    st.session_state.result = graph.invoke(Command(resume={"decision": value, "note": note}), cfg())
                    st.rerun()
        else:
            d = result["decision"]
            msg = f"Decision: **{d.replace('_', ' ')}** (by {result['decided_by']}) — {result['rationale']}"
            {"approve": st.success, "reject": st.error}.get(d, st.warning)(msg)

# ---------------------------------------------------------------- dashboard
with tab_dash:
    df = audit.frame()
    if df.empty:
        st.info("No decisions yet. Evaluate a few claims and this dashboard fills in.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Claims processed", len(df))
        m2.metric("Auto-decided", f"{(df.decided_by == 'agent').mean():.0%}")
        m3.metric("Human-reviewed", int((df.decided_by == 'human').sum()))
        m4.metric("Average risk", round(df.risk_score.mean(), 1))
        left, right = st.columns(2)
        left.subheader("Decisions")
        left.bar_chart(df.decision.value_counts())
        right.subheader("Decisions by claim type")
        right.bar_chart(pd.crosstab(df.claim_type, df.decision))
        st.subheader("Risk score distribution")
        st.bar_chart(pd.cut(df.risk_score, bins=[-0.1, 2, 4, 6, 8, 10],
                            labels=["0-2", "2-4", "4-6", "6-8", "8-10"]).value_counts().sort_index())
        st.subheader("Audit log")
        st.dataframe(df.drop(columns=["claim"]), use_container_width=True)
        st.download_button("Download audit log (CSV)", df.to_csv(index=False), "audit_log.csv", "text/csv")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(
        """
**Pipeline:** free-text claim → *extract & classify* → (*LLM risk score* ‖ *rule-based validity*) → *policy decision* → human review if needed → *audit + memory*

- **Claim types** each have their own required fields, amount limits and fraud checklist (`claim_types.py`).
- **Risk score** = LLM judgement (0-10) + 1 point per rule flag (late reporting, unusually high amount, no documents).
- **Decisions:** approve, reject, request more info, or send to a human reviewer.
- **Memory:** past decisions are stored per claim type and shown to the model as context.
        """
    )
    try:
        st.code(graph.get_graph().draw_mermaid(), language="text")
        st.caption("Mermaid source of the workflow graph. Paste it into mermaid.live to see the diagram.")
    except Exception:
        pass
