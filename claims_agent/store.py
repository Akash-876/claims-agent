"""Vector memory of past claims. Stored with type, decision and score so retrieval is informative."""
import hashlib

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

_vs = None


def _store() -> Chroma:
    global _vs
    if _vs is None:
        _vs = Chroma(
            collection_name="claims_history",
            embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
            persist_directory="./chroma_store",
        )
    return _vs


def similar(claim: str, claim_type: str, k: int = 3) -> list[dict]:
    """Similar past claims of the SAME type (an auto claim shouldn't be compared to a travel one)."""
    docs = _store().similarity_search(claim, k=k, filter={"claim_type": claim_type})
    return [{"claim": d.page_content, **d.metadata} for d in docs]


def remember(claim: str, claim_type: str, decision: str, score: float) -> None:
    cid = hashlib.sha256(claim.strip().lower().encode()).hexdigest()  # same text -> update, not duplicate
    _store().add_texts(
        [claim],
        metadatas=[{"claim_type": claim_type, "decision": decision, "risk_score": score}],
        ids=[cid],
    )
