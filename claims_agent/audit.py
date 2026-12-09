"""SQLite audit trail: every final decision, who made it, and why. Also feeds the dashboard."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

DB = "audit.db"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS decisions_v2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT, claim_type TEXT, amount REAL, risk_score REAL, llm_score REAL,
            decision TEXT, decided_by TEXT, rationale TEXT, claim TEXT)"""
    )
    return conn


def log(state: dict) -> None:
    risk, extracted = state["risk"], state["extracted"]
    with closing(_conn()) as c, c:
        c.execute(
            "INSERT INTO decisions_v2 (ts, claim_type, amount, risk_score, llm_score, decision, decided_by, rationale, claim) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), state["claim_type"],
             extracted.get("amount"), risk["score"], risk["llm_score"], state["decision"],
             state["decided_by"], state["rationale"], state["claim"]),
        )


def frame():
    import pandas as pd
    with closing(_conn()) as c:
        return pd.read_sql_query("SELECT * FROM decisions_v2 ORDER BY id DESC", c)
