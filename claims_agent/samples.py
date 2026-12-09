"""Labeled sample claims used by the Streamlit demo picker and by evaluate.py."""
import json
from datetime import date, timedelta
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "evaluation" / "dataset.json"


def load() -> list[dict]:
    return json.loads(DATASET.read_text(encoding="utf-8"))


def render(sample: dict) -> str:
    """Fill {date} relative to today so 'recent' claims never go stale."""
    d = date.today() - timedelta(days=sample["days_ago"])
    return sample["text"].replace("{date}", d.isoformat())
