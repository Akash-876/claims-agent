"""Evaluate the claims agent on the labeled dataset in evaluation/dataset.json.

  python evaluate.py --check          validate the dataset only (no API key needed)
  python evaluate.py                  run all samples through the agent (needs OPENAI_API_KEY)
  python evaluate.py --limit 8        quick run on the first 8 samples
  python evaluate.py --model gpt-4o   try a different model

Writes evaluation/results.md and evaluation/results.csv. Human review is not simulated:
a claim routed to a human counts as the decision "review".
"""
import argparse
import csv
import os
import time
from collections import Counter
from pathlib import Path

from claims_agent import samples

LABELS = ["approve", "reject", "review", "request_info"]
OUT = Path(__file__).parent / "evaluation"


def check(data):
    ids = set()
    for s in data:
        assert {"id", "claim_type", "expected", "days_ago", "text"} <= s.keys(), f"bad sample {s.get('id')}"
        assert s["id"] not in ids, f"duplicate id {s['id']}"
        assert s["expected"] in LABELS, f"bad label in {s['id']}"
        ids.add(s["id"])
    print(f"Dataset OK: {len(data)} samples")
    print("  by type:    ", dict(Counter(s["claim_type"] for s in data)))
    print("  by decision:", dict(Counter(s["expected"] for s in data)))


def run(data, model):
    if model:
        os.environ["CLAIMS_MODEL"] = model
    from claims_agent.graph import build_graph  # imported late so --check needs no dependencies

    graph = build_graph(persist=False)  # no memory, no audit log: a clean, repeatable run
    rows = []
    for s in data:
        start = time.time()
        row = {"id": s["id"], "claim_type": s["claim_type"], "expected": s["expected"]}
        try:
            out = graph.invoke({"claim": samples.render(s)}, {"configurable": {"thread_id": s["id"]}})
            risk = out["risk"]
            row.update(got=out["decision"], predicted_type=out["claim_type"], risk=risk["score"],
                       llm_score=risk["llm_score"], flags=" | ".join(risk["rule_flags"]), error="")
        except Exception as exc:  # keep going; report errors at the end
            row.update(got="error", predicted_type="", risk="", llm_score="", flags="", error=str(exc)[:200])
        row["seconds"] = round(time.time() - start, 1)
        row["correct"] = row["got"] == row["expected"]
        print(f"{row['id']:>3}  expected={row['expected']:<13} got={row['got']:<13} "
              f"risk={row['risk']!s:<5} {'OK' if row['correct'] else 'MISS'}")
        rows.append(row)
    return rows


def report(rows):
    ok = [r for r in rows if r["got"] != "error"]
    n = len(ok)
    lines = ["# Evaluation results", ""]
    lines.append(f"Samples: {len(rows)} | scored: {n} | errors: {len(rows) - n}")
    if not n:
        return "\n".join(lines)
    acc = sum(r["correct"] for r in ok) / n
    type_acc = sum(r["predicted_type"] == r["claim_type"] for r in ok) / n
    lines += ["", f"**Decision accuracy: {acc:.1%}**  |  Claim-type classification accuracy: {type_acc:.1%}", ""]

    lines += ["## Accuracy by claim type", "", "| Type | Correct | Total | Accuracy |", "|---|---|---|---|"]
    for t in sorted({r["claim_type"] for r in ok}):
        sub = [r for r in ok if r["claim_type"] == t]
        c = sum(r["correct"] for r in sub)
        lines.append(f"| {t} | {c} | {len(sub)} | {c / len(sub):.0%} |")

    lines += ["", "## Per-decision precision / recall", "", "| Decision | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for lab in LABELS:
        tp = sum(r["got"] == lab and r["expected"] == lab for r in ok)
        fp = sum(r["got"] == lab and r["expected"] != lab for r in ok)
        fn = sum(r["got"] != lab and r["expected"] == lab for r in ok)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        lines.append(f"| {lab} | {p:.2f} | {rc:.2f} | {f1:.2f} | {tp + fn} |")

    conf = Counter((r["expected"], r["got"]) for r in ok)
    lines += ["", "## Confusion matrix (rows = expected, columns = predicted)", "",
              "| expected \\ got | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for e in LABELS:
        lines.append(f"| **{e}** | " + " | ".join(str(conf[(e, g)]) for g in LABELS) + " |")

    bad_approve = [r["id"] for r in ok if r["got"] == "approve" and r["expected"] == "reject"]
    bad_reject = [r["id"] for r in ok if r["got"] == "reject" and r["expected"] == "approve"]
    lines += ["", "## Costly errors", "",
              f"- Fraudulent claim approved automatically: {len(bad_approve)} {bad_approve or ''}",
              f"- Legitimate claim rejected automatically: {len(bad_reject)} {bad_reject or ''}"]
    misses = [r for r in ok if not r["correct"]]
    if misses:
        lines += ["", "## Misclassified samples", "", "| ID | Type | Expected | Got | Risk |", "|---|---|---|---|---|"]
        lines += [f"| {r['id']} | {r['claim_type']} | {r['expected']} | {r['got']} | {r['risk']} |" for r in misses]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model")
    args = ap.parse_args()

    data = samples.load()
    check(data)
    if args.check:
        return
    rows = run(data[: args.limit] if args.limit else data, args.model)
    text = report(rows)
    OUT.mkdir(exist_ok=True)
    (OUT / "results.md").write_text(text, encoding="utf-8")
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n" + text + "\n\nSaved evaluation/results.md and evaluation/results.csv")


if __name__ == "__main__":
    main()
