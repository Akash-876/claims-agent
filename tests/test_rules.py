from datetime import date

from claims_agent import samples
from claims_agent.intake import compose_claim
from claims_agent.rules import auto_decision, check_validity, final_risk, rule_flags

TODAY = date(2026, 9, 30)
FULL_AUTO = {"policy_number": "P1", "incident_date": "2026-09-20", "amount": 5000.0,
             "description": "x", "location": "Patna", "supporting_docs": ["photos"]}


def test_complete_claim_is_valid():
    v = check_validity("auto", FULL_AUTO, TODAY)
    assert v["is_valid"] and not v["missing_fields"] and not v["problems"]


def test_required_fields_differ_by_type():
    e = dict(FULL_AUTO)  # has location but no provider
    assert check_validity("auto", e, TODAY)["is_valid"]
    assert check_validity("health", e, TODAY)["missing_fields"] == ["provider"]
    assert check_validity("travel", e, TODAY)["missing_fields"] == ["provider"]


def test_future_date_and_bad_amount_are_problems():
    v = check_validity("auto", {**FULL_AUTO, "incident_date": "2026-10-15"}, TODAY)
    assert "incident date is in the future" in v["problems"]
    v = check_validity("auto", {**FULL_AUTO, "amount": 0}, TODAY)
    assert "amount must be positive" in v["problems"]


def test_rule_flags():
    assert rule_flags("auto", FULL_AUTO, TODAY) == []
    flags = rule_flags("auto", {**FULL_AUTO, "incident_date": "2026-01-01", "supporting_docs": [],
                                "amount": 200000.0}, TODAY)
    assert len(flags) == 3


def test_final_risk_is_capped():
    assert final_risk(5, ["a", "b"]) == 7.0
    assert final_risk(9.5, ["a", "b", "c"]) == 10.0


def test_decision_ladder():
    ok = {"is_valid": True, "missing_fields": [], "problems": []}
    assert auto_decision("auto", 2, ok, 1000)[0] == "approve"
    assert auto_decision("auto", 5, ok, 1000)[0] == "review"
    assert auto_decision("auto", 8, ok, 1000)[0] == "reject"
    assert auto_decision("auto", 1, ok, 600_000)[0] == "review"      # amount limit beats low risk
    assert auto_decision("travel", 1, ok, 200_000)[0] == "review"    # travel limit is lower than auto
    assert auto_decision("auto", 1, {**ok, "missing_fields": ["location"]}, 10)[0] == "request_info"
    assert auto_decision("auto", 1, {**ok, "problems": ["x"]}, 10)[0] == "reject"


def test_dataset_is_well_formed():
    data = samples.load()
    assert len({s["id"] for s in data}) == len(data)
    for s in data:
        assert s["expected"] in {"approve", "reject", "review", "request_info"}
        assert s["claim_type"] in {"auto", "health", "property", "travel"}
        assert "{date}" not in samples.render(s)


def test_compose_claim_skips_blank_fields():
    text = compose_claim("Auto", policy=" AUT-1 ", incident_date=date(2026, 9, 1), amount=2500.0,
                         description="Bumper hit", docs=["photos"])
    assert "Policy No: AUT-1" in text and "Date: 2026-09-01" in text and "Amount: ₹2,500.00" in text
    assert "Location" not in text and "Provider" not in text
    assert compose_claim("Auto") == ""
