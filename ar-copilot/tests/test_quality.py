import pandas as pd

from src.etl import run_quality_checks


def make_raw():
    customers = pd.DataFrame({"customer_id": ["C1"], "industry": ["Retail"],
                              "region": ["Houston"], "credit_score": [700], "payment_terms": [30]})
    invoices = pd.DataFrame({
        "invoice_id": ["I1", "I1", "I2", "I3"],
        "customer_id": ["C1", "C1", "C1", "C1"],
        "issue_date": ["2026-01-01", "2026-01-01", "2026-01-05", "2026-01-10"],
        "due_date": ["2026-01-31", "2026-01-31", None, "2026-02-09"],
        "amount": [100.0, 100.0, 200.0, -50.0],
    })
    payments = pd.DataFrame({
        "payment_id": ["P1", "P2", "P3"],
        "invoice_id": ["I1", "I2", "I9"],
        "payment_date": ["2026-01-20", "2026-02-01", "2026-02-01"],
        "amount": [150.0, 200.0, 10.0],
    })
    return customers, invoices, payments


def test_quality_checks_catch_each_problem():
    _, inv, pay, log = run_quality_checks(*make_raw())
    counts = dict(zip(log["check"], log["rows"]))
    assert counts["Duplicate invoice rows"] == 1
    assert counts["Zero or negative invoice amount"] == 1
    assert counts["Missing due date"] == 1
    assert counts["Payment for unknown invoice"] == 1
    assert counts["Overpaid invoice"] == 1
    assert set(inv["invoice_id"]) == {"I1", "I2"}
    assert inv.loc[inv["invoice_id"] == "I2", "due_date"].item() == "2026-02-04"  # 5 Jan + 30 days
    assert "I9" not in set(pay["invoice_id"])
