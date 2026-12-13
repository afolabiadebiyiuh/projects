"""Extract raw CSVs, run data-quality checks, and load clean tables into SQLite.

Every problem found is written to the dq_log table, so the app can show exactly
what was fixed, flagged or set aside.
"""
import sqlite3

import pandas as pd

from src.config import AS_OF, DB_PATH, RAW_DIR, SQL_DIR


def run_quality_checks(customers, invoices, payments):
    log = []

    def note(check, table, n, action):
        log.append({"check": check, "table": table, "rows": int(n), "action": action})

    # 1. Duplicate invoices: keep the first copy.
    dup = invoices.duplicated()
    note("Duplicate invoice rows", "invoices", dup.sum(), "Removed duplicates")
    invoices = invoices[~dup]

    # 2. Invoice IDs must be unique after de-duplication.
    clash = invoices["invoice_id"].duplicated(keep=False)
    note("Same invoice ID with different data", "invoices", clash.sum(), "Set aside for review")
    invoices = invoices[~clash]

    # 3. Amounts must be positive.
    bad_amt = invoices["amount"] <= 0
    note("Zero or negative invoice amount", "invoices", bad_amt.sum(), "Set aside for review")
    invoices = invoices[~bad_amt]

    # 4. Every invoice needs a known customer.
    no_cust = ~invoices["customer_id"].isin(customers["customer_id"])
    note("Invoice for unknown customer", "invoices", no_cust.sum(), "Set aside for review")
    invoices = invoices[~no_cust]

    # 5. Missing due date: rebuild it from the customer's payment terms.
    missing_due = invoices["due_date"].isna()
    terms = invoices["customer_id"].map(customers.set_index("customer_id")["payment_terms"])
    rebuilt = (pd.to_datetime(invoices["issue_date"]) + pd.to_timedelta(terms, unit="D")).dt.strftime("%Y-%m-%d")
    invoices = invoices.assign(due_date=invoices["due_date"].fillna(rebuilt))
    note("Missing due date", "invoices", missing_due.sum(), "Filled from issue date + payment terms")

    # 6. Payments must point at a valid invoice.
    orphan = ~payments["invoice_id"].isin(invoices["invoice_id"])
    note("Payment for unknown invoice", "payments", orphan.sum(), "Set aside for review")
    payments = payments[~orphan]

    # 7. A payment cannot be dated before its invoice was issued.
    issued = payments["invoice_id"].map(invoices.set_index("invoice_id")["issue_date"])
    early = payments["payment_date"] < issued
    note("Payment dated before invoice", "payments", early.sum(), "Set aside for review")
    payments = payments[~early]

    # 8. Overpayments: customer paid more than the invoice. Keep, but flag.
    paid = payments.groupby("invoice_id")["amount"].sum()
    amt = invoices.set_index("invoice_id")["amount"]
    over = (paid - amt.reindex(paid.index)) > 0.01
    note("Overpaid invoice", "payments", over.sum(), "Kept; flagged for refund or credit")

    return customers, invoices.reset_index(drop=True), payments.reset_index(drop=True), pd.DataFrame(log)


def main():
    customers = pd.read_csv(RAW_DIR / "customers.csv")
    invoices = pd.read_csv(RAW_DIR / "invoices.csv")
    payments = pd.read_csv(RAW_DIR / "payments.csv")
    customers, invoices, payments, dq = run_quality_checks(customers, invoices, payments)

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        customers.to_sql("customers", con, if_exists="replace", index=False)
        invoices.to_sql("invoices", con, if_exists="replace", index=False)
        payments.to_sql("payments", con, if_exists="replace", index=False)
        dq.to_sql("dq_log", con, if_exists="replace", index=False)
        pd.DataFrame({"as_of": [AS_OF]}).to_sql("settings", con, if_exists="replace", index=False)
        con.executescript((SQL_DIR / "schema_views.sql").read_text())
    print(f"Loaded {len(invoices)} invoices and {len(payments)} payments into {DB_PATH}")
    print(dq.to_string(index=False))


if __name__ == "__main__":
    main()
