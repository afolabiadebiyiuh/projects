"""Simulate an accounts-receivable ledger: customers, invoices and payments.

Each customer has a hidden "reliability" score. Lateness depends on it plus things
a real AR team can see: industry, credit score, invoice size and payment terms.
A small amount of dirty data is injected on purpose so the ETL step has real
problems to catch.
"""
import numpy as np
import pandas as pd

from src.config import AS_OF, N_CUSTOMERS, N_INVOICES, RAW_DIR, SEED

INDUSTRIES = {
    # name: (effect on late odds, typical invoice size in dollars)
    "Retail": (0.3, 4_000),
    "Healthcare": (-0.2, 9_000),
    "Construction": (0.7, 15_000),
    "Media & Entertainment": (0.5, 6_000),
    "Technology": (-0.4, 12_000),
    "Hospitality": (0.4, 3_500),
}
TERMS = [15, 30, 45, 60]
REGIONS = ["Houston", "Dallas", "Austin", "San Antonio"]


def make_customers(rng):
    names = list(INDUSTRIES)
    df = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(1, N_CUSTOMERS + 1)],
        "industry": rng.choice(names, N_CUSTOMERS, p=[.22, .15, .15, .18, .15, .15]),
        "region": rng.choice(REGIONS, N_CUSTOMERS),
        "credit_score": rng.normal(690, 55, N_CUSTOMERS).clip(520, 820).round().astype(int),
        "payment_terms": rng.choice(TERMS, N_CUSTOMERS, p=[.15, .5, .2, .15]),
    })
    df["reliability"] = rng.normal(0, 1, N_CUSTOMERS)  # hidden; not saved
    return df


def make_invoices_and_payments(customers, rng):
    as_of = pd.Timestamp(AS_OF)
    start = pd.Timestamp("2025-01-01")
    span_days = (as_of - start).days

    # Bigger customers send more invoices.
    weights = rng.lognormal(0, 0.8, len(customers))
    cust_idx = rng.choice(len(customers), N_INVOICES, p=weights / weights.sum())
    c = customers.iloc[cust_idx].reset_index(drop=True)

    issue = start + pd.to_timedelta(rng.integers(0, span_days, N_INVOICES), unit="D")
    typical = c["industry"].map(lambda k: INDUSTRIES[k][1]).to_numpy()
    amount = (typical * rng.lognormal(0, 0.6, N_INVOICES)).round(2)
    terms = c["payment_terms"].to_numpy()
    due = issue + pd.to_timedelta(terms, unit="D")

    # Probability of paying late (logistic model with noise).
    industry_effect = c["industry"].map(lambda k: INDUSTRIES[k][0]).to_numpy()
    logit = (
        -1.55
        + industry_effect
        - 0.012 * (c["credit_score"].to_numpy() - 690)
        + 0.35 * np.log(amount / 8_000)               # bigger invoices are paid later
        + 0.008 * (terms - 30)
        - 1.1 * c["reliability"].to_numpy()
        + 0.25 * (issue.month.isin([11, 12]))      # holiday-season cash crunch
        + rng.normal(0, 0.4, N_INVOICES)
    )
    p_late = 1 / (1 + np.exp(-logit))
    late = rng.random(N_INVOICES) < p_late

    on_time_days = -rng.integers(0, 12, N_INVOICES)                    # paid 0-11 days early
    late_days = rng.gamma(2.0, 12 + 10 * (1 - c["reliability"].clip(-2, 2).to_numpy() / 2))
    days_vs_due = np.where(late, np.ceil(late_days), on_time_days)
    pay_date = due + pd.to_timedelta(days_vs_due, unit="D")

    invoices = pd.DataFrame({
        "invoice_id": [f"INV{i:05d}" for i in range(1, N_INVOICES + 1)],
        "customer_id": c["customer_id"],
        "issue_date": issue.strftime("%Y-%m-%d"),
        "due_date": due.strftime("%Y-%m-%d"),
        "amount": amount,
    })

    # Payments: anything that would land after AS_OF has not happened yet (still open).
    rows = []
    for inv, iss, pdt, amt in zip(invoices["invoice_id"], issue, pay_date, amount):
        if pdt > as_of:
            continue
        if rng.random() < 0.12:  # partial payment: two installments
            first = round(amt * rng.uniform(0.3, 0.7), 2)
            # first installment lands between issue date and final payment
            gap = max((pdt - iss).days, 1)
            first_date = iss + pd.Timedelta(days=int(rng.integers(0, gap)))
            rows.append((inv, first_date, first))
            rows.append((inv, pdt, round(amt - first, 2)))
        else:
            rows.append((inv, pdt, amt))
    payments = pd.DataFrame(rows, columns=["invoice_id", "payment_date", "amount"])
    payments["payment_date"] = pd.to_datetime(payments["payment_date"]).dt.strftime("%Y-%m-%d")
    payments.insert(0, "payment_id", [f"P{i:05d}" for i in range(1, len(payments) + 1)])
    return invoices, payments


def inject_dirty_data(invoices, payments, rng):
    """Real ledgers are messy. Add a few known problems for the quality checks."""
    invoices = invoices.copy()
    dupes = invoices.sample(15, random_state=1)                       # duplicate rows
    neg = invoices.sample(8, random_state=2).index
    invoices.loc[neg, "amount"] = -invoices.loc[neg, "amount"]        # negative amounts
    missing = invoices.sample(6, random_state=3).index
    invoices.loc[missing, "due_date"] = None                          # missing due dates
    invoices = pd.concat([invoices, dupes], ignore_index=True)

    orphans = pd.DataFrame({                                          # payments for unknown invoices
        "payment_id": [f"PX{i:03d}" for i in range(5)],
        "invoice_id": [f"INV9{i:04d}" for i in range(5)],
        "payment_date": "2026-06-01",
        "amount": 500.0,
    })
    over = payments.sample(4, random_state=4).index
    payments = payments.copy()
    payments.loc[over, "amount"] = (payments.loc[over, "amount"] * 1.5).round(2)  # overpayments
    return invoices, pd.concat([payments, orphans], ignore_index=True)


def main():
    rng = np.random.default_rng(SEED)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    customers = make_customers(rng)
    invoices, payments = make_invoices_and_payments(customers, rng)
    invoices, payments = inject_dirty_data(invoices, payments, rng)
    customers.drop(columns="reliability").to_csv(RAW_DIR / "customers.csv", index=False)
    invoices.to_csv(RAW_DIR / "invoices.csv", index=False)
    payments.to_csv(RAW_DIR / "payments.csv", index=False)
    print(f"Wrote {len(customers)} customers, {len(invoices)} invoice rows, "
          f"{len(payments)} payment rows to {RAW_DIR}")


if __name__ == "__main__":
    main()
