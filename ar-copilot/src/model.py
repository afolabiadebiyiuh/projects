"""Predict which invoices will be paid late, then rank open invoices by dollars at risk.

Leakage rule: a feature may only use information that was known on the day the
invoice was issued. Payment-history features therefore look only at a customer's
earlier invoices whose due date had already passed by that day.
"""
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DB_PATH, MODEL_DIR, TRAIN_END

NUMERIC = ["credit_score", "log_amount", "payment_terms", "holiday_season",
           "prior_invoices", "has_history", "prior_late_rate", "prior_avg_days_late"]
CATEGORICAL = ["industry"]


def load_invoices():
    sql = """
        SELECT o.*, c.industry, c.credit_score, c.payment_terms
        FROM invoice_outcome o JOIN customers c USING (customer_id)
    """
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql_query(sql, con)
    for col in ["issue_date", "due_date", "last_payment_date"]:
        df[col] = pd.to_datetime(df[col])
    # Date the invoice was fully paid (NaT if still open).
    df["paid_date"] = df["last_payment_date"].where(df["is_paid"] == 1)
    return df


def add_history_features(df):
    """For each invoice, summarize the customer's earlier invoices as known on its issue date."""
    rows = {}
    for _, g in df.groupby("customer_id"):
        due = g["due_date"].to_numpy()
        paid = g["paid_date"].to_numpy()
        for idx, issue in zip(g.index, g["issue_date"].to_numpy()):
            prior = due < issue                      # due before this invoice was issued
            if not prior.any():
                rows[idx] = (0, 0, np.nan, np.nan)
                continue
            p_due, p_paid = due[prior], paid[prior]
            unpaid_then = np.isnat(p_paid) | (p_paid > issue)
            settled = np.where(unpaid_then, issue, p_paid)   # pay date, or "still open" at issue
            days_late = ((settled - p_due) / np.timedelta64(1, "D")).clip(min=0)
            late = unpaid_then | (p_paid > p_due)
            rows[idx] = (int(prior.sum()), 1, late.mean(), days_late.mean())
    hist = pd.DataFrame.from_dict(rows, orient="index", columns=[
        "prior_invoices", "has_history", "prior_late_rate", "prior_avg_days_late"])
    df = df.join(hist)
    df["prior_late_rate"] = df["prior_late_rate"].fillna(0)        # has_history=0 marks these
    df["prior_avg_days_late"] = df["prior_avg_days_late"].fillna(0)
    df["log_amount"] = np.log(df["amount"])
    df["holiday_season"] = df["issue_date"].dt.month.isin([11, 12]).astype(int)
    return df


def build_model():
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])


def main():
    df = add_history_features(load_invoices())
    known = df[df["is_late"].notna()]
    train = known[known["issue_date"] < TRAIN_END]          # time-based split:
    test = known[known["issue_date"] >= TRAIN_END]          # train on the past, test on the future

    model = build_model().fit(train[NUMERIC + CATEGORICAL], train["is_late"].astype(int))
    p_test = model.predict_proba(test[NUMERIC + CATEGORICAL])[:, 1]
    y_test = test["is_late"].astype(int).to_numpy()
    auc = roc_auc_score(y_test, p_test)
    # Baseline to beat: rank by credit score alone (lower score = riskier).
    baseline_auc = roc_auc_score(y_test, -test["credit_score"])

    # Of the riskiest 10% the model flags, how many were actually late?
    top = p_test >= np.quantile(p_test, 0.9)
    fpr, tpr, _ = roc_curve(y_test, p_test)
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = sorted(zip(names, model.named_steps["clf"].coef_[0]), key=lambda t: -abs(t[1]))

    metrics = {
        "roc_auc": round(float(auc), 3),
        "baseline_auc_credit_score_only": round(float(baseline_auc), 3),
        "train_invoices": int(len(train)),
        "test_invoices": int(len(test)),
        "base_late_rate": round(float(y_test.mean()), 3),
        "late_rate_in_top_10pct": round(float(y_test[top].mean()), 3),
        "train_period": f"issued before {TRAIN_END}",
        "test_period": f"issued on/after {TRAIN_END}",
        "roc_curve": {"fpr": fpr[::max(1, len(fpr) // 100)].round(4).tolist(),
                      "tpr": tpr[::max(1, len(tpr) // 100)].round(4).tolist()},
        "coefficients": [{"feature": n.split("__")[-1], "weight": round(float(w), 3)} for n, w in coefs],
    }

    # Score open invoices that are not due yet: who should we contact before they go late?
    open_ = df[(df["is_paid"] == 0) & (df["days_past_due"] <= 0)].copy()
    open_["p_late"] = model.predict_proba(open_[NUMERIC + CATEGORICAL])[:, 1]
    open_["dollars_at_risk"] = (open_["p_late"] * open_["open_balance"]).round(2)
    scores = open_[["invoice_id", "customer_id", "industry", "due_date", "open_balance",
                    "p_late", "dollars_at_risk"]].sort_values("dollars_at_risk", ascending=False)
    scores["due_date"] = scores["due_date"].dt.strftime("%Y-%m-%d")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "late_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with sqlite3.connect(DB_PATH) as con:
        scores.to_sql("risk_scores", con, if_exists="replace", index=False)

    print(f"ROC-AUC on future invoices: {auc:.3f} vs credit-score-only baseline {baseline_auc:.3f}  "
          f"(base late rate {y_test.mean():.1%}, top-10% late rate {y_test[top].mean():.1%})")
    print(f"Scored {len(scores)} open invoices; ${scores['dollars_at_risk'].sum():,.0f} at risk")


if __name__ == "__main__":
    main()
