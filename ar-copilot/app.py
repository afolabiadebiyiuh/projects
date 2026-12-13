"""AR Copilot dashboard. Run with: streamlit run app.py"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from src.config import AS_OF, DB_PATH, MODEL_DIR
from src.db import query

st.set_page_config(page_title="AR Copilot", page_icon="💵", layout="wide")

if not DB_PATH.exists():
    # First run (e.g. on Streamlit Community Cloud): build the data and models once.
    from src import generate_data, etl, model
    with st.spinner("First run: generating data and training the model (about 15 seconds)..."):
        for step in (generate_data, etl, model):
            step.main()

st.sidebar.title("AR Copilot")
st.sidebar.caption(f"Simulated ledger · as of {AS_OF}")
page = st.sidebar.radio("Page", ["Overview", "Collections queue", "Late-payment model", "Data quality"])


def money(x):
    return f"${x:,.0f}"


if page == "Overview":
    st.title("Accounts receivable overview")
    h = query("headline").iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open AR", money(h.ar_balance))
    c2.metric("Overdue", money(h.overdue_balance), f"{h.pct_overdue}% of AR", delta_color="off")
    c3.metric("DSO", f"{h.dso_days} days", help="Open AR ÷ last 90 days of sales × 90")
    c4.metric("Late-payment rate", f"{h.late_rate_pct}%")

    left, right = st.columns(2)
    with left:
        st.subheader("Aging: open balance by days past due")
        aging = query("aging")
        st.altair_chart(alt.Chart(aging).mark_bar().encode(
            x=alt.X("bucket:N", title=None, sort=None),
            y=alt.Y("open_balance:Q", title="Open balance ($)"),
            tooltip=["bucket", "invoices", alt.Tooltip("open_balance:Q", format="$,.0f")],
        ), width="stretch")
    with right:
        st.subheader("Late-payment rate by industry")
        ind = query("late_by_industry")
        st.altair_chart(alt.Chart(ind).mark_bar().encode(
            x=alt.X("late_rate_pct:Q", title="Late rate (%)"),
            y=alt.Y("industry:N", sort="-x", title=None),
            tooltip=["industry", "invoices", "late_rate_pct"],
        ), width="stretch")

    st.subheader("Late-payment rate by due month")
    trend = query("monthly_late_rate")
    st.line_chart(trend, x="due_month", y="late_rate_pct")

    st.subheader("Top 20 overdue customers")
    st.dataframe(query("top_overdue_customers"), hide_index=True, width="stretch")

elif page == "Collections queue":
    st.title("Collections queue")
    st.write("Open invoices that are **not due yet**, ranked by **dollars at risk** "
             "(chance of paying late × open balance). Contact the top of the list before the due date.")
    q = query("SELECT * FROM risk_scores")
    industries = st.multiselect("Industry", sorted(q["industry"].unique()))
    min_p = st.slider("Minimum chance of paying late", 0.0, 1.0, 0.0, 0.05)
    if industries:
        q = q[q["industry"].isin(industries)]
    q = q[q["p_late"] >= min_p]
    c1, c2, c3 = st.columns(3)
    c1.metric("Invoices", len(q))
    c2.metric("Open balance", money(q["open_balance"].sum()))
    c3.metric("Dollars at risk", money(q["dollars_at_risk"].sum()))
    st.dataframe(
        q, hide_index=True, width="stretch",
        column_config={
            "p_late": st.column_config.ProgressColumn("Chance late", format="percent", min_value=0, max_value=1),
            "open_balance": st.column_config.NumberColumn("Open balance", format="dollar"),
            "dollars_at_risk": st.column_config.NumberColumn("Dollars at risk", format="dollar"),
        },
    )
    st.download_button("Download queue as CSV", q.to_csv(index=False), "collections_queue.csv")

elif page == "Late-payment model":
    st.title("Late-payment model")
    m = json.loads((MODEL_DIR / "metrics.json").read_text())
    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC (future invoices)", m["roc_auc"],
              f"{m['roc_auc'] - m['baseline_auc_credit_score_only']:+.3f} vs credit score alone")
    c2.metric("Late rate overall", f"{m['base_late_rate']:.0%}")
    c3.metric("Late rate in model's top 10%", f"{m['late_rate_in_top_10pct']:.0%}")
    st.caption(f"Logistic regression · trained on {m['train_invoices']:,} invoices {m['train_period']}, "
               f"tested on {m['test_invoices']:,} invoices {m['test_period']}. "
               "History features use only what was known on each invoice's issue date (no leakage).")

    left, right = st.columns(2)
    with left:
        st.subheader("ROC curve")
        roc = pd.DataFrame(m["roc_curve"])
        line = alt.Chart(roc).mark_line().encode(x=alt.X("fpr", title="False positive rate"),
                                                 y=alt.Y("tpr", title="True positive rate"))
        diag = alt.Chart(pd.DataFrame({"fpr": [0, 1], "tpr": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="fpr", y="tpr")
        st.altair_chart(line + diag, width="stretch")
    with right:
        st.subheader("What drives lateness")
        coefs = pd.DataFrame(m["coefficients"])
        st.altair_chart(alt.Chart(coefs).mark_bar().encode(
            x=alt.X("weight:Q", title="Effect on late odds (standardized)"),
            y=alt.Y("feature:N", sort="-x", title=None),
            color=alt.condition("datum.weight > 0", alt.value("#d1495b"), alt.value("#2e86ab")),
        ), width="stretch")
        st.caption("Red raises the chance of paying late; blue lowers it. Each weight is the effect "
                   "after controlling for everything else, so an industry with a high raw late rate "
                   "(Overview page) can look small here when invoice size and payment history already explain it.")

else:
    st.title("Data quality checks")
    st.write("Every load runs these checks. Problems are fixed, flagged or set aside, never silently dropped.")
    st.dataframe(query("SELECT * FROM dq_log"), hide_index=True, width="stretch")
