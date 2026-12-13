# AR Copilot: Accounts-Receivable Analytics

**Who will pay late, and who should we call first?**

AR Copilot is an end-to-end analytics app for an accounts-receivable (AR) team. It cleans a ledger of invoices and payments, reports the KPIs a finance team tracks (DSO, aging, late-payment rate), and uses a machine-learning model to rank open invoices by **dollars at risk**, so collectors can reach the riskiest customers *before* the due date.

> All data is simulated: 6,000 invoices from 400 business customers, January 2025 to November 2026. No real company or customer data is used.

![Overview](docs/overview.png)

## Results (simulated data)

| Metric | Value |
|---|---|
| Late-payment model ROC-AUC (on future invoices) | **0.73** |
| Baseline: credit score alone | 0.59 |
| Late rate in the test period: all invoices vs the model's riskiest 10% | 29% vs **61%** |
| Days sales outstanding (DSO) | 51 days |
| Dollars at risk in invoices not yet due | about $1.1M across 272 invoices |

## What it does

1. **Simulate** a realistic ledger (`src/generate_data.py`), including dirty data on purpose: duplicate invoices, negative amounts, missing due dates, payments for invoices that don't exist, and overpayments.
2. **Clean and load** (`src/etl.py`): 8 data-quality checks run on every load. Each problem is fixed, flagged or set aside, and logged to a `dq_log` table. Nothing is silently dropped.
3. **Report KPIs in SQL** (`sql/kpis.sql`): DSO, aging buckets, late rate by industry and by month, and the top overdue customers (CTEs and a window function).
4. **Predict late payments** (`src/model.py`): logistic regression on customer and invoice features, including the customer's payment history.
5. **Prioritize collections** (`app.py`): a Streamlit app with an overview dashboard, a collections queue ranked by dollars at risk (chance of paying late × open balance), model diagnostics and the data-quality log.

## How the model avoids cheating (data leakage)

- **Time-based split.** It trains on invoices issued before March 2026 and is tested on invoices issued after. That mirrors real use: learn from the past, predict the future.
- **History only as of the issue date.** "Late rate on past invoices" counts only invoices whose due date had passed *on the day the new invoice was issued*. Any later payments are invisible to the model.
- **A baseline to beat.** Ranking by credit score alone gives an AUC of 0.59; the model reaches 0.73.

## Run it (Mac)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline      # generate data -> clean -> load SQLite -> train -> score (about 15 seconds)
streamlit run app.py        # opens in your browser
pytest                      # data-quality tests
```

## Project layout

```
app.py                 Streamlit dashboard (4 pages)
src/generate_data.py   simulated customers, invoices, payments (+ dirty data)
src/etl.py             data-quality checks and load into SQLite
src/model.py           features, time-based split, logistic regression, scoring
src/pipeline.py        runs every step in order
sql/schema_views.sql   invoice_status and invoice_outcome views
sql/kpis.sql           named KPI queries
tests/                 pytest checks for the data-quality rules
```

## Key terms

- **Accounts receivable (AR):** money customers owe for work already delivered.
- **DSO (days sales outstanding):** about how many days it takes to collect; open AR ÷ recent sales × days.
- **Aging:** open balances grouped by how far past due they are (current, 1–30, 31–60, 61–90, 90+ days).
- **ROC-AUC:** the chance the model ranks a randomly chosen late invoice above an on-time one. 0.5 is a coin flip; 1.0 is perfect.

## Next steps

- Try gradient boosting (XGBoost) against the logistic regression baseline.
- Add a 30/60/90-day cash collection forecast.
- Add a feature for invoices from a customer's first 90 days.

Built by Afolabi Adebiyi · Python, SQL (SQLite), pandas, scikit-learn, Streamlit
