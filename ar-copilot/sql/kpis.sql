-- name: headline
-- AR balance, overdue share and DSO (days sales outstanding).
-- DSO = open AR / credit sales in the last 90 days x 90.
WITH ar AS (
    SELECT SUM(open_balance)                                         AS ar_balance,
           SUM(CASE WHEN days_past_due > 0 THEN open_balance END)    AS overdue_balance
    FROM invoice_status
),
sales AS (
    SELECT SUM(amount) AS sales_90d
    FROM invoices
    WHERE issue_date > date((SELECT as_of FROM settings), '-90 day')
)
SELECT ROUND(ar.ar_balance, 2)                                   AS ar_balance,
       ROUND(ar.overdue_balance, 2)                              AS overdue_balance,
       ROUND(100.0 * ar.overdue_balance / ar.ar_balance, 1)      AS pct_overdue,
       ROUND(ar.ar_balance / sales.sales_90d * 90, 1)            AS dso_days,
       (SELECT ROUND(100.0 * AVG(is_late), 1)
        FROM invoice_outcome WHERE is_late IS NOT NULL)          AS late_rate_pct
FROM ar, sales;

-- name: aging
-- Open balance by how far past due it is.
SELECT CASE
           WHEN days_past_due <= 0  THEN '1. Current'
           WHEN days_past_due <= 30 THEN '2. 1-30 days'
           WHEN days_past_due <= 60 THEN '3. 31-60 days'
           WHEN days_past_due <= 90 THEN '4. 61-90 days'
           ELSE '5. 90+ days'
       END                         AS bucket,
       COUNT(*)                    AS invoices,
       ROUND(SUM(open_balance), 2) AS open_balance
FROM invoice_status
WHERE is_paid = 0
GROUP BY bucket
ORDER BY bucket;

-- name: late_by_industry
SELECT c.industry,
       COUNT(*)                          AS invoices,
       ROUND(100.0 * AVG(o.is_late), 1)  AS late_rate_pct
FROM invoice_outcome o
JOIN customers c ON c.customer_id = o.customer_id
WHERE o.is_late IS NOT NULL
GROUP BY c.industry
ORDER BY late_rate_pct DESC;

-- name: top_overdue_customers
-- Who owes the most past-due money, and how often they pay late.
WITH overdue AS (
    SELECT customer_id,
           SUM(open_balance)  AS overdue_balance,
           MAX(days_past_due) AS oldest_days_past_due
    FROM invoice_status
    WHERE is_paid = 0 AND days_past_due > 0
    GROUP BY customer_id
),
history AS (
    SELECT customer_id,
           ROUND(100.0 * AVG(is_late), 1) AS late_rate_pct
    FROM invoice_outcome
    WHERE is_late IS NOT NULL
    GROUP BY customer_id
)
SELECT o.customer_id,
       c.industry,
       ROUND(o.overdue_balance, 2) AS overdue_balance,
       o.oldest_days_past_due,
       h.late_rate_pct,
       RANK() OVER (ORDER BY o.overdue_balance DESC) AS rank
FROM overdue o
JOIN customers c ON c.customer_id = o.customer_id
LEFT JOIN history h ON h.customer_id = o.customer_id
ORDER BY rank
LIMIT 20;

-- name: monthly_late_rate
SELECT substr(due_date, 1, 7)           AS due_month,
       COUNT(*)                         AS invoices,
       ROUND(100.0 * AVG(is_late), 1)   AS late_rate_pct
FROM invoice_outcome
WHERE is_late IS NOT NULL
GROUP BY due_month
ORDER BY due_month;
