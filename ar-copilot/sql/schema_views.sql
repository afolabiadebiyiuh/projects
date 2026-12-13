-- Views built on the clean tables. "Today" comes from the one-row settings table.

DROP VIEW IF EXISTS invoice_status;
CREATE VIEW invoice_status AS
WITH paid AS (
    SELECT invoice_id,
           SUM(amount)       AS paid_total,
           MAX(payment_date) AS last_payment_date
    FROM payments
    GROUP BY invoice_id
)
SELECT i.invoice_id,
       i.customer_id,
       i.issue_date,
       i.due_date,
       i.amount,
       COALESCE(p.paid_total, 0)                          AS paid_total,
       p.last_payment_date,
       MAX(i.amount - COALESCE(p.paid_total, 0), 0)       AS open_balance,
       CASE WHEN COALESCE(p.paid_total, 0) >= i.amount - 0.01 THEN 1 ELSE 0 END AS is_paid,
       CASE WHEN COALESCE(p.paid_total, 0) < i.amount - 0.01
            THEN CAST(julianday((SELECT as_of FROM settings)) - julianday(i.due_date) AS INTEGER)
       END                                                AS days_past_due
FROM invoices i
LEFT JOIN paid p ON p.invoice_id = i.invoice_id;

-- Known outcome: an invoice counts as late if it was paid after its due date,
-- or it is still unpaid past its due date.
DROP VIEW IF EXISTS invoice_outcome;
CREATE VIEW invoice_outcome AS
SELECT s.*,
       CASE
           WHEN s.is_paid = 1 AND s.last_payment_date > s.due_date THEN 1
           WHEN s.is_paid = 0 AND s.due_date < (SELECT as_of FROM settings) THEN 1
           WHEN s.is_paid = 1 THEN 0
       END AS is_late            -- NULL = not due yet, outcome unknown
FROM invoice_status s;
