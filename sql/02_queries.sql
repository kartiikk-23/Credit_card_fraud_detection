-- ---------------------------------------------------------------------
-- Q1. Transaction count, fraud count, fraud rate and total fraud amount
-- ---------------------------------------------------------------------
SELECT COUNT(*)                                   AS transactions,
       SUM(class)                                 AS frauds,
       ROUND(100.0 * SUM(class) / COUNT(*), 4)    AS fraud_rate_pct,
       ROUND((SUM(amount) FILTER (WHERE class = 1))::numeric, 2) AS total_fraud_amount
FROM cc;


-- ---------------------------------------------------------------------
-- Q2. Fraud count and rate per hour index, with a 3-hour moving average
--     of the fraud count (current hour plus the two before it).
-- ---------------------------------------------------------------------
WITH hourly AS (
    SELECT FLOOR(time / 3600)::int AS hour_idx,
           COUNT(*)                AS transactions,
           SUM(class)              AS frauds
    FROM cc
    GROUP BY 1
)
SELECT hour_idx,
       transactions,
       frauds,
       ROUND(100.0 * frauds / transactions, 4) AS fraud_rate_pct,
       ROUND(AVG(frauds) OVER (ORDER BY hour_idx
                               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS frauds_3h_moving_avg
FROM hourly
ORDER BY hour_idx;


-- ---------------------------------------------------------------------
-- Q3. Amount bands: transactions, fraud rate, average amount.
--     Assumption: lower bound inclusive, upper bound exclusive;
--     the last band is amount >= 1000.
-- ---------------------------------------------------------------------
SELECT CASE
           WHEN amount <  10   THEN '1) 0 to 10'
           WHEN amount <  50   THEN '2) 10 to 50'
           WHEN amount <  200  THEN '3) 50 to 200'
           WHEN amount <  1000 THEN '4) 200 to 1000'
           ELSE                     '5) above 1000'
       END                                          AS amount_band,
       COUNT(*)                                     AS transactions,
       SUM(class)                                   AS frauds,
       ROUND(100.0 * SUM(class) / COUNT(*), 4)      AS fraud_rate_pct,
       ROUND(AVG(amount)::numeric, 2)               AS avg_amount
FROM cc
GROUP BY 1
ORDER BY 1;


-- ---------------------------------------------------------------------
-- Q4. NTILE(10) deciles of Amount with the fraud rate in each.
--     Many transactions share the same Amount, so rows with equal amounts
--     can fall on either side of a decile boundary; row_number is used as a
--     tie-breaker so the result is reproducible.
-- ---------------------------------------------------------------------
WITH deciles AS (
    SELECT amount, class,
           NTILE(10) OVER (ORDER BY amount, row_number) AS amount_decile
    FROM cc
)
SELECT amount_decile,
       COUNT(*)                                 AS transactions,
       ROUND(MIN(amount)::numeric, 2)           AS min_amount,
       ROUND(MAX(amount)::numeric, 2)           AS max_amount,
       SUM(class)                               AS frauds,
       ROUND(100.0 * SUM(class) / COUNT(*), 4)  AS fraud_rate_pct
FROM deciles
GROUP BY amount_decile
ORDER BY amount_decile;


-- ---------------------------------------------------------------------
-- Q5. The five V columns with the largest absolute difference in mean
--     between fraud and non-fraud (means computed in SQL, then compared).
-- ---------------------------------------------------------------------
WITH m AS (
    SELECT
        AVG(v1) FILTER (WHERE class = 1) AS f_v1,
        AVG(v1) FILTER (WHERE class = 0) AS n_v1,
        AVG(v2) FILTER (WHERE class = 1) AS f_v2,
        AVG(v2) FILTER (WHERE class = 0) AS n_v2,
        AVG(v3) FILTER (WHERE class = 1) AS f_v3,
        AVG(v3) FILTER (WHERE class = 0) AS n_v3,
        AVG(v4) FILTER (WHERE class = 1) AS f_v4,
        AVG(v4) FILTER (WHERE class = 0) AS n_v4,
        AVG(v5) FILTER (WHERE class = 1) AS f_v5,
        AVG(v5) FILTER (WHERE class = 0) AS n_v5,
        AVG(v6) FILTER (WHERE class = 1) AS f_v6,
        AVG(v6) FILTER (WHERE class = 0) AS n_v6,
        AVG(v7) FILTER (WHERE class = 1) AS f_v7,
        AVG(v7) FILTER (WHERE class = 0) AS n_v7,
        AVG(v8) FILTER (WHERE class = 1) AS f_v8,
        AVG(v8) FILTER (WHERE class = 0) AS n_v8,
        AVG(v9) FILTER (WHERE class = 1) AS f_v9,
        AVG(v9) FILTER (WHERE class = 0) AS n_v9,
        AVG(v10) FILTER (WHERE class = 1) AS f_v10,
        AVG(v10) FILTER (WHERE class = 0) AS n_v10,
        AVG(v11) FILTER (WHERE class = 1) AS f_v11,
        AVG(v11) FILTER (WHERE class = 0) AS n_v11,
        AVG(v12) FILTER (WHERE class = 1) AS f_v12,
        AVG(v12) FILTER (WHERE class = 0) AS n_v12,
        AVG(v13) FILTER (WHERE class = 1) AS f_v13,
        AVG(v13) FILTER (WHERE class = 0) AS n_v13,
        AVG(v14) FILTER (WHERE class = 1) AS f_v14,
        AVG(v14) FILTER (WHERE class = 0) AS n_v14,
        AVG(v15) FILTER (WHERE class = 1) AS f_v15,
        AVG(v15) FILTER (WHERE class = 0) AS n_v15,
        AVG(v16) FILTER (WHERE class = 1) AS f_v16,
        AVG(v16) FILTER (WHERE class = 0) AS n_v16,
        AVG(v17) FILTER (WHERE class = 1) AS f_v17,
        AVG(v17) FILTER (WHERE class = 0) AS n_v17,
        AVG(v18) FILTER (WHERE class = 1) AS f_v18,
        AVG(v18) FILTER (WHERE class = 0) AS n_v18,
        AVG(v19) FILTER (WHERE class = 1) AS f_v19,
        AVG(v19) FILTER (WHERE class = 0) AS n_v19,
        AVG(v20) FILTER (WHERE class = 1) AS f_v20,
        AVG(v20) FILTER (WHERE class = 0) AS n_v20,
        AVG(v21) FILTER (WHERE class = 1) AS f_v21,
        AVG(v21) FILTER (WHERE class = 0) AS n_v21,
        AVG(v22) FILTER (WHERE class = 1) AS f_v22,
        AVG(v22) FILTER (WHERE class = 0) AS n_v22,
        AVG(v23) FILTER (WHERE class = 1) AS f_v23,
        AVG(v23) FILTER (WHERE class = 0) AS n_v23,
        AVG(v24) FILTER (WHERE class = 1) AS f_v24,
        AVG(v24) FILTER (WHERE class = 0) AS n_v24,
        AVG(v25) FILTER (WHERE class = 1) AS f_v25,
        AVG(v25) FILTER (WHERE class = 0) AS n_v25,
        AVG(v26) FILTER (WHERE class = 1) AS f_v26,
        AVG(v26) FILTER (WHERE class = 0) AS n_v26,
        AVG(v27) FILTER (WHERE class = 1) AS f_v27,
        AVG(v27) FILTER (WHERE class = 0) AS n_v27,
        AVG(v28) FILTER (WHERE class = 1) AS f_v28,
        AVG(v28) FILTER (WHERE class = 0) AS n_v28
    FROM cc
)
SELECT t.feature,
       ROUND(t.mean_fraud::numeric, 4)                         AS mean_fraud,
       ROUND(t.mean_non_fraud::numeric, 4)                     AS mean_non_fraud,
       ROUND(ABS(t.mean_fraud - t.mean_non_fraud)::numeric, 4) AS abs_mean_diff
FROM m
CROSS JOIN LATERAL (VALUES
        ('V1', f_v1, n_v1),
        ('V2', f_v2, n_v2),
        ('V3', f_v3, n_v3),
        ('V4', f_v4, n_v4),
        ('V5', f_v5, n_v5),
        ('V6', f_v6, n_v6),
        ('V7', f_v7, n_v7),
        ('V8', f_v8, n_v8),
        ('V9', f_v9, n_v9),
        ('V10', f_v10, n_v10),
        ('V11', f_v11, n_v11),
        ('V12', f_v12, n_v12),
        ('V13', f_v13, n_v13),
        ('V14', f_v14, n_v14),
        ('V15', f_v15, n_v15),
        ('V16', f_v16, n_v16),
        ('V17', f_v17, n_v17),
        ('V18', f_v18, n_v18),
        ('V19', f_v19, n_v19),
        ('V20', f_v20, n_v20),
        ('V21', f_v21, n_v21),
        ('V22', f_v22, n_v22),
        ('V23', f_v23, n_v23),
        ('V24', f_v24, n_v24),
        ('V25', f_v25, n_v25),
        ('V26', f_v26, n_v26),
        ('V27', f_v27, n_v27),
        ('V28', f_v28, n_v28)
     ) AS t(feature, mean_fraud, mean_non_fraud)
ORDER BY ABS(t.mean_fraud - t.mean_non_fraud) DESC
LIMIT 5;


-- ---------------------------------------------------------------------
-- Q6. Duplicate transactions: GROUP BY Time, Amount, V1 HAVING COUNT(*) > 1
-- ---------------------------------------------------------------------
-- 6a. The duplicated keys (most repeated first)
SELECT time, amount, v1, COUNT(*) AS copies, SUM(class) AS frauds_in_group
FROM cc
GROUP BY time, amount, v1
HAVING COUNT(*) > 1
ORDER BY copies DESC, time
LIMIT 20;

-- 6b. Summary: how many keys are duplicated and how many surplus rows that is
WITH dup AS (
    SELECT COUNT(*) AS copies, SUM(class) AS frauds
    FROM cc
    GROUP BY time, amount, v1
    HAVING COUNT(*) > 1
)
SELECT COUNT(*)                         AS duplicated_keys,
       SUM(copies)                      AS rows_in_those_keys,
       SUM(copies - 1)                  AS surplus_rows_to_drop
FROM dup;


-- ---------------------------------------------------------------------
-- Q7. Threshold sweep on cc_pred: thresholds 0.1, 0.2 ... 0.9
--     (a CTE of thresholds cross-joined to the predictions).
--     Alert = score >= threshold. Missed = fraud with no alert.
-- ---------------------------------------------------------------------
WITH thresholds AS (
    SELECT (g / 10.0)::numeric(2,1) AS thr FROM generate_series(1, 9) AS g
)
SELECT t.thr                                                        AS threshold,
       COUNT(*) FILTER (WHERE p.score >= t.thr)                     AS alerts,
       COUNT(*) FILTER (WHERE p.score >= t.thr AND p.class = 1)     AS true_positives,
       COUNT(*) FILTER (WHERE p.score >= t.thr AND p.class = 0)     AS false_positives,
       COUNT(*) FILTER (WHERE p.score <  t.thr AND p.class = 1)     AS missed_frauds,
       ROUND(1.0 * COUNT(*) FILTER (WHERE p.score >= t.thr AND p.class = 1)
             / NULLIF(COUNT(*) FILTER (WHERE p.score >= t.thr), 0), 4)  AS precision,
       ROUND(1.0 * COUNT(*) FILTER (WHERE p.score >= t.thr AND p.class = 1)
             / NULLIF(COUNT(*) FILTER (WHERE p.class = 1), 0), 4)       AS recall
FROM thresholds t
CROSS JOIN cc_pred p
GROUP BY t.thr
ORDER BY t.thr;


-- ---------------------------------------------------------------------
-- Q8. Query 7 plus net savings:
--     net savings = fraud amount caught - alerts * review cost.
--     Review cost per alert = 10 (the same assumption as the ML part);
--     change it in the params CTE.
-- ---------------------------------------------------------------------
WITH params AS (
    SELECT 10.0 AS review_cost
),
thresholds AS (
    SELECT (g / 10.0)::numeric(2,1) AS thr FROM generate_series(1, 9) AS g
)
SELECT t.thr                                                        AS threshold,
       COUNT(*) FILTER (WHERE p.score >= t.thr)                     AS alerts,
       COUNT(*) FILTER (WHERE p.score >= t.thr AND p.class = 1)     AS true_positives,
       COUNT(*) FILTER (WHERE p.score >= t.thr AND p.class = 0)     AS false_positives,
       COUNT(*) FILTER (WHERE p.score <  t.thr AND p.class = 1)     AS missed_frauds,
       ROUND(1.0 * COUNT(*) FILTER (WHERE p.score >= t.thr AND p.class = 1)
             / NULLIF(COUNT(*) FILTER (WHERE p.score >= t.thr), 0), 4)  AS precision,
       ROUND(1.0 * COUNT(*) FILTER (WHERE p.score >= t.thr AND p.class = 1)
             / NULLIF(COUNT(*) FILTER (WHERE p.class = 1), 0), 4)       AS recall,
       ROUND((COALESCE(SUM(p.amount) FILTER (WHERE p.score >= t.thr AND p.class = 1), 0)
              - COUNT(*) FILTER (WHERE p.score >= t.thr) * MAX(pr.review_cost))::numeric, 2) AS net_savings
FROM thresholds t
CROSS JOIN cc_pred p
CROSS JOIN params pr
GROUP BY t.thr
ORDER BY t.thr;
