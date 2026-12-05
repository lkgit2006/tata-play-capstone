-- Q1: Revenue by plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT s.subscriber_id) AS unique_subscribers

FROM recharges r

JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id

JOIN plans p
    ON s.plan_id = p.plan_id

WHERE r.status = 'success'

GROUP BY p.plan_name

ORDER BY total_revenue DESC;
-- Q2: Subscribers with no successful recharges

SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months

FROM subscribers s

LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'

WHERE r.recharge_id IS NULL

ORDER BY s.subscriber_id;
-- Q3: Rank subscribers by total successful recharge amount within each city

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_inr), 0) AS total_spend
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),

ranked_subscribers AS (
    SELECT
        subscriber_id,
        city,
        total_spend,

        RANK() OVER (
            PARTITION BY city
            ORDER BY total_spend DESC
        ) AS rank_position,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total_spend DESC
        ) AS dense_rank_position,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_spend DESC, subscriber_id
        ) AS row_number_position

    FROM subscriber_totals
)

SELECT *
FROM ranked_subscribers
ORDER BY city, total_spend DESC, subscriber_id;
-- Q4: Running total of successful recharges for TP00010

SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total

FROM recharges

WHERE subscriber_id = 'TP00010'
  AND status = 'success'

ORDER BY recharge_date, recharge_id;