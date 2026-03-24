-- ══════════════════════════════════════════════════════════════
--  DemandPulse Analytics — SQL Queries
--  Dataset: Historical Product Demand
--  Author: Divyanshi Singh
-- ══════════════════════════════════════════════════════════════

-- ── 1. BASIC OVERVIEW ─────────────────────────────────────────

-- Total records
SELECT COUNT(*) AS total_records FROM product_demand;

-- Total demand by warehouse
SELECT
    Warehouse,
    SUM(Order_Demand) AS total_demand,
    AVG(Order_Demand) AS avg_demand,
    COUNT(*)          AS total_orders
FROM product_demand
GROUP BY Warehouse
ORDER BY total_demand DESC;

-- Total demand by product category
SELECT
    Product_Category,
    SUM(Order_Demand) AS total_demand,
    AVG(Order_Demand) AS avg_demand,
    COUNT(DISTINCT Product_Code) AS unique_products
FROM product_demand
GROUP BY Product_Category
ORDER BY total_demand DESC;

-- ── 2. TOP N ANALYSIS ─────────────────────────────────────────

-- Top 10 products by total demand
SELECT
    Product_Code,
    SUM(Order_Demand) AS total_demand,
    AVG(Order_Demand) AS avg_demand,
    COUNT(*)          AS total_orders
FROM product_demand
GROUP BY Product_Code
ORDER BY total_demand DESC
LIMIT 10;

-- Top 5 categories per warehouse
SELECT
    Warehouse,
    Product_Category,
    SUM(Order_Demand) AS total_demand
FROM product_demand
GROUP BY Warehouse, Product_Category
ORDER BY Warehouse, total_demand DESC;

-- ── 3. TIME SERIES ANALYSIS ───────────────────────────────────

-- Yearly demand trend
SELECT
    YEAR(Date)        AS year,
    SUM(Order_Demand) AS total_demand,
    AVG(Order_Demand) AS avg_demand,
    COUNT(*)          AS total_orders
FROM product_demand
WHERE Date IS NOT NULL
GROUP BY YEAR(Date)
ORDER BY year;

-- Monthly demand pattern
SELECT
    MONTH(Date)       AS month,
    SUM(Order_Demand) AS total_demand,
    AVG(Order_Demand) AS avg_demand
FROM product_demand
WHERE Date IS NOT NULL
GROUP BY MONTH(Date)
ORDER BY month;

-- Quarterly demand
SELECT
    YEAR(Date)        AS year,
    QUARTER(Date)     AS quarter,
    SUM(Order_Demand) AS total_demand
FROM product_demand
WHERE Date IS NOT NULL
GROUP BY YEAR(Date), QUARTER(Date)
ORDER BY year, quarter;

-- ── 4. WAREHOUSE ANALYSIS ─────────────────────────────────────

-- Warehouse performance comparison
SELECT
    Warehouse,
    COUNT(DISTINCT Product_Code)     AS unique_products,
    COUNT(DISTINCT Product_Category) AS unique_categories,
    SUM(Order_Demand)                AS total_demand,
    AVG(Order_Demand)                AS avg_demand,
    MAX(Order_Demand)                AS max_order,
    MIN(Order_Demand)                AS min_order
FROM product_demand
GROUP BY Warehouse;

-- Warehouse yearly growth
SELECT
    Warehouse,
    YEAR(Date)        AS year,
    SUM(Order_Demand) AS total_demand,
    LAG(SUM(Order_Demand)) OVER (PARTITION BY Warehouse ORDER BY YEAR(Date)) AS prev_year_demand,
    ROUND((SUM(Order_Demand) - LAG(SUM(Order_Demand)) OVER
        (PARTITION BY Warehouse ORDER BY YEAR(Date))) /
        LAG(SUM(Order_Demand)) OVER
        (PARTITION BY Warehouse ORDER BY YEAR(Date)) * 100, 2) AS growth_pct
FROM product_demand
WHERE Date IS NOT NULL
GROUP BY Warehouse, YEAR(Date)
ORDER BY Warehouse, year;

-- ── 5. PRODUCT ANALYSIS ───────────────────────────────────────

-- Product demand ranking within category
SELECT
    Product_Code,
    Product_Category,
    SUM(Order_Demand) AS total_demand,
    RANK() OVER (PARTITION BY Product_Category
                 ORDER BY SUM(Order_Demand) DESC) AS rank_in_category
FROM product_demand
GROUP BY Product_Code, Product_Category
ORDER BY Product_Category, rank_in_category;

-- Products with consistently high demand
SELECT
    Product_Code,
    Product_Category,
    Warehouse,
    AVG(Order_Demand)    AS avg_demand,
    STDDEV(Order_Demand) AS demand_volatility,
    COUNT(*)             AS order_frequency
FROM product_demand
GROUP BY Product_Code, Product_Category, Warehouse
HAVING AVG(Order_Demand) > 5000
ORDER BY avg_demand DESC
LIMIT 20;

-- ── 6. DEMAND FORECASTING SUPPORT ────────────────────────────

-- Moving average (3-month) per product
SELECT
    Product_Code,
    Date,
    Order_Demand,
    AVG(Order_Demand) OVER (
        PARTITION BY Product_Code
        ORDER BY Date
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS moving_avg_3m
FROM product_demand
WHERE Date IS NOT NULL
ORDER BY Product_Code, Date;

-- Demand variability per product
SELECT
    Product_Code,
    AVG(Order_Demand)    AS avg_demand,
    STDDEV(Order_Demand) AS std_demand,
    STDDEV(Order_Demand) / AVG(Order_Demand) AS coefficient_of_variation,
    CASE
        WHEN STDDEV(Order_Demand)/AVG(Order_Demand) < 0.3 THEN 'Stable'
        WHEN STDDEV(Order_Demand)/AVG(Order_Demand) < 0.6 THEN 'Moderate'
        ELSE 'Volatile'
    END AS demand_pattern
FROM product_demand
GROUP BY Product_Code
ORDER BY coefficient_of_variation DESC;

-- ── 7. KPIs SUMMARY ───────────────────────────────────────────

-- Overall KPI summary
SELECT
    COUNT(*)                              AS total_records,
    COUNT(DISTINCT Product_Code)          AS total_products,
    COUNT(DISTINCT Warehouse)             AS total_warehouses,
    COUNT(DISTINCT Product_Category)      AS total_categories,
    SUM(Order_Demand)                     AS total_demand,
    AVG(Order_Demand)                     AS avg_demand,
    MAX(Order_Demand)                     AS max_single_order,
    MIN(Date)                             AS earliest_date,
    MAX(Date)                             AS latest_date
FROM product_demand;
