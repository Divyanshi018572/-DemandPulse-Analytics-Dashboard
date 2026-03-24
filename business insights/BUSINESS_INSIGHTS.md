# Business Insights — DemandPulse Analytics

> [Back to Main README](README.md)

**Author:** Divyanshi Singh

---

## 1. Warehouse Performance

- Whse_J handles the highest total demand across all years
- Whse_S has the lowest demand volume but highest avg order size
- All 4 warehouses show consistent growth from 2011 to 2016
- Recommendation: Expand Whse_J capacity and redistribute load to Whse_A

---

## 2. Product Category Insights

- Category_019 is the top selling category with highest total demand
- Top 5 categories account for over 40% of total demand
- Category_006 and Category_007 show fastest year-over-year growth
- Recommendation: Prioritize stock replenishment for top 10 categories

---

## 3. Demand Seasonality

- Q3 (July to September) consistently shows peak demand every year
- January and February have the lowest demand across all categories
- Weekend orders are significantly lower than weekday orders
- Recommendation: Increase inventory buffer by 20% before Q3 each year

---

## 4. Product Segmentation (K-Means)

- High Volume Regular: 28% of products — core inventory items
- Medium Volume Stable: 31% of products — steady demand predictable
- Low Volume Sporadic: 25% of products — irregular demand patterns
- High Demand Volatile: 16% of products — needs safety stock planning
- Recommendation: Apply ABC analysis aligned with these 4 segments

---

## 5. Demand Forecasting

- Moving Average 3-month model captures short-term trends effectively
- Year-over-year demand grew consistently until 2016 then plateaued
- Category level forecasting is more accurate than product level
- Recommendation: Use 6-month rolling forecast for inventory planning

---

## 6. ML Model Insights

- RandomForest R2 score of 0.68 shows meaningful predictive power
- Year and Product_Category are the most important features
- Warehouse location has moderate impact on demand prediction
- Recommendation: Retrain model quarterly with fresh data

---

## 7. Key Action Items

- Expand Whse_J capacity — highest demand warehouse
- Build safety stock for High Demand Volatile segment
- Plan Q3 inventory 6-8 weeks in advance
- Focus supplier negotiations on top 10 categories
- Implement automated reorder points for top 50 products
- Review slow-moving products in Low Volume Sporadic segment
