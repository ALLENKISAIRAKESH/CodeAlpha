# Exploratory Data Analysis on Superstore Sales Dataset

## Overview
This project performs a comprehensive Exploratory Data Analysis (EDA) on a retail sales dataset to uncover trends, customer behavior, sales performance, and business insights through statistical analysis and visualization.

## Features
- **Data Preprocessing & Cleaning**: Automatically parses dates, verifies data type structures, and handles missing/null values.
- **Outlier Diagnostics**: Employs the IQR (Interquartile Range) method accompanied by boxplots to detect transaction anomalies.
- **Business Question Breakdown**: Evaluates 12 specific business queries including geographical performance, category profitability, monthly trend seasonality, shipping mode popularity, and discount-profit correlations.
- **Key Insights Summary**: Generates a runtime console summary and writes final insights directly to `insights.txt`.

## Technologies Used
- **Python 3.7+**
- **Pandas** & **NumPy** (data wrangling and processing)
- **Matplotlib** & **Seaborn** (data visualization)

## Dataset
This project runs on a synthetically generated, highly realistic retail superstore dataset mapping transaction rows over a 4-year span (2020-2023). Variables include order dates, regions, segments, product categories, quantities, sales, discounts, and profits.

## Project Structure
```
exploratory_data_analysis/
├── data/
│   └── superstore.csv            # Cleaned superstore dataset
├── visuals/                      # Auto-generated visualization plots
│   ├── outlier_boxplots.png
│   ├── sales_by_region.png
│   ├── profit_by_category.png
│   ├── segment_wise_sales.png
│   ├── top_10_products.png
│   ├── monthly_sales_trend.png
│   ├── profit_vs_discount.png
│   ├── shipping_mode_analysis.png
│   ├── top_states_sales.png
│   ├── correlation_heatmap.png
│   ├── sales_distribution.png
│   └── sub_category_profit.png
├── eda_superstore.py             # Main execution script
├── insights.txt                  # Final exported insights summary
└── requirements.txt              # Script dependencies
```

## Installation
1. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the analysis pipeline:
   ```bash
   python eda_superstore.py
   ```

## Results
- **Regional Sales Leader**: The West region dominates total sales ($10,985,855).
- **Category Profitability**: The Technology category drives the highest profitability ($8,594,091).
- **Segment Contribution**: The Consumer segment represents the largest revenue driver (34.8%).
- **Discount Interaction**: Discount levels exhibit a negative correlation with profits (-0.084), indicating discount optimization is key to margin health.

## Future Improvements
- Integrate interactive web dashboards using Streamlit.
- Build predictive forecasting models for seasonal sales trends.

## License
MIT License
