# Interactive Sales Data Visualization Dashboard

## Overview
This project converts raw retail sales records into a suite of professional, publication-quality visualizations. It provides a visual gallery tracking product performance, regional profit-to-revenue comparison, sales distributions, customer segment breakdown, and cumulative growth trends.

## Features
Generates 11 professional visual assets:
- **Sales by Sub-Category**: Vertical bar chart grouped by product category.
- **Sales vs Profit by Region**: Side-by-side grouped bar comparison.
- **Monthly Sales & Profit Trend**: Multi-axis line plot charting 4-year trends.
- **Correlation Heatmap**: Lower-triangular correlation matrix.
- **Distribution Analysis**: Multi-variable distribution histograms with mean and median markers.
- **Customer Segment Share**: Segment donut chart layout.
- **Profit vs Sales Scatter**: Scatter plot map colored by discount levels.
- **Sales Distribution by Category**: Box plots highlighting spread and outlier density.
- **Cumulative Sales by Category**: Area stack mapping long-term sales trajectories.
- **Multi-Feature Pair Plot**: Multi-variable pair plot hue-colored by category.
- **Dashboard Overview**: A 2x2 multi-panel layout combining main business metrics in one visual dashboard.

## Technologies Used
- **Python 3.7+**
- **Pandas** & **NumPy** (data aggregation)
- **Matplotlib** & **Seaborn** (rendering and style customization)

## Dataset
Uses the superstore sales dataset shared with the EDA project to create a unified data visualization portfolio.

## Project Structure
```
sales_visualization_dashboard/
├── data/
│   └── superstore.csv            # Shared superstore dataset
├── visuals/                      # Generated visualization PNG files
│   ├── bar_chart_sales.png
│   ├── grouped_bar_region.png
│   ├── line_chart_trends.png
│   ├── heatmap_correlation.png
│   ├── distribution_plots.png
│   ├── pie_chart_segments.png
│   ├── scatter_profit_sales.png
│   ├── box_plot_categories.png
│   ├── area_chart_cumulative.png
│   ├── pair_plot_features.png
│   └── dashboard_overview.png    # 2x2 dashboard layout
├── data_visualization.py         # Main rendering script
└── requirements.txt              # Required packages
```

## Installation
1. Install project dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate the visual portfolio:
   ```bash
   python data_visualization.py
   ```

## Future Improvements
- Migration of static charts into dynamic Plotly charts.
- Implementation of a live Dash or Streamlit web dashboard.

## License
MIT License
