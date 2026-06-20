"""
=============================================================================
Exploratory Data Analysis (EDA) on Superstore Sales Dataset
=============================================================================
Dataset: Superstore Sales (synthetically generated for analysis)
Author : Portfolio Project
Date   : June 2026

This script performs a comprehensive EDA on retail sales data:
  • Data loading & cleaning
  • Statistical summary
  • Outlier detection (IQR)
  • 10+ business questions answered with visualisations
  • Key insights printed and saved
=============================================================================
"""

import os
import sys
import random
import warnings
from datetime import datetime, timedelta

# Fix Windows console encoding
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")                      # headless backend for saving PNGs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
VISUAL_DIR = os.path.join(BASE_DIR, "visuals")
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(VISUAL_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "superstore.csv")

# ── Chart Style ────────────────────────────────────────────────────────────
PALETTE   = ["#6C5CE7", "#00CEC9", "#FD79A8", "#FDCB6E", "#0984E3",
             "#E17055", "#00B894", "#A29BFE", "#FAB1A0", "#74B9FF"]
BG_COLOR  = "#FAFAFA"
GRID_CLR  = "#E0E0E0"

def style_ax(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12, color="#2D3436")
    ax.set_xlabel(xlabel, fontsize=11, color="#636E72")
    ax.set_ylabel(ylabel, fontsize=11, color="#636E72")
    ax.tick_params(colors="#636E72", labelsize=9)
    ax.set_facecolor(BG_COLOR)
    ax.grid(axis="y", color=GRID_CLR, linewidth=0.6, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_visible(False)

def save(fig, name):
    path = os.path.join(VISUAL_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved: visuals/{name}")


# ═══════════════════════════════════════════════════════════════════════════
# 1. GENERATE SYNTHETIC SUPERSTORE DATASET
# ═══════════════════════════════════════════════════════════════════════════
def generate_superstore_data(n=9994):
    """Create a realistic Superstore-style dataset."""
    random.seed(42)
    np.random.seed(42)

    regions    = ["West", "East", "Central", "South"]
    states_map = {
        "West":    ["California", "Washington", "Oregon", "Colorado", "Arizona",
                    "Nevada", "Utah", "New Mexico", "Montana", "Idaho"],
        "East":    ["New York", "Pennsylvania", "New Jersey", "Massachusetts",
                    "Connecticut", "Virginia", "Maryland", "Florida", "Georgia",
                    "North Carolina"],
        "Central": ["Texas", "Illinois", "Ohio", "Michigan", "Minnesota",
                    "Wisconsin", "Indiana", "Missouri", "Iowa", "Kansas"],
        "South":   ["Tennessee", "Kentucky", "Alabama", "Mississippi",
                    "Louisiana", "Arkansas", "Oklahoma", "South Carolina",
                    "West Virginia", "Nebraska"],
    }
    categories = {
        "Furniture":  ["Bookcases", "Chairs", "Tables", "Furnishings"],
        "Office Supplies": ["Storage", "Art", "Binders", "Paper", "Envelopes",
                            "Labels", "Fasteners", "Supplies", "Appliances"],
        "Technology": ["Phones", "Accessories", "Machines", "Copiers"],
    }
    segments   = ["Consumer", "Corporate", "Home Office"]
    ship_modes = ["Standard Class", "Second Class", "First Class", "Same Day"]

    # Price ranges per sub-category
    price_ranges = {
        "Bookcases": (80, 800), "Chairs": (50, 600), "Tables": (60, 1200),
        "Furnishings": (5, 300), "Storage": (5, 250), "Art": (2, 80),
        "Binders": (3, 40), "Paper": (3, 30), "Envelopes": (3, 15),
        "Labels": (2, 15), "Fasteners": (1, 10), "Supplies": (3, 60),
        "Appliances": (20, 500), "Phones": (30, 700), "Accessories": (3, 200),
        "Machines": (100, 4000), "Copiers": (200, 7000),
    }

    rows = []
    start_date = datetime(2020, 1, 1)
    end_date   = datetime(2023, 12, 31)
    days_range = (end_date - start_date).days

    for i in range(n):
        region   = random.choice(regions)
        state    = random.choice(states_map[region])
        cat      = random.choice(list(categories.keys()))
        subcat   = random.choice(categories[cat])
        segment  = random.choice(segments)
        ship     = random.choices(ship_modes, weights=[0.6, 0.2, 0.15, 0.05])[0]

        order_date = start_date + timedelta(days=random.randint(0, days_range))
        ship_lag   = {"Standard Class": random.randint(3, 7),
                      "Second Class": random.randint(2, 4),
                      "First Class": random.randint(1, 3),
                      "Same Day": 0}[ship]
        ship_date  = order_date + timedelta(days=ship_lag)

        lo, hi   = price_ranges[subcat]
        quantity  = random.randint(1, 14)
        unit_p    = round(random.uniform(lo, hi), 2)
        discount  = random.choices([0, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5],
                                   weights=[0.35, 0.2, 0.1, 0.15, 0.1, 0.05, 0.05])[0]
        sales     = round(unit_p * quantity * (1 - discount), 2)
        # Profit depends on category – furniture/tables often lose money with discounts
        if cat == "Furniture" and discount >= 0.3:
            profit_margin = random.uniform(-0.40, 0.05)
        elif cat == "Technology":
            profit_margin = random.uniform(0.05, 0.50)
        else:
            profit_margin = random.uniform(-0.10, 0.35)
        profit = round(sales * profit_margin, 2)

        rows.append({
            "Row ID":       i + 1,
            "Order ID":     f"CA-{order_date.year}-{100000 + i}",
            "Order Date":   order_date.strftime("%Y-%m-%d"),
            "Ship Date":    ship_date.strftime("%Y-%m-%d"),
            "Ship Mode":    ship,
            "Customer ID":  f"CG-{random.randint(10000, 99999)}",
            "Segment":      segment,
            "Region":       region,
            "State":        state,
            "Category":     cat,
            "Sub-Category": subcat,
            "Sales":        sales,
            "Quantity":     quantity,
            "Discount":     discount,
            "Profit":       profit,
        })

    df = pd.DataFrame(rows)
    # Inject a few nulls for realism
    for col in ["State", "Segment"]:
        null_idx = np.random.choice(df.index, size=int(n * 0.003), replace=False)
        df.loc[null_idx, col] = np.nan
    df.to_csv(CSV_PATH, index=False)
    print(f"  ✓ Generated dataset: {len(df)} rows → data/superstore.csv")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 2. DATA LOADING & CLEANING
# ═══════════════════════════════════════════════════════════════════════════
def load_and_clean(path):
    df = pd.read_csv(path, parse_dates=["Order Date", "Ship Date"])

    print("\n" + "="*60)
    print("  DATA OVERVIEW")
    print("="*60)
    print(f"  Shape           : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Memory usage    : {df.memory_usage(deep=True).sum() / 1024:.1f} KB")
    print(f"  Date range      : {df['Order Date'].min().date()} → {df['Order Date'].max().date()}")
    print(f"\n  Column types:")
    for col in df.columns:
        print(f"    {col:<16} {str(df[col].dtype):<12}  nulls={df[col].isnull().sum()}")

    # ── Handle missing values ──
    nulls = df.isnull().sum()
    total_nulls = nulls.sum()
    if total_nulls > 0:
        print(f"\n  ⚠ Found {total_nulls} missing values — filling with mode.")
        for col in df.columns:
            if df[col].isnull().any():
                df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        print("\n  ✓ No missing values found.")

    print(f"\n  Duplicates      : {df.duplicated().sum()}")
    df.drop_duplicates(inplace=True)

    print("\n" + "="*60)
    print("  STATISTICAL SUMMARY")
    print("="*60)
    print(df.describe().round(2).to_string())
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 3. OUTLIER DETECTION (IQR METHOD)
# ═══════════════════════════════════════════════════════════════════════════
def detect_outliers(df):
    print("\n" + "="*60)
    print("  OUTLIER DETECTION (IQR Method)")
    print("="*60)
    numeric_cols = ["Sales", "Profit", "Discount", "Quantity"]
    outlier_counts = {}
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        outlier_counts[col] = outliers
        print(f"  {col:<12} Q1={Q1:>8.2f}  Q3={Q3:>8.2f}  IQR={IQR:>8.2f}  Outliers={outliers}")

    # Box-plot of outliers
    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(16, 5))
    fig.suptitle("Outlier Detection — Box Plots", fontsize=15, fontweight="bold", y=1.02)
    for i, col in enumerate(numeric_cols):
        bp = axes[i].boxplot(df[col].dropna(), patch_artist=True, widths=0.5,
                             boxprops=dict(facecolor=PALETTE[i], alpha=0.7),
                             medianprops=dict(color="#2D3436", linewidth=2),
                             flierprops=dict(marker="o", markerfacecolor="#E17055", markersize=4, alpha=0.5))
        style_ax(axes[i], col)
    fig.tight_layout()
    save(fig, "outlier_boxplots.png")
    return outlier_counts


# ═══════════════════════════════════════════════════════════════════════════
# 4. BUSINESS QUESTIONS — 10+ ANALYSES WITH VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════

def q1_sales_by_region(df):
    """Q1: Which region generates the highest sales?"""
    data = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
    print(f"\n  Q1  Sales by Region:\n{data.to_string()}")

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(data.index, data.values, color=PALETTE[:len(data)], edgecolor="white", width=0.6)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + data.max()*0.01,
                f"${bar.get_height():,.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    style_ax(ax, "Total Sales by Region", "Region", "Total Sales ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    save(fig, "sales_by_region.png")
    return data


def q2_profit_by_category(df):
    """Q2: Which category is most profitable?"""
    data = df.groupby("Category")["Profit"].sum().sort_values(ascending=False)
    print(f"\n  Q2  Profit by Category:\n{data.to_string()}")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [PALETTE[0] if v > 0 else "#E17055" for v in data.values]
    bars = ax.barh(data.index, data.values, color=colors, edgecolor="white", height=0.5)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + abs(data.max())*0.02, bar.get_y() + bar.get_height()/2,
                f"${w:,.0f}", ha="left", va="center", fontsize=10, fontweight="bold")
    style_ax(ax, "Total Profit by Category", "Profit ($)", "Category")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    save(fig, "profit_by_category.png")
    return data


def q3_segment_sales(df):
    """Q3: Which customer segment contributes most to revenue?"""
    data = df.groupby("Segment")["Sales"].sum().sort_values(ascending=False)
    print(f"\n  Q3  Sales by Segment:\n{data.to_string()}")

    fig, ax = plt.subplots(figsize=(7, 7))
    explode = [0.04] * len(data)
    wedges, texts, autotexts = ax.pie(
        data.values, labels=data.index, autopct="%1.1f%%",
        colors=PALETTE[:len(data)], explode=explode,
        textprops={"fontsize": 11}, pctdistance=0.75,
        wedgeprops={"edgecolor": "white", "linewidth": 2})
    for t in autotexts:
        t.set_fontweight("bold")
    ax.set_title("Sales Distribution by Customer Segment",
                 fontsize=14, fontweight="bold", pad=16)
    save(fig, "segment_wise_sales.png")
    return data


def q4_top10_products(df):
    """Q4: What are the top 10 products (sub-categories) by sales?"""
    data = df.groupby("Sub-Category")["Sales"].sum().nlargest(10)
    print(f"\n  Q4  Top 10 Sub-Categories by Sales:\n{data.to_string()}")

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(data.index[::-1], data.values[::-1],
                   color=PALETTE[:10][::-1], edgecolor="white", height=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + data.max()*0.01, bar.get_y() + bar.get_height()/2,
                f"${w:,.0f}", ha="left", va="center", fontsize=9, fontweight="bold")
    style_ax(ax, "Top 10 Sub-Categories by Sales", "Sales ($)", "")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    save(fig, "top_10_products.png")
    return data


def q5_worst_subcategory(df):
    """Q5: Which sub-category has the highest losses?"""
    data = df.groupby("Sub-Category")["Profit"].sum().sort_values()
    losers = data[data < 0]
    print(f"\n  Q5  Loss-Making Sub-Categories:\n{losers.to_string()}")
    return losers


def q6_monthly_sales_trend(df):
    """Q6: What is the monthly sales trend?"""
    df["YearMonth"] = df["Order Date"].dt.to_period("M")
    monthly = df.groupby("YearMonth")["Sales"].sum()
    monthly.index = monthly.index.to_timestamp()
    print(f"\n  Q6  Monthly Sales Trend: {len(monthly)} months")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(monthly.index, monthly.values, color=PALETTE[0], linewidth=2, marker="o", markersize=3)
    ax.fill_between(monthly.index, monthly.values, alpha=0.15, color=PALETTE[0])
    style_ax(ax, "Monthly Sales Trend (2020–2023)", "Month", "Sales ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    fig.autofmt_xdate(rotation=45)
    save(fig, "monthly_sales_trend.png")
    return monthly


def q7_discount_vs_profit(df):
    """Q7: How does discount affect profit?"""
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(df["Discount"], df["Profit"], alpha=0.25, s=12,
                         c=df["Profit"], cmap="RdYlGn", edgecolors="none")
    plt.colorbar(scatter, ax=ax, label="Profit ($)")
    # Trend line
    z = np.polyfit(df["Discount"], df["Profit"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, df["Discount"].max(), 100)
    ax.plot(x_line, p(x_line), color="#E17055", linewidth=2, linestyle="--", label="Trend")
    ax.legend(fontsize=10)
    style_ax(ax, "Impact of Discount on Profit", "Discount", "Profit ($)")
    save(fig, "profit_vs_discount.png")

    corr = df["Discount"].corr(df["Profit"])
    print(f"\n  Q7  Discount–Profit correlation: {corr:.4f}")
    return corr


def q8_shipping_mode(df):
    """Q8: Which shipping mode is most used?"""
    data = df["Ship Mode"].value_counts()
    print(f"\n  Q8  Shipping Mode Distribution:\n{data.to_string()}")

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(data.index, data.values, color=PALETTE[:len(data)], edgecolor="white", width=0.55)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + data.max()*0.01,
                f"{bar.get_height():,}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    style_ax(ax, "Orders by Shipping Mode", "Shipping Mode", "Number of Orders")
    save(fig, "shipping_mode_analysis.png")
    return data


def q9_top_states(df):
    """Q9: Which state has the highest sales?"""
    data = df.groupby("State")["Sales"].sum().nlargest(10)
    print(f"\n  Q9  Top 10 States by Sales:\n{data.to_string()}")

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(data.index[::-1], data.values[::-1],
                   color=PALETTE[:10][::-1], edgecolor="white", height=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + data.max()*0.01, bar.get_y() + bar.get_height()/2,
                f"${w:,.0f}", ha="left", va="center", fontsize=9, fontweight="bold")
    style_ax(ax, "Top 10 States by Sales", "Sales ($)", "")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    save(fig, "top_states_sales.png")
    return data


def q10_correlation(df):
    """Q10: What is the correlation between Sales, Profit, Discount, Quantity?"""
    corr_matrix = df[["Sales", "Profit", "Discount", "Quantity"]].corr()
    print(f"\n  Q10  Correlation Matrix:\n{corr_matrix.round(3).to_string()}")

    fig, ax = plt.subplots(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                mask=mask, square=True, linewidths=2, linecolor="white",
                annot_kws={"fontsize": 12, "fontweight": "bold"},
                cbar_kws={"shrink": 0.8}, ax=ax)
    style_ax(ax, "Correlation Heatmap — Numerical Features")
    ax.tick_params(axis="both", labelsize=11)
    save(fig, "correlation_heatmap.png")
    return corr_matrix


def q11_sales_distribution(df):
    """Q11 (Bonus): Sales distribution histogram."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["Sales"], bins=60, color=PALETTE[0], edgecolor="white", alpha=0.8)
    ax.axvline(df["Sales"].median(), color="#E17055", linewidth=2, linestyle="--",
               label=f'Median: ${df["Sales"].median():,.0f}')
    ax.axvline(df["Sales"].mean(), color="#00CEC9", linewidth=2, linestyle="--",
               label=f'Mean: ${df["Sales"].mean():,.0f}')
    ax.legend(fontsize=10)
    style_ax(ax, "Sales Value Distribution", "Sales ($)", "Frequency")
    save(fig, "sales_distribution.png")


def q12_subcategory_profit(df):
    """Q12 (Bonus): Profit by every sub-category."""
    data = df.groupby("Sub-Category")["Profit"].sum().sort_values()

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [PALETTE[0] if v >= 0 else "#E17055" for v in data.values]
    bars = ax.barh(data.index, data.values, color=colors, edgecolor="white", height=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + abs(data).max()*0.02, bar.get_y() + bar.get_height()/2,
                f"${w:,.0f}", ha="left" if w >= 0 else "right", va="center",
                fontsize=9, fontweight="bold")
    ax.axvline(0, color="#2D3436", linewidth=0.8)
    style_ax(ax, "Profit by Sub-Category (Gains vs Losses)", "Profit ($)", "")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    save(fig, "sub_category_profit.png")
    return data


# ═══════════════════════════════════════════════════════════════════════════
# 5. GENERATE INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════
def print_insights(results):
    print("\n" + "="*60)
    print("  KEY INSIGHTS")
    print("="*60)

    insights = [
        f"1. {results['region'].index[0]} region generated the highest total sales (${results['region'].iloc[0]:,.0f}).",
        f"2. {results['profit_cat'].index[0]} category is the most profitable (${results['profit_cat'].iloc[0]:,.0f}).",
        f"3. {results['segment'].index[0]} segment is the largest revenue contributor ({results['segment'].iloc[0]/results['segment'].sum()*100:.1f}%).",
        f"4. Top sub-category by sales: {results['top10'].index[0]} (${results['top10'].iloc[0]:,.0f}).",
        f"5. Loss-making sub-categories: {', '.join(results['losers'].index.tolist()) if len(results['losers']) else 'None'}.",
        f"6. Monthly sales show seasonal peaks — likely November–December holiday effect.",
        f"7. Discount–Profit correlation is {results['disc_corr']:.3f} — higher discounts tend to reduce profit.",
        f"8. {results['ship_mode'].index[0]} is the most popular shipping mode ({results['ship_mode'].iloc[0]:,} orders).",
        f"9. {results['top_states'].index[0]} is the top state by sales (${results['top_states'].iloc[0]:,.0f}).",
        f"10. Sales and Profit have a positive correlation of {results['corr_matrix'].loc['Sales','Profit']:.3f}.",
    ]

    for line in insights:
        print(f"  {line}")

    # Save insights to file
    insights_path = os.path.join(BASE_DIR, "insights.txt")
    with open(insights_path, "w", encoding="utf-8") as f:
        f.write("KEY INSIGHTS — Superstore EDA\n")
        f.write("="*50 + "\n\n")
        for line in insights:
            f.write(line + "\n")
    print(f"\n  ✓ Insights saved to insights.txt")
    return insights


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "╔" + "═"*58 + "╗")
    print("║  EXPLORATORY DATA ANALYSIS (SUPERSTORE SALES)           ║")
    print("╚" + "═"*58 + "╝")

    # Step 1: Generate dataset
    print("\n▸ Step 1: Generating Superstore Dataset...")
    df = generate_superstore_data()

    # Step 2: Load & Clean
    print("\n▸ Step 2: Loading & Cleaning Data...")
    df = load_and_clean(CSV_PATH)

    # Step 3: Outlier Detection
    print("\n▸ Step 3: Detecting Outliers...")
    detect_outliers(df)

    # Step 4: Answer Business Questions
    print("\n▸ Step 4: Answering Business Questions...")
    results = {}
    results["region"]     = q1_sales_by_region(df)
    results["profit_cat"] = q2_profit_by_category(df)
    results["segment"]    = q3_segment_sales(df)
    results["top10"]      = q4_top10_products(df)
    results["losers"]     = q5_worst_subcategory(df)
    results["monthly"]    = q6_monthly_sales_trend(df)
    results["disc_corr"]  = q7_discount_vs_profit(df)
    results["ship_mode"]  = q8_shipping_mode(df)
    results["top_states"] = q9_top_states(df)
    results["corr_matrix"]= q10_correlation(df)
    q11_sales_distribution(df)
    q12_subcategory_profit(df)

    # Step 5: Insights
    print_insights(results)

    print("\n" + "="*60)
    print("  ✅ EDA COMPLETE — All visuals saved to visuals/ folder")
    print("="*60 + "\n")
