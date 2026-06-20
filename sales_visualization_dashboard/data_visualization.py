"""
=============================================================================
Interactive Sales Data Visualization Dashboard
=============================================================================
Dataset: Superstore Sales (shared with EDA task)
Author : Portfolio Project
Date   : June 2026

Creates a portfolio of 10 professional-quality visualisations:
  1.  Grouped bar     — Sales by Category & Sub-Category
  2.  Grouped bar     — Sales vs Profit by Region
  3.  Line chart      — Monthly Sales Trend across years
  4.  Heatmap         — Correlation matrix
  5.  Distribution    — Sales, Profit, Discount histograms
  6.  Pie / Donut     — Segment distribution
  7.  Scatter          — Profit vs Sales with regression
  8.  Box plot        — Sales by Category
  9.  Stacked area    — Cumulative sales by category
  10. Pair plot       — Multi-feature relationships
=============================================================================
"""

import os, sys, warnings, shutil
from datetime import datetime, timedelta
import random

# Fix Windows console encoding
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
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

# If the EDA project already generated the dataset, copy it; else generate
EDA_CSV = os.path.join(BASE_DIR, "..", "CodeAlpha_EDA", "data", "superstore.csv")
if os.path.exists(EDA_CSV) and not os.path.exists(CSV_PATH):
    shutil.copy2(EDA_CSV, CSV_PATH)
    print("  ✓ Copied dataset from EDA project")

# ── Colour palette & style constants ──────────────────────────────────────
COLORS = {
    "primary":    "#6C5CE7",
    "secondary":  "#00CEC9",
    "accent":     "#FD79A8",
    "warning":    "#FDCB6E",
    "info":       "#0984E3",
    "danger":     "#E17055",
    "success":    "#00B894",
    "muted":      "#A29BFE",
    "light":      "#FAB1A0",
    "highlight":  "#74B9FF",
}
PALETTE = list(COLORS.values())
sns.set_palette(PALETTE)

def save(fig, name):
    path = os.path.join(VISUAL_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved: visuals/{name}")


def style_ax(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color="#2D3436")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11, color="#636E72")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11, color="#636E72")
    ax.tick_params(colors="#636E72", labelsize=9)
    ax.set_facecolor("#FAFAFA")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color="#E0E0E0", linewidth=0.5, alpha=0.7)


# ═══════════════════════════════════════════════════════════════════════════
# GENERATE DATA (if not already present from the EDA project)
# ═══════════════════════════════════════════════════════════════════════════
def generate_data(n=9994):
    random.seed(42); np.random.seed(42)
    regions = ["West","East","Central","South"]
    states_map = {
        "West":["California","Washington","Oregon","Colorado","Arizona"],
        "East":["New York","Pennsylvania","New Jersey","Massachusetts","Florida"],
        "Central":["Texas","Illinois","Ohio","Michigan","Minnesota"],
        "South":["Tennessee","Kentucky","Alabama","Louisiana","Oklahoma"],
    }
    categories = {
        "Furniture":["Bookcases","Chairs","Tables","Furnishings"],
        "Office Supplies":["Storage","Art","Binders","Paper","Envelopes","Labels","Fasteners","Supplies","Appliances"],
        "Technology":["Phones","Accessories","Machines","Copiers"],
    }
    segments = ["Consumer","Corporate","Home Office"]
    ship_modes = ["Standard Class","Second Class","First Class","Same Day"]
    price_ranges = {
        "Bookcases":(80,800),"Chairs":(50,600),"Tables":(60,1200),"Furnishings":(5,300),
        "Storage":(5,250),"Art":(2,80),"Binders":(3,40),"Paper":(3,30),"Envelopes":(3,15),
        "Labels":(2,15),"Fasteners":(1,10),"Supplies":(3,60),"Appliances":(20,500),
        "Phones":(30,700),"Accessories":(3,200),"Machines":(100,4000),"Copiers":(200,7000),
    }
    start = datetime(2020,1,1); dr = (datetime(2023,12,31)-start).days
    rows = []
    for i in range(n):
        region = random.choice(regions); state = random.choice(states_map[region])
        cat = random.choice(list(categories.keys())); subcat = random.choice(categories[cat])
        segment = random.choice(segments); ship = random.choices(ship_modes, weights=[.6,.2,.15,.05])[0]
        od = start + timedelta(days=random.randint(0,dr))
        sl = {"Standard Class":random.randint(3,7),"Second Class":random.randint(2,4),
              "First Class":random.randint(1,3),"Same Day":0}[ship]
        sd = od + timedelta(days=sl)
        lo,hi = price_ranges[subcat]; qty = random.randint(1,14)
        up = round(random.uniform(lo,hi),2)
        disc = random.choices([0,.1,.15,.2,.3,.4,.5], weights=[.35,.2,.1,.15,.1,.05,.05])[0]
        sales = round(up*qty*(1-disc),2)
        if cat=="Furniture" and disc>=.3: pm=random.uniform(-.4,.05)
        elif cat=="Technology": pm=random.uniform(.05,.5)
        else: pm=random.uniform(-.1,.35)
        profit = round(sales*pm,2)
        rows.append({"Order Date":od.strftime("%Y-%m-%d"),"Ship Date":sd.strftime("%Y-%m-%d"),
                      "Ship Mode":ship,"Segment":segment,"Region":region,"State":state,
                      "Category":cat,"Sub-Category":subcat,"Sales":sales,"Quantity":qty,
                      "Discount":disc,"Profit":profit})
    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print(f"  ✓ Generated dataset: {len(df)} rows")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════
def load_data():
    if not os.path.exists(CSV_PATH):
        return generate_data()
    df = pd.read_csv(CSV_PATH, parse_dates=["Order Date", "Ship Date"])
    print(f"  ✓ Loaded dataset: {len(df)} rows × {len(df.columns)} cols")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# VISUALISATIONS  (10 professional charts)
# ═══════════════════════════════════════════════════════════════════════════

# ── 1. Grouped Bar: Sales by Category & Sub-Category ─────────────────────
def viz01_category_subcategory_sales(df):
    data = df.groupby(["Category", "Sub-Category"])["Sales"].sum().reset_index()
    data = data.sort_values("Sales", ascending=False)

    fig, ax = plt.subplots(figsize=(14, 6))
    cats = data["Category"].unique()
    cat_colors = {c: PALETTE[i] for i, c in enumerate(cats)}
    colors = [cat_colors[c] for c in data["Category"]]

    bars = ax.bar(range(len(data)), data["Sales"], color=colors, edgecolor="white", width=0.7)
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(data["Sub-Category"], rotation=45, ha="right", fontsize=9)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=cat_colors[c], label=c) for c in cats]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=10, framealpha=0.9)

    style_ax(ax, "Sales by Sub-Category (Grouped by Category)", "", "Sales ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    save(fig, "bar_chart_sales.png")


# ── 2. Grouped Bar: Sales vs Profit by Region ────────────────────────────
def viz02_sales_profit_region(df):
    data = df.groupby("Region")[["Sales", "Profit"]].sum()
    x = np.arange(len(data))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - w/2, data["Sales"],  w, label="Sales",  color=PALETTE[0], edgecolor="white")
    ax.bar(x + w/2, data["Profit"], w, label="Profit", color=PALETTE[1], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(data.index, fontsize=11)
    ax.legend(fontsize=11, framealpha=0.9)
    style_ax(ax, "Sales vs Profit by Region", "Region", "Amount ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    save(fig, "grouped_bar_region.png")


# ── 3. Line Chart: Monthly Sales Trend ───────────────────────────────────
def viz03_monthly_trend(df):
    df["YearMonth"] = df["Order Date"].dt.to_period("M")
    monthly = df.groupby("YearMonth")[["Sales", "Profit"]].sum()
    monthly.index = monthly.index.to_timestamp()

    fig, ax = plt.subplots(figsize=(15, 5))
    ax.plot(monthly.index, monthly["Sales"],  color=PALETTE[0], linewidth=2.2,
            marker="o", markersize=3, label="Sales")
    ax.plot(monthly.index, monthly["Profit"], color=PALETTE[1], linewidth=2.2,
            marker="s", markersize=3, label="Profit")
    ax.fill_between(monthly.index, monthly["Sales"],  alpha=0.08, color=PALETTE[0])
    ax.fill_between(monthly.index, monthly["Profit"], alpha=0.08, color=PALETTE[1])
    ax.legend(fontsize=11, framealpha=0.9)
    style_ax(ax, "Monthly Sales & Profit Trend (2020–2023)", "Month", "Amount ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    fig.autofmt_xdate(rotation=35)
    save(fig, "line_chart_trends.png")


# ── 4. Heatmap: Correlation Matrix ───────────────────────────────────────
def viz04_correlation_heatmap(df):
    num_cols = ["Sales", "Profit", "Discount", "Quantity"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=cmap, center=0, mask=mask,
                square=True, linewidths=3, linecolor="white",
                annot_kws={"fontsize": 13, "fontweight": "bold"},
                cbar_kws={"shrink": 0.75, "label": "Correlation"}, ax=ax)
    style_ax(ax, "Correlation Matrix — Key Numerical Features")
    ax.tick_params(labelsize=11)
    save(fig, "heatmap_correlation.png")


# ── 5. Distribution Plots: Sales, Profit, Discount ──────────────────────
def viz05_distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    cols  = ["Sales", "Profit", "Discount"]
    colors_d = [PALETTE[0], PALETTE[1], PALETTE[2]]

    for i, col in enumerate(cols):
        axes[i].hist(df[col], bins=50, color=colors_d[i], edgecolor="white", alpha=0.85)
        mean_v = df[col].mean()
        med_v  = df[col].median()
        axes[i].axvline(mean_v, color="#2D3436", linewidth=1.5, linestyle="--",
                        label=f"Mean: {mean_v:.1f}")
        axes[i].axvline(med_v, color="#E17055", linewidth=1.5, linestyle="-.",
                        label=f"Median: {med_v:.1f}")
        axes[i].legend(fontsize=9, framealpha=0.9)
        style_ax(axes[i], f"{col} Distribution", col, "Frequency")

    fig.suptitle("Distribution Analysis", fontsize=16, fontweight="bold", y=1.04)
    fig.tight_layout()
    save(fig, "distribution_plots.png")


# ── 6. Donut Chart: Segment Distribution ─────────────────────────────────
def viz06_segment_donut(df):
    data = df.groupby("Segment")["Sales"].sum().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    wedges, texts, autotexts = ax.pie(
        data.values, labels=data.index, autopct="%1.1f%%",
        colors=PALETTE[:len(data)], startangle=90, pctdistance=0.78,
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=3),
        textprops={"fontsize": 12})
    for t in autotexts:
        t.set_fontweight("bold")
        t.set_fontsize(11)
    # Centre label
    ax.text(0, 0, "Segments", ha="center", va="center",
            fontsize=14, fontweight="bold", color="#636E72")
    ax.set_title("Customer Segment — Sales Share", fontsize=14, fontweight="bold", pad=16)
    save(fig, "pie_chart_segments.png")


# ── 7. Scatter: Profit vs Sales ──────────────────────────────────────────
def viz07_scatter_profit_sales(df):
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(df["Sales"], df["Profit"], alpha=0.3, s=15,
                         c=df["Discount"], cmap="YlOrRd", edgecolors="none")
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("Discount", fontsize=11)

    # Regression line
    z = np.polyfit(df["Sales"], df["Profit"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, df["Sales"].max(), 200)
    ax.plot(x_line, p(x_line), color=PALETTE[0], linewidth=2.5, linestyle="--",
            label=f"Trend (slope={z[0]:.3f})")
    ax.axhline(0, color="#636E72", linewidth=0.8, linestyle=":")
    ax.legend(fontsize=11, framealpha=0.9)
    style_ax(ax, "Profit vs Sales (coloured by Discount)", "Sales ($)", "Profit ($)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    save(fig, "scatter_profit_sales.png")


# ── 8. Box Plot: Sales by Category ───────────────────────────────────────
def viz08_boxplot_category(df):
    fig, ax = plt.subplots(figsize=(10, 6))
    cats = sorted(df["Category"].unique())
    data_list = [df[df["Category"]==c]["Sales"].values for c in cats]

    bp = ax.boxplot(data_list, labels=cats, patch_artist=True, widths=0.5,
                    medianprops=dict(color="#2D3436", linewidth=2),
                    flierprops=dict(marker="o", markerfacecolor="#E17055", markersize=4, alpha=0.4))
    for patch, color in zip(bp["boxes"], PALETTE[:len(cats)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    style_ax(ax, "Sales Distribution by Category", "Category", "Sales ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    save(fig, "box_plot_categories.png")


# ── 9. Stacked Area: Cumulative Sales by Category ────────────────────────
def viz09_stacked_area(df):
    df["YM"] = df["Order Date"].dt.to_period("M")
    pivot = df.groupby(["YM", "Category"])["Sales"].sum().unstack(fill_value=0)
    pivot.index = pivot.index.to_timestamp()
    pivot_cum = pivot.cumsum()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.stackplot(pivot_cum.index, [pivot_cum[c] for c in pivot_cum.columns],
                 labels=pivot_cum.columns, colors=PALETTE[:len(pivot_cum.columns)],
                 alpha=0.75, edgecolor="white", linewidth=0.5)
    ax.legend(loc="upper left", fontsize=11, framealpha=0.9)
    style_ax(ax, "Cumulative Sales by Category Over Time", "Month", "Cumulative Sales ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    fig.autofmt_xdate(rotation=35)
    save(fig, "area_chart_cumulative.png")


# ── 10. Pair Plot: Multi-feature ──────────────────────────────────────────
def viz10_pairplot(df):
    sample = df.sample(min(2000, len(df)), random_state=42)
    g = sns.pairplot(sample[["Sales", "Profit", "Discount", "Quantity", "Category"]],
                     hue="Category", palette=PALETTE[:3], diag_kind="kde",
                     plot_kws={"alpha": 0.4, "s": 15, "edgecolor": "none"},
                     diag_kws={"alpha": 0.6, "linewidth": 2})
    g.fig.suptitle("Multi-Feature Pair Plot (by Category)", fontsize=15,
                   fontweight="bold", y=1.02)
    save(g.fig, "pair_plot_features.png")


# ── BONUS: Dashboard Overview (2×2 grid) ─────────────────────────────────
def viz_dashboard(df):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Superstore Sales — Dashboard Overview",
                 fontsize=18, fontweight="bold", y=0.98, color="#2D3436")

    # (0,0) Sales by Region
    ax = axes[0][0]
    data = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
    ax.bar(data.index, data.values, color=PALETTE[:len(data)], edgecolor="white")
    style_ax(ax, "Sales by Region", "", "Sales ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # (0,1) Profit by Category
    ax = axes[0][1]
    data = df.groupby("Category")["Profit"].sum().sort_values(ascending=False)
    colors = [PALETTE[0] if v > 0 else "#E17055" for v in data.values]
    ax.barh(data.index, data.values, color=colors, edgecolor="white")
    style_ax(ax, "Profit by Category", "Profit ($)", "")

    # (1,0) Monthly trend
    ax = axes[1][0]
    df["YM2"] = df["Order Date"].dt.to_period("M")
    monthly = df.groupby("YM2")["Sales"].sum()
    monthly.index = monthly.index.to_timestamp()
    ax.plot(monthly.index, monthly.values, color=PALETTE[0], linewidth=1.5)
    ax.fill_between(monthly.index, monthly.values, alpha=0.1, color=PALETTE[0])
    style_ax(ax, "Monthly Sales Trend", "", "Sales ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    for label in ax.get_xticklabels():
        label.set_rotation(35)

    # (1,1) Segment donut
    ax = axes[1][1]
    seg = df.groupby("Segment")["Sales"].sum()
    ax.pie(seg.values, labels=seg.index, autopct="%1.1f%%",
           colors=PALETTE[:len(seg)], startangle=90,
           wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
           textprops={"fontsize": 10})
    ax.set_title("Segment Share", fontsize=14, fontweight="bold", pad=10)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, "dashboard_overview.png")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n╔" + "═"*58 + "╗")
    print("║  DATA VISUALIZATION PORTFOLIO                           ║")
    print("╚" + "═"*58 + "╝")

    df = load_data()

    print("\n▸ Generating 10 professional visualisations...\n")
    viz01_category_subcategory_sales(df)
    viz02_sales_profit_region(df)
    viz03_monthly_trend(df)
    viz04_correlation_heatmap(df)
    viz05_distributions(df)
    viz06_segment_donut(df)
    viz07_scatter_profit_sales(df)
    viz08_boxplot_category(df)
    viz09_stacked_area(df)
    viz10_pairplot(df)

    print("\n▸ Generating dashboard overview...\n")
    viz_dashboard(df)

    print("\n" + "="*60)
    print("  ✅ ALL 11 VISUALISATIONS SAVED → visuals/ folder")
    print("="*60 + "\n")
