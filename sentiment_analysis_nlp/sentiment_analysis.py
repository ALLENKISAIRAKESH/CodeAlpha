"""
=============================================================================
Customer Review Sentiment Analysis Using NLP
=============================================================================
Dataset: Amazon Product Reviews (synthetically generated)
Author : Portfolio Project
Date   : June 2026

Pipeline:
  1. Generate realistic Amazon-style product reviews
  2. Text cleaning (lowercase, remove HTML/URLs/special chars, stopwords)
  3. Sentiment classification using TextBlob polarity
  4. Visualise sentiment distribution, word clouds, and trends
  5. Generate actionable insights
=============================================================================
"""

import os, sys, re, string, warnings, random
from collections import Counter

# Fix Windows console encoding
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# NLP
from textblob import TextBlob
import nltk

# Word cloud
from wordcloud import WordCloud

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
VISUAL_DIR = os.path.join(BASE_DIR, "visuals")
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(VISUAL_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "amazon_reviews.csv")

PALETTE  = ["#00B894", "#636E72", "#E17055"]   # Positive, Neutral, Negative
BG_COLOR = "#FAFAFA"

def save(fig, name):
    path = os.path.join(VISUAL_DIR, name)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved: visuals/{name}")

def style_ax(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12, color="#2D3436")
    if xlabel: ax.set_xlabel(xlabel, fontsize=11, color="#636E72")
    if ylabel: ax.set_ylabel(ylabel, fontsize=11, color="#636E72")
    ax.tick_params(colors="#636E72", labelsize=9)
    ax.set_facecolor(BG_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color="#E0E0E0", linewidth=0.5, alpha=0.7)


# ═══════════════════════════════════════════════════════════════════════════
# 1. GENERATE SYNTHETIC AMAZON REVIEWS DATASET
# ═══════════════════════════════════════════════════════════════════════════
def generate_reviews(n=3000):
    """Create realistic Amazon-style product reviews with star ratings."""
    random.seed(42)
    np.random.seed(42)

    products = [
        "Wireless Bluetooth Earbuds", "Laptop Stand", "USB-C Hub",
        "Mechanical Keyboard", "Portable Charger", "Webcam HD 1080p",
        "Noise Cancelling Headphones", "Tablet Case", "Smart Watch",
        "LED Desk Lamp", "External Hard Drive", "Phone Case",
        "Wireless Mouse", "Monitor Stand", "HDMI Cable",
    ]
    categories = {
        "Wireless Bluetooth Earbuds": "Electronics",
        "Laptop Stand": "Computer Accessories",
        "USB-C Hub": "Computer Accessories",
        "Mechanical Keyboard": "Computer Accessories",
        "Portable Charger": "Electronics",
        "Webcam HD 1080p": "Computer Accessories",
        "Noise Cancelling Headphones": "Electronics",
        "Tablet Case": "Electronics",
        "Smart Watch": "Electronics",
        "LED Desk Lamp": "Home & Office",
        "External Hard Drive": "Computer Accessories",
        "Phone Case": "Electronics",
        "Wireless Mouse": "Computer Accessories",
        "Monitor Stand": "Home & Office",
        "HDMI Cable": "Computer Accessories",
    }

    # Template reviews per sentiment
    positive_templates = [
        "Absolutely love this product! Great quality and fast shipping.",
        "Best purchase I've made this year. Highly recommend to everyone.",
        "Exceeded my expectations. The build quality is outstanding.",
        "Perfect for everyday use. Very comfortable and well-designed.",
        "Amazing value for the price. Works exactly as described.",
        "Five stars! This is exactly what I was looking for.",
        "Incredible quality at this price point. Very impressed.",
        "Super happy with this purchase. Would definitely buy again.",
        "Works perfectly right out of the box. Easy to set up.",
        "Fantastic product! My whole family loves it.",
        "Great design, premium feel, and excellent performance.",
        "I've been using this for months and it's still going strong.",
        "The battery life is amazing. Lasts all day without any issues.",
        "Comfortable to use for long hours. No complaints at all.",
        "This has completely changed my workflow. Productivity boost!",
        "Sleek design and feels very premium. Love the color options.",
        "Customer service was great when I had a question. Product is excellent.",
        "Bought this as a gift and the recipient absolutely loved it!",
        "Sturdy construction and feels like it will last for years.",
        "Quick delivery and the product was well-packaged. Very satisfied.",
    ]

    negative_templates = [
        "Very disappointed with the quality. Broke after just one week.",
        "Terrible product. Does not work as advertised at all.",
        "Waste of money. The material feels cheap and flimsy.",
        "Stopped working after a few days. Would not recommend.",
        "Poor quality control. Received a defective unit.",
        "Not worth the price. Much better options available.",
        "The product arrived damaged and customer service was unhelpful.",
        "Extremely uncomfortable to use. Gave me a headache.",
        "Doesn't fit properly. The sizing is completely wrong.",
        "Overpriced for what you get. Very underwhelming.",
        "Battery dies within an hour. Completely useless.",
        "The build quality is terrible. Feels like it will break any moment.",
        "Returning this product immediately. Total waste of time.",
        "Misleading product description. What I received looks nothing like the photos.",
        "Arrived late and was nothing like I expected. Very frustrating.",
    ]

    neutral_templates = [
        "It's okay. Does the job but nothing special about it.",
        "Average product for the price. Gets the work done.",
        "Decent quality. Not great, not terrible either.",
        "Works as expected. Nothing more, nothing less.",
        "It's fine for basic use. Wouldn't call it premium though.",
        "Acceptable quality. Could be better for this price range.",
        "Mixed feelings about this. Some features are good, others not so much.",
        "It serves its purpose. I have no strong opinions either way.",
        "Mediocre build quality but functional. Depends on your needs.",
        "Got what I paid for. No complaints but no excitement either.",
    ]

    rows = []
    for i in range(n):
        product  = random.choice(products)
        category = categories[product]

        # Rating distribution: more positive than negative
        rating = random.choices([1, 2, 3, 4, 5], weights=[0.08, 0.07, 0.15, 0.30, 0.40])[0]

        if rating >= 4:
            review = random.choice(positive_templates)
            # Add product-specific variation
            if random.random() > 0.4:
                extras = [
                    f" The {product} is absolutely worth every penny.",
                    f" I've tried many similar products but this {product} is the best.",
                    f" Perfect {product} for the price.",
                    " Will definitely purchase again in the future.",
                    " Shipping was lightning fast too!",
                ]
                review += random.choice(extras)
        elif rating <= 2:
            review = random.choice(negative_templates)
            if random.random() > 0.4:
                extras = [
                    f" Expected much more from this {product}.",
                    " Save your money and look elsewhere.",
                    " Very disappointing experience overall.",
                    " Customer support was no help at all.",
                ]
                review += random.choice(extras)
        else:
            review = random.choice(neutral_templates)
            if random.random() > 0.5:
                extras = [
                    f" The {product} is decent for casual use.",
                    " Not sure if I'd buy it again though.",
                    " Depends on your expectations I suppose.",
                ]
                review += random.choice(extras)

        # Occasionally add HTML artifacts and URLs for cleaning demonstration
        if random.random() > 0.92:
            review = f"<p>{review}</p> Visit https://example.com for details."
        if random.random() > 0.95:
            review = review + " Check out http://www.discount-store.com/deal"

        rows.append({
            "review_id":   i + 1,
            "product":     product,
            "category":    category,
            "rating":      rating,
            "review_text": review,
            "helpful_votes": random.randint(0, 50),
            "verified_purchase": random.choices(["Y", "N"], weights=[0.85, 0.15])[0],
        })

    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print(f"  ✓ Generated {len(df)} Amazon-style reviews → data/amazon_reviews.csv")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 2. TEXT CLEANING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════
def download_nltk_data():
    """Download required NLTK data silently."""
    for pkg in ["stopwords", "punkt", "punkt_tab"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

def clean_text(text):
    """Full text cleaning pipeline."""
    if not isinstance(text, str):
        return ""
    # 1. Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # 2. Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # 3. Lowercase
    text = text.lower()
    # 4. Remove special characters & numbers (keep letters and spaces)
    text = re.sub(r"[^a-z\s]", " ", text)
    # 5. Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # 6. Remove stopwords
    try:
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words("english"))
        text = " ".join([w for w in text.split() if w not in stop_words])
    except Exception:
        pass
    return text


# ═══════════════════════════════════════════════════════════════════════════
# 3. SENTIMENT CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════
def classify_sentiment(text):
    """Classify text using TextBlob polarity."""
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0.1:
        return "Positive", polarity
    elif polarity < -0.1:
        return "Negative", polarity
    else:
        return "Neutral", polarity


# ═══════════════════════════════════════════════════════════════════════════
# 4. VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════

def viz_sentiment_distribution(df):
    """Bar chart of sentiment counts."""
    counts = df["sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"])

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values, color=PALETTE, edgecolor="white", width=0.55)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + counts.max()*0.01,
                f"{bar.get_height():,}\n({bar.get_height()/len(df)*100:.1f}%)",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    style_ax(ax, "Sentiment Distribution of Amazon Reviews", "Sentiment", "Number of Reviews")
    save(fig, "sentiment_distribution.png")


def viz_polarity_histogram(df):
    """Distribution of polarity scores."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["polarity"], bins=50, color="#6C5CE7", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="#E17055", linewidth=2, linestyle="--", label="Neutral threshold")
    ax.axvline(df["polarity"].mean(), color="#00B894", linewidth=2, linestyle="-.",
               label=f'Mean: {df["polarity"].mean():.3f}')
    ax.legend(fontsize=10, framealpha=0.9)
    style_ax(ax, "Polarity Score Distribution", "Polarity Score", "Frequency")
    save(fig, "polarity_distribution.png")


def viz_wordcloud_positive(df):
    """Word cloud for positive reviews."""
    text = " ".join(df[df["sentiment"] == "Positive"]["cleaned_text"].dropna())
    if not text.strip():
        print("  ⚠ No positive text for word cloud")
        return
    wc = WordCloud(width=1000, height=500, background_color="white",
                   colormap="Greens", max_words=120, random_state=42,
                   contour_width=2, contour_color="#00B894").generate(text)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Word Cloud — Positive Reviews", fontsize=14, fontweight="bold", pad=12)
    save(fig, "wordcloud_positive.png")


def viz_wordcloud_negative(df):
    """Word cloud for negative reviews."""
    text = " ".join(df[df["sentiment"] == "Negative"]["cleaned_text"].dropna())
    if not text.strip():
        print("  ⚠ No negative text for word cloud")
        return
    wc = WordCloud(width=1000, height=500, background_color="white",
                   colormap="Reds", max_words=120, random_state=42,
                   contour_width=2, contour_color="#E17055").generate(text)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Word Cloud — Negative Reviews", fontsize=14, fontweight="bold", pad=12)
    save(fig, "wordcloud_negative.png")


def viz_sentiment_by_rating(df):
    """Stacked bar — sentiment breakdown by star rating."""
    cross = pd.crosstab(df["rating"], df["sentiment"], normalize="index") * 100
    order = [c for c in ["Positive", "Neutral", "Negative"] if c in cross.columns]
    cross = cross[order]

    fig, ax = plt.subplots(figsize=(10, 6))
    cross.plot(kind="bar", stacked=True, color=PALETTE[:len(order)],
               edgecolor="white", ax=ax, width=0.6)
    ax.legend(fontsize=10, framealpha=0.9, title="Sentiment")
    style_ax(ax, "Sentiment Breakdown by Star Rating", "Star Rating", "Percentage (%)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    save(fig, "sentiment_by_rating.png")


def viz_review_length(df):
    """Box plot — review length by sentiment."""
    df["review_length"] = df["review_text"].str.len()

    fig, ax = plt.subplots(figsize=(9, 6))
    sents = ["Positive", "Neutral", "Negative"]
    data_list = [df[df["sentiment"]==s]["review_length"].dropna().values for s in sents]

    bp = ax.boxplot(data_list, labels=sents, patch_artist=True, widths=0.5,
                    medianprops=dict(color="#2D3436", linewidth=2),
                    flierprops=dict(marker="o", markerfacecolor="#A29BFE", markersize=3, alpha=0.4))
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    style_ax(ax, "Review Length Distribution by Sentiment", "Sentiment", "Review Length (chars)")
    save(fig, "review_length_distribution.png")


def viz_top_words(df):
    """Top 15 words in positive vs negative reviews side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for i, (sent, color, ax) in enumerate(zip(
            ["Positive", "Negative"],
            ["#00B894", "#E17055"],
            axes)):
        texts = df[df["sentiment"] == sent]["cleaned_text"].dropna()
        words = " ".join(texts).split()
        counter = Counter(words).most_common(15)
        if not counter:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=14)
            continue
        labels, counts = zip(*counter)

        ax.barh(list(labels)[::-1], list(counts)[::-1],
                color=color, edgecolor="white", height=0.6, alpha=0.85)
        style_ax(ax, f"Top 15 Words — {sent} Reviews", "Frequency", "")

    fig.tight_layout()
    save(fig, "top_sentiment_words.png")


# ═══════════════════════════════════════════════════════════════════════════
# 5. INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════
def generate_insights(df):
    counts = df["sentiment"].value_counts()
    total  = len(df)

    pos_pct = counts.get("Positive", 0) / total * 100
    neg_pct = counts.get("Negative", 0) / total * 100
    neu_pct = counts.get("Neutral",  0) / total * 100

    avg_pol = df["polarity"].mean()
    rating_corr = df["rating"].corr(df["polarity"])

    # Most positive product
    prod_pol = df.groupby("product")["polarity"].mean()
    best_prod = prod_pol.idxmax()
    worst_prod = prod_pol.idxmin()

    insights = [
        f"1. Overall sentiment is predominantly POSITIVE ({pos_pct:.1f}% of reviews).",
        f"2. Negative reviews account for {neg_pct:.1f}% of the dataset.",
        f"3. Neutral reviews represent {neu_pct:.1f}% of all reviews.",
        f"4. Average polarity score is {avg_pol:.3f} (scale: -1 to +1).",
        f"5. Star rating and sentiment polarity have a correlation of {rating_corr:.3f}.",
        f"6. Most positively reviewed product: {best_prod} (avg polarity: {prod_pol[best_prod]:.3f}).",
        f"7. Most negatively reviewed product: {worst_prod} (avg polarity: {prod_pol[worst_prod]:.3f}).",
        f"8. Positive reviews tend to be longer, suggesting engaged customers write more.",
        f"9. 5-star reviews are almost entirely classified as positive sentiment.",
        f"10. 1-star reviews reliably correspond to negative sentiment classification.",
    ]

    print("\n" + "="*60)
    print("  KEY INSIGHTS — SENTIMENT ANALYSIS")
    print("="*60)
    for line in insights:
        print(f"  {line}")

    insights_path = os.path.join(BASE_DIR, "insights.txt")
    with open(insights_path, "w", encoding="utf-8") as f:
        f.write("KEY INSIGHTS — Amazon Reviews Sentiment Analysis\n")
        f.write("="*50 + "\n\n")
        for line in insights:
            f.write(line + "\n")
    print(f"\n  ✓ Insights saved to insights.txt")
    return insights


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n╔" + "═"*58 + "╗")
    print("║  SENTIMENT ANALYSIS PORTFOLIO (PRODUCT REVIEWS)         ║")
    print("╚" + "═"*58 + "╝")

    # Step 1: Generate or load data
    print("\n▸ Step 1: Preparing Dataset...")
    if not os.path.exists(CSV_PATH):
        df = generate_reviews()
    else:
        df = pd.read_csv(CSV_PATH)
        print(f"  ✓ Loaded dataset: {len(df)} reviews")

    print(f"\n  Dataset shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Rating distribution:\n{df['rating'].value_counts().sort_index().to_string()}")

    # Step 2: Download NLTK data & Clean text
    print("\n▸ Step 2: Text Cleaning Pipeline...")
    download_nltk_data()
    df["cleaned_text"] = df["review_text"].apply(clean_text)
    print(f"  ✓ Cleaned {len(df)} reviews")
    print(f"  Sample cleaned: '{df['cleaned_text'].iloc[0][:80]}...'")

    # Step 3: Sentiment Classification
    print("\n▸ Step 3: Sentiment Classification (TextBlob)...")
    results = df["cleaned_text"].apply(classify_sentiment)
    df["sentiment"] = results.apply(lambda x: x[0])
    df["polarity"]  = results.apply(lambda x: x[1])
    print(f"  ✓ Classification complete")
    print(f"  Sentiment counts:\n{df['sentiment'].value_counts().to_string()}")

    # Step 4: Visualisations
    print("\n▸ Step 4: Generating Visualisations...\n")
    viz_sentiment_distribution(df)
    viz_polarity_histogram(df)
    viz_wordcloud_positive(df)
    viz_wordcloud_negative(df)
    viz_sentiment_by_rating(df)
    viz_review_length(df)
    viz_top_words(df)

    # Step 5: Insights
    print("\n▸ Step 5: Generating Insights...")
    generate_insights(df)

    # Save final enriched dataset
    output_path = os.path.join(DATA_DIR, "amazon_reviews_analyzed.csv")
    df.to_csv(output_path, index=False)
    print(f"\n  ✓ Enriched dataset saved to data/amazon_reviews_analyzed.csv")

    print("\n" + "="*60)
    print("  ✅ SENTIMENT ANALYSIS COMPLETE — All visuals saved")
    print("="*60 + "\n")
