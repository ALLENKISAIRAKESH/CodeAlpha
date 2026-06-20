# Customer Review Sentiment Analysis Using NLP

## Overview
This project processes, cleans, and analyzes textual customer feedback to classify sentiments as **Positive**, **Neutral**, or **Negative**. By analyzing review metrics alongside star ratings, it uncovers customer patterns and highlights positive and negative themes.

## Features
- **Cleansing Pipeline**: Removes HTML tags, URLs, numbers, special characters, and filters out common stopwords using `nltk`.
- **Lexicon-Based Sentiment Classification**: Calculates sentiment polarity using `TextBlob`.
- **Text Visualizations**:
  - **Sentiment Distribution**: Bar plot showing sentiment percentage splits.
  - **Polarity Score Histogram**: Displays review density across the sentiment scale.
  - **Word Clouds**: Generates theme maps highlighting positive vs negative word associations.
  - **Rating Comparison**: Correlates sentiment classifications against review star ratings.
  - **Review Length Box Plot**: Compares character lengths across sentiment classes.
  - **Word Frequency Analysis**: Visualizes the top 15 words for positive and negative subsets.

## Technologies Used
- **Python 3.7+**
- **NLTK** & **TextBlob** (natural language processing)
- **WordCloud** (text analysis visualizations)
- **Pandas**, **NumPy**, **Matplotlib**, & **Seaborn** (data handling and plotting)

## Dataset
Uses a synthetically generated dataset of 3,000 Amazon-style reviews mapping rating stars, helpfulness votes, and product categories (Electronics, Computer Accessories, Home & Office).

## Project Structure
```
sentiment_analysis_nlp/
├── data/
│   ├── amazon_reviews.csv             # Raw reviews dataset
│   └── amazon_reviews_analyzed.csv    # Dataset with polarity scores and sentiments
├── visuals/                           # Sentiment visual assets
│   ├── sentiment_distribution.png
│   ├── polarity_distribution.png
│   ├── wordcloud_positive.png
│   ├── wordcloud_negative.png
│   ├── sentiment_by_rating.png
│   ├── review_length_distribution.png
│   └── top_sentiment_words.png
├── sentiment_analysis.py              # NLP classification script
├── insights.txt                       # Key findings summary file
└── requirements.txt                   # Dependency list
```

## Installation
1. Install project dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the sentiment analysis pipeline:
   ```bash
   python sentiment_analysis.py
   ```

## Results
- **Positive Sentiment**: 75.3% of reviewers expressed positive feedback.
- **Sentiment-Rating Alignment**: Sentiment polarity scores correlate strongly (0.645) with user-assigned star ratings.
- **Key Motifs**: Positive feedback highlights *quality*, *battery*, *life*, and *easy*. Negative feedback centers on *defective*, *broke*, *cheap*, and *useless*.

## Future Improvements
- Upgrade to a machine learning classifier (e.g., Logistic Regression or Naive Bayes) using TF-IDF vectors.
- Train transformer models (BERT, RoBERTa) for fine-grained sentiment analysis.

## License
MIT License
