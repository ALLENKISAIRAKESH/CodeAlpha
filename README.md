# Data Analytics & Machine Learning Portfolio

Welcome to my Data Analytics portfolio repository. This repository showcases projects focusing on Exploratory Data Analysis, Data Visualization dashboards, and Natural Language Processing (NLP) sentiment modeling.

## Projects Showcase

### 1. 📊 [Exploratory Data Analysis (EDA) on Superstore Sales](file:///c:/Users/ALLEN/Downloads/CodeAlpha/exploratory_data_analysis)
- **Objective**: Conduct comprehensive diagnostics, handle missing values, and isolate outlier transactions using the Interquartile Range (IQR) method.
- **Key Deliverables**: 12 analytic charts showing regional, categorical, and seasonal retail patterns, and business insights.
- **Primary Script**: [eda_superstore.py](file:///c:/Users/ALLEN/Downloads/CodeAlpha/exploratory_data_analysis/eda_superstore.py)

### 2. 📈 [Interactive Sales Data Visualization Dashboard](file:///c:/Users/ALLEN/Downloads/CodeAlpha/sales_visualization_dashboard)
- **Objective**: Build clean, publication-ready data dashboards using Matplotlib and Seaborn to communicate complex business insights.
- **Key Deliverables**: 11 visualization templates (e.g. correlation heatmaps, stacked area charts, multi-variable pair plots, and a 2x2 executive overview dashboard).
- **Primary Script**: [data_visualization.py](file:///c:/Users/ALLEN/Downloads/CodeAlpha/sales_visualization_dashboard/data_visualization.py)

### 3. 😊 [Customer Review Sentiment Analysis Using NLP](file:///c:/Users/ALLEN/Downloads/CodeAlpha/sentiment_analysis_nlp)
- **Objective**: Design an end-to-end natural language processing pipeline to clean text data and classify review sentiments using Lexicon polarity.
- **Key Deliverables**: Cleansing filters (HTML/URL/special character/stopword removal), positive and negative word clouds, character-length boxplots, and rating correlation matrices.
- **Primary Script**: [sentiment_analysis.py](file:///c:/Users/ALLEN/Downloads/CodeAlpha/sentiment_analysis_nlp/sentiment_analysis.py)

---

## Workspace Structure
```
Data-Analytics-with-Python/
│
├── exploratory_data_analysis/       # Project 1: EDA
│   ├── data/
│   ├── visuals/
│   ├── eda_superstore.py
│   ├── insights.txt
│   └── requirements.txt
│
├── sales_visualization_dashboard/   # Project 2: Dashboard Visualization
│   ├── data/
│   ├── visuals/
│   ├── data_visualization.py
│   └── requirements.txt
│
└── sentiment_analysis_nlp/          # Project 3: NLP Sentiment Analysis
    ├── data/
    ├── visuals/
    ├── sentiment_analysis.py
    ├── insights.txt
    └── requirements.txt
```

## Setup & Running the Code
1. Install dependencies across projects:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn wordcloud textblob nltk openpyxl
   ```
2. Navigate to any project directory and run its corresponding Python script:
   - **EDA**: `python exploratory_data_analysis/eda_superstore.py`
   - **Visualization**: `python sales_visualization_dashboard/data_visualization.py`
   - **Sentiment Analysis**: `python sentiment_analysis_nlp/sentiment_analysis.py`

## License
MIT License
