"""
PA0401 – Exercise 4
Fully Fixed Script: Pre-process structured (World Happiness 2015.csv) and unstructured (reviews.csv)
This version ensures all required NLTK resources are downloaded and avoids the 'punkt_tab' error.
Outputs:
 - happiness_clean.csv
 - reviews_clean.json
 - pre_processing_report.txt
"""

import os
import re
import json
import math
from datetime import datetime

import pandas as pd
import numpy as np

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer

try:
    from scipy import stats
except Exception:
    stats = None

# -----------------------------
# Utilities
# -----------------------------

def ensure_nltk_resources():
    """Download required NLTK resources if missing, avoids 'punkt_tab' issue."""
    resources = [
        ("punkt", "tokenizers/punkt"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
        ("vader_lexicon", "sentiment/vader_lexicon")
    ]
    for name, path in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            print(f"Downloading NLTK resource: {name}")
            nltk.download(name)


def save_report(text, out_path="pre_processing_report.txt"):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved report -> {out_path}")

# -----------------------------
# Structured data preprocessing
# -----------------------------

def preprocess_happiness(filepath, output_csv="happiness_clean.csv"):
    df = pd.read_csv(filepath)
    original_shape = df.shape

    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]

    df = df.drop_duplicates()

    year_cols = [c for c in df.columns if 'year' in c or 'date' in c]
    if year_cols:
        for yc in year_cols:
            try:
                df[yc] = pd.to_datetime(df[yc], errors='coerce')
            except Exception:
                df[yc] = pd.to_numeric(df[yc], errors='coerce')
                df[yc] = pd.to_datetime(df[yc].fillna(0).astype('Int64').astype('str'), errors='coerce', format='%Y')

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric = [c for c in df.columns if c not in numeric_cols]

    for c in numeric_cols:
        df[c] = df[c].fillna(df[c].median())
    for c in non_numeric:
        try:
            df[c] = df[c].fillna(df[c].mode(dropna=True)[0])
        except Exception:
            df[c] = df[c].fillna("")

    for c in df.select_dtypes(include=['object', 'string']).columns:
        df[c] = df[c].astype(str).str.strip()

    df.to_csv(output_csv, index=False)
    print(f"Saved cleaned structured dataset -> {output_csv}")

    summary = {
        'original_shape': original_shape,
        'after_drop_duplicates': df.shape,
        'numeric_cols': numeric_cols,
        'non_numeric_cols': non_numeric
    }
    return df, summary

# -----------------------------
# Unstructured text preprocessing
# -----------------------------

def basic_clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r"[^\w\s']", ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize_and_lemmatize(text: str, lemmatizer, stop_words_set):
    tokens = word_tokenize(text)
    cleaned = []
    for t in tokens:
        lt = t.lower()
        if lt in stop_words_set:
            continue
        if len(lt) <= 1:
            continue
        cleaned.append(lemmatizer.lemmatize(lt))
    return ' '.join(cleaned)


def label_sentiment(compound_score: float, pos_thr=0.05, neg_thr=-0.05) -> str:
    if compound_score >= pos_thr:
        return 'positive'
    elif compound_score <= neg_thr:
        return 'negative'
    else:
        return 'neutral'


def preprocess_reviews(input_path, output_json='reviews_clean.json', sample_frac=None, text_field_candidates=None):
    ext = os.path.splitext(input_path)[1].lower()
    if ext in ['.csv', '.txt']:
        df = pd.read_csv(input_path, low_memory=False)
    elif ext in ['.json']:
        df = pd.read_json(input_path, lines=True)
    else:
        raise ValueError('Unsupported file extension for reviews: ' + ext)

    if sample_frac is not None:
        df = df.sample(frac=sample_frac, random_state=42)

    candidates = text_field_candidates or ['reviewText', 'Text', 'review', 'review_body', 'text']
    text_col = None
    for c in candidates:
        if c in df.columns:
            text_col = c
            break
    if text_col is None:
        str_cols = [c for c in df.columns if df[c].dtype == object]
        if not str_cols:
            raise ValueError('No string columns found for review text.')
        text_col = max(str_cols, key=lambda c: df[c].dropna().astype(str).map(len).median())

    ensure_nltk_resources()
    stop_words_set = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    sia = SentimentIntensityAnalyzer()

    cleaned_records = []
    for idx, row in df.iterrows():
        raw = row.get(text_col, '')
        s1 = basic_clean_text(raw)
        s2 = tokenize_and_lemmatize(s1, lemmatizer, stop_words_set)
        sentiment = sia.polarity_scores(s1)
        compound = sentiment.get('compound', 0.0)
        label = label_sentiment(compound)

        out = row.to_dict()
        out['clean_text'] = s2
        out['sentiment_compound'] = compound
        out['sentiment_label'] = label
        cleaned_records.append(out)

    with open(output_json, 'w', encoding='utf-8') as f:
        for rec in cleaned_records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    print(f"Saved cleaned reviews -> {output_json} (records: {len(cleaned_records)})")
    return pd.DataFrame(cleaned_records)

# -----------------------------
# Probability / inference examples
# -----------------------------

def simple_probability_examples(df_reviews=None):
    results = {}
    if df_reviews is None:
        return results
    if 'sentiment_label' in df_reviews.columns:
        counts = df_reviews['sentiment_label'].value_counts(normalize=True).to_dict()
        results['P_positive'] = counts.get('positive', 0.0)

    rating_cols = [c for c in df_reviews.columns if c.lower() in ('score', 'overall', 'rating')]
    if rating_cols:
        rc = rating_cols[0]
        try:
            df_reviews[rc] = pd.to_numeric(df_reviews[rc], errors='coerce')
            cond = df_reviews[df_reviews[rc] >= 4]
            if len(cond) > 0:
                results['P_positive_given_rating_ge_4'] = (cond['sentiment_label'] == 'positive').mean()

            ratings = df_reviews[rc].dropna().astype(float)
            n = len(ratings)
            mean = ratings.mean()
            se = ratings.std(ddof=1) / math.sqrt(n) if n > 1 else float('nan')
            if stats is not None and n > 1:
                tval = stats.t.ppf(0.975, df=n-1)
                ci = (mean - tval * se, mean + tval * se)
            else:
                ci = (mean - 1.96 * se, mean + 1.96 * se)
            results['mean_rating'] = mean
            results['rating_95CI'] = ci
        except Exception:
            pass
    return results

# -----------------------------
# Main
# -----------------------------

def main():
    happiness_file = '2015.csv'
    reviews_file = 'Reviews.csv'  

    report_lines = []

    if os.path.exists(happiness_file):
        try:
            df_h, sum_h = preprocess_happiness(happiness_file, output_csv='happiness_clean.csv')
            report_lines.append('Structured data: cleaned world happiness dataset saved to happiness_clean.csv')
            report_lines.append(f"Original shape: {sum_h['original_shape']}, After cleaning: {sum_h['after_drop_duplicates']}")
        except Exception as e:
            report_lines.append('Structured data: ERROR - ' + repr(e))
    else:
        report_lines.append(f"Structured data: file not found: {happiness_file}. Please place the CSV in script folder or change the path.")

    if os.path.exists(reviews_file):
        try:
            df_reviews = preprocess_reviews(reviews_file, output_json='reviews_clean.json')
            report_lines.append('Unstructured data: cleaned reviews saved to reviews_clean.json')

            prob_res = simple_probability_examples(df_reviews)
            report_lines.append('Probability/inference examples:')
            for k, v in prob_res.items():
                report_lines.append(f'  - {k}: {v}')
        except Exception as e:
            report_lines.append('Unstructured data: ERROR - ' + repr(e))
    else:
        report_lines.append(f"Unstructured data: file not found: {reviews_file}. Please place the CSV/JSON in script folder or change the path.")

    report_text = '\n'.join(report_lines)
    save_report(report_text, out_path='pre_processing_report.txt')
    print('\n'.join(report_lines))

if __name__ == '__main__':
    main()
