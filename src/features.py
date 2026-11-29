"""Original Model 3 linguistic features, shared by the baseline and ablations."""
import re
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=1)
def sentiment_analyzer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()

CONTRAST_WORDS = re.compile(r"\b(?:but|yet|though)\b", re.IGNORECASE)

def extract_style_features(texts):
    rows = []

    for text in texts:
        words = re.findall(r"\b[^\W\d_]+\b", text)
        all_caps = sum(len(word) > 1 and word.isupper() for word in words)

        rows.append([
            len(words),
            text.count("!"),
            text.count("?"),
            int(bool(re.search(r"[!?]{2,}", text))),
            all_caps,
            int(any(mark in text for mark in '"“”')),
        ])

    return np.asarray(rows, dtype=float)

def extract_sentiment_features(texts):
    rows = []

    for text in texts:
        scores = sentiment_analyzer().polarity_scores(text)

        # Flag texts where VADER detects both positive and negative sentiment.
        mixed_sentiment = int(scores["pos"] > 0 and scores["neg"] > 0)

        rows.append([
            scores["pos"],
            scores["neg"],
            scores["neu"],
            scores["compound"],
            mixed_sentiment,
        ])

    return np.asarray(rows, dtype=float)

def extract_clause_contrast_features(texts):
    rows = []
    for text in texts:
        parts = CONTRAST_WORDS.split(text)
        max_gap = 0.0
        polarity_flip = 0
        #score each nonempty text segment once
        scores = []
        for part in parts:
            if part.strip():
                scores.append(sentiment_analyzer().polarity_scores(part)["compound"])
            else:
                scores.append(None)
        #compare the segments immediately before and after each contrast word
        for left_score, right_score in zip(scores, scores[1:]):
            if left_score is None or right_score is None:
                continue
            #measure how far apart the two sentiment scores are
            max_gap = max(max_gap, abs(left_score - right_score))
            #require one positive side and one negative side
            if min(left_score, right_score) <= -0.05 and max(left_score, right_score) >= 0.05:
                polarity_flip = 1
        # both features are zero when there is no usable pair
        rows.append([max_gap, polarity_flip])

    return np.asarray(rows, dtype=float)
