"""STEP 1 - Add a sentiment label to every review (beginner friendly).

We use VADER, a ready-made tool that reads English text and gives a score
from -1 (very negative) to +1 (very positive). No training needed!
"""
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# 1. Load the data
df = pd.read_csv("data/customer_reviews.csv")
print("Loaded", len(df), "reviews")

# 2. Score each review
analyzer = SentimentIntensityAnalyzer()
df["sentiment_score"] = df["review_text"].apply(
    lambda text: analyzer.polarity_scores(text)["compound"]
)

# 3. Turn the score into a label
def get_label(score):
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    return "Neutral"

df["sentiment"] = df["sentiment_score"].apply(get_label)

# 4. Quick summary and save
print("\nSentiment counts:")
print(df["sentiment"].value_counts())
print("\nAverage rating by sentiment:")
print(df.groupby("sentiment")["rating"].mean().round(2))

df.to_csv("data/reviews_with_sentiment.csv", index=False)
print("\nSaved data/reviews_with_sentiment.csv  -> now run the dashboard!")
