"""STEP 2 - Interactive Customer Sentiment Dashboard (Streamlit).
Run with:  streamlit run dashboard.py
"""
import re
from collections import Counter

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Sentiment Dashboard", page_icon="💬", layout="wide")
st.title("💬 Customer Sentiment Dashboard")
st.caption("A beginner project: what do customers feel about our products?")

# ---- Load data ----------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/reviews_with_sentiment.csv", parse_dates=["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    return df

df = load_data()

# ---- Sidebar filters ------------------------------------------------------------
st.sidebar.header("Filters")
categories = st.sidebar.multiselect("Category", sorted(df.category.unique()), default=sorted(df.category.unique()))
cities = st.sidebar.multiselect("City", sorted(df.city.unique()), default=sorted(df.city.unique()))
data = df[df.category.isin(categories) & df.city.isin(cities)]

if data.empty:
    st.warning("No reviews match these filters.")
    st.stop()

# ---- KPI cards ------------------------------------------------------------------
pos_pct = (data.sentiment == "Positive").mean() * 100
neg_pct = (data.sentiment == "Negative").mean() * 100
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Reviews", len(data))
c2.metric("Average Rating", f"{data.rating.mean():.2f} ⭐")
c3.metric("Positive %", f"{pos_pct:.0f}%")
c4.metric("Negative %", f"{neg_pct:.0f}%")

st.divider()

# ---- Charts ---------------------------------------------------------------------
left, right = st.columns(2)
with left:
    st.subheader("Sentiment Split")
    st.bar_chart(data.sentiment.value_counts())
with right:
    st.subheader("Average Rating by Category")
    st.bar_chart(data.groupby("category").rating.mean())

left, right = st.columns(2)
with left:
    st.subheader("Sentiment by Category")
    st.bar_chart(pd.crosstab(data.category, data.sentiment))
with right:
    st.subheader("Average Sentiment Score by Month")
    st.line_chart(data.groupby("month").sentiment_score.mean())

# ---- Most common words ----------------------------------------------------------
STOP = set("the a an and is it was i my to of for this that in on with but very are be so at as have has had not me we our you your too just than then them they their its im ive".split())
def top_words(texts, n=10):
    words = re.findall(r"[a-z']+", " ".join(texts).lower())
    return Counter(w for w in words if w not in STOP and len(w) > 2).most_common(n)

st.subheader("Most Common Words")
w1, w2 = st.columns(2)
with w1:
    st.markdown("**😊 In positive reviews**")
    st.table(pd.DataFrame(top_words(data[data.sentiment == "Positive"].review_text), columns=["Word", "Count"]))
with w2:
    st.markdown("**😠 In negative reviews**")
    st.table(pd.DataFrame(top_words(data[data.sentiment == "Negative"].review_text), columns=["Word", "Count"]))

# ---- Raw reviews ----------------------------------------------------------------
st.subheader("Browse Reviews")
choice = st.selectbox("Show sentiment", ["All", "Positive", "Neutral", "Negative"])
view = data if choice == "All" else data[data.sentiment == choice]
st.dataframe(view[["date", "city", "category", "rating", "sentiment", "review_text"]], width="stretch")
