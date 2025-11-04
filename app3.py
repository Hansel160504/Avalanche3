import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import google.generativeai as genai
import os
from dotenv import load_dotenv

# ============================================
# 1️⃣ CONFIGURE GEMINI
# ============================================
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("⚠️ GEMINI_API_KEY not found! Please add it to your .env file.")
    st.stop()

genai.configure(api_key=api_key)
model = genai.GenerativeModel(model_name="gemini-1.5-flash-latest")

# ============================================
# 2️⃣ LOAD MERGED DATA
# ============================================
DATA_PATH = "reviews_with_sentiment.csv"

if not os.path.exists(DATA_PATH):
    st.error(f"❌ Dataset not found at {DATA_PATH}. Please run merge_reviews.py first.")
    st.stop()

df = pd.read_csv(DATA_PATH)

# Clean column names (in case of spaces or capitalization)
df.columns = df.columns.str.strip().str.upper()

# ============================================
# 3️⃣ STREAMLIT DASHBOARD
# ============================================
st.title("📊 Product Intelligence Dashboard (Gemini Version)")

# Sidebar product filter
if "PRODUCT" not in df.columns:
    st.error("⚠️ 'PRODUCT' column missing in dataset.")
    st.stop()

products = df["PRODUCT"].unique()
selected_products = st.sidebar.multiselect(
    "Select Products:",
    options=products,
    default=products
)
filtered_df = df[df["PRODUCT"].isin(selected_products)]

# ============================================
# 4️⃣ DATA PREVIEW
# ============================================
st.subheader("📁 Data Preview")
st.dataframe(filtered_df.head())

# ============================================
# 5️⃣ AVERAGE SENTIMENT BY REGION
# ============================================
if {"REGION", "SENTIMENT_SCORE"}.issubset(df.columns):
    st.subheader("💬 Average Sentiment by Region")
    region_sentiment = (
        filtered_df.groupby("REGION")["SENTIMENT_SCORE"]
        .mean()
        .sort_values()
    )
    fig, ax = plt.subplots()
    region_sentiment.plot(
        kind="barh",
        ax=ax,
        title="Average Sentiment by Region"
    )
    ax.set_xlabel("Sentiment Score")
    st.pyplot(fig)
else:
    st.warning("⚠️ Missing REGION or SENTIMENT_SCORE columns — cannot draw sentiment chart.")

# ============================================
# 6️⃣ DELIVERY ISSUES BY REGION & PRODUCT
# ============================================
if {"REGION", "PRODUCT", "STATUS", "SENTIMENT_SCORE"}.issubset(df.columns):
    st.subheader("🚚 Delivery Issues by Region and Product")
    grouped_issues = (
        filtered_df.groupby(["REGION", "PRODUCT"])[["STATUS", "SENTIMENT_SCORE"]]
        .first()
        .reset_index()
    )
    st.dataframe(grouped_issues)
else:
    st.warning("⚠️ Missing REGION, PRODUCT, STATUS, or SENTIMENT_SCORE columns — skipping delivery issues view.")

# ============================================
# 7️⃣ GEMINI CHATBOT ASSISTANT
# ============================================
st.subheader("🤖 Ask Questions About Your Data")

user_question = st.text_input("Enter your question here:")
df_string = df.to_string(index=False)

if user_question:
    with st.spinner("Thinking..."):
        try:
            prompt = (
                f"You are a data analyst. Answer the question based ONLY on the dataset below.\n"
                f"Question: {user_question}\n\n"
                f"<context>\n{df_string}\n</context>"
            )
            response = model.generate_content([prompt])
            st.write(response.text)
        except Exception as e:
            st.error(f"⚠️ Gemini API Error: {e}")
