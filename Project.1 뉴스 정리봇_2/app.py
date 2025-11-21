# app.py

from dotenv import load_dotenv
from pymongo import MongoClient
import streamlit as st
import pandas as pd
import datetime
import os

# ==============
# 1. MongoDB Connection
# ==============
load_dotenv()

MONGO_HOST = os.getenv("MONGO_HOST", "localhost")
MONGO_PORT = int(os.getenv("MONGO_PORT", 27017))
MONGO_DB = os.getenv("MONGO_DB", "project2")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "NewsAnalysis2")

mongo_client = MongoClient(host=MONGO_HOST, port=MONGO_PORT)
db = mongo_client[MONGO_DB]
collection = db[MONGO_COLLECTION]


# ==============
# 2. MongoDB → DataFrame
# ==============
def load_news_from_mongo() -> pd.DataFrame:
    docs = list(
        collection.find(
            {},
            {
                "_id": 0,
                "company_name": 1,
                "date": 1,
                "category": 1,
                "summary": 1,
                "key_events": 1,
                "original_title": 1,
                "original_url": 1,
                "keyword": 1,
            },
        )
    )

    if not docs:
        return pd.DataFrame(
            columns=[
                "company_name",
                "date",
                "category",
                "summary",
                "key_events",
                "original_title",
                "original_url",
                "keyword",
            ]
        )

    df = pd.DataFrame(docs)

    # Convert date column to datetime
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    return df


# ==============
# 3. Streamlit UI
# ==============
def main():
    st.title("News Analysis Dashboard (GDELT + OpenAI + MongoDB)")

    df = load_news_from_mongo()

    if df.empty:
        st.warning("No data loaded from MongoDB. Please run the pipeline script first.")
        return

    st.sidebar.title("Filter Options")

    # Filter mode: company_name / keyword
    filter_mode = st.sidebar.radio("Filter by", ["Keyword", "Company name"])

    # ==========================
    # Company filter
    # ==========================
    if filter_mode == "Company name":
        df["company_name"].fillna("Unknown", inplace=True)
        target_list = df["company_name"].unique()
        selected_value = st.sidebar.selectbox("Select company name", target_list)
        filtered_df = df[df["company_name"] == selected_value]

    # ==========================
    # Keyword filter (with "all")
    # ==========================
    else:
        keyword_list = df["keyword"].dropna().unique().tolist()
        keyword_list.sort()

        # add "all" at the beginning
        target_list = ["all"] + keyword_list

        selected_value = st.sidebar.selectbox("Select keyword", target_list)

        if selected_value == "all":
            filtered_df = df  # no keyword filtering
        else:
            filtered_df = df[df["keyword"] == selected_value]

    if filtered_df.empty:
        st.info("No documents match the selected filter.")
        return

    # ==========================
    # Date range: default = recent 1 month, but user can change
    # ==========================
    # Data's min/max
    min_date_in_data = filtered_df["date"].min().date()
    max_date_in_data = filtered_df["date"].max().date()

    today = datetime.datetime.utcnow().date()
    one_month_ago = today - datetime.timedelta(days=30)

    # 기본 시작일: 데이터의 min과 (오늘-30일) 중 더 나중 것
    default_start = max(min_date_in_data, one_month_ago)
    # 기본 종료일: 데이터의 max와 오늘 중 더 이른 것
    default_end = min(max_date_in_data, today)

    # date_input 기본값 = 최근 1개월 (데이터 범위 안에서)
    date_range = st.sidebar.date_input(
        "Select date range",
        (default_start, default_end),
    )

    # Normalize date_input into (start_raw, end_raw)
    if isinstance(date_range, (list, tuple)):
        if len(date_range) == 2:
            start_raw, end_raw = date_range
        elif len(date_range) == 1:
            start_raw = end_raw = date_range[0]
        else:
            start_raw, end_raw = default_start, default_end
    else:
        start_raw = end_raw = date_range

    start_date = pd.to_datetime(start_raw)
    end_date = pd.to_datetime(end_raw)

    # Ensure start <= end
    if start_date > end_date:
        st.error("Start date must be earlier than or equal to end date.")
        return

    mask = filtered_df["date"].between(start_date, end_date)
    filtered_df = filtered_df[mask]

    if filtered_df.empty:
        st.info("No documents in the selected date range.")
        return

    st.caption(f"Showing articles from {start_date.date()} ~ {end_date.date()}")

    # ==========================
    # Group by date
    # ==========================
    grouped_df = filtered_df.groupby("date").agg(
        {
            "category": "first",
            "key_events": "first",
            "summary": "first",
        }
    ).reset_index()

    st.subheader(f"Documents for {filter_mode} = {selected_value}")

    display_df = grouped_df.copy()
    display_df["category"] = display_df["category"].apply(
        lambda c: ", ".join(c) if isinstance(c, list) else c
    )
    display_df["key_events"] = display_df["key_events"].apply(
        lambda ev: ", ".join(ev) if isinstance(ev, list) else ev
    )

    st.dataframe(display_df[["date", "category", "key_events"]])

    # ==========================
    # Summary & original link
    # ==========================
    if st.checkbox("Show summary and original links"):
        for _, row in grouped_df.iterrows():
            cat = row["category"]
            if isinstance(cat, list):
                cat_str = ", ".join(cat)
            else:
                cat_str = cat

            st.markdown(f"### {row['date'].date()} - {cat_str}")
            st.write(row["summary"])

            same_date_rows = filtered_df[filtered_df["date"] == row["date"]]
            first_row = same_date_rows.iloc[0]

            st.write(f"Original title: {first_row['original_title']}")
            st.write(f"[Open article]({first_row['original_url']})")


if __name__ == "__main__":
    main()
