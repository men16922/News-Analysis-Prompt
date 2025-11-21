from dotenv import load_dotenv
from pymongo import MongoClient
import streamlit as st
import pandas as pd
import os

# ========================
# 1. MongoDB 연결 설정
# ========================
load_dotenv()

MONGO_HOST = os.getenv("MONGO_HOST", "localhost")
MONGO_PORT = int(os.getenv("MONGO_PORT", 27017))
MONGO_DB = os.getenv("MONGO_DB", "project2")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "NewsAnalysis2")

mongo_client = MongoClient(host=MONGO_HOST, port=MONGO_PORT)
db = mongo_client[MONGO_DB]
collection = db[MONGO_COLLECTION]


# ========================
# 2. MongoDB → DataFrame 변환 함수
# ========================
def load_news_from_mongo() -> pd.DataFrame:
    """
    MongoDB NewsAnalysis2 컬렉션에서 문서를 읽어와서
    Streamlit에서 사용 가능한 DataFrame으로 변환한다.
    """

    # _id는 UI에 필요 없으니 제외
    docs = list(collection.find({}, {"_id": 0}))

    if not docs:
        return pd.DataFrame(columns=["기업명", "날짜", "문서 카테고리", "요약", "주요 이벤트"])

    df = pd.DataFrame(docs)

    # 날짜 컬럼을 datetime으로 변환 (저장 시 'YYYY-MM-DD' 문자열이라고 가정)
    if "날짜" in df.columns:
        df["날짜"] = pd.to_datetime(df["날짜"])
    elif "date" in df.columns:
        # 혹시 기존에 date로 저장된 데이터가 있다면 백업용 처리
        df["날짜"] = pd.to_datetime(df["date"])
        df.drop(columns=["date"], inplace=True)

    return df


# ========================
# 3. Streamlit UI
# ========================
def main():
    st.title("뉴스 분석 대시보드")

    df = load_news_from_mongo()

    if df.empty:
        st.warning("MongoDB에서 불러온 데이터가 없습니다. 먼저 분석 결과를 저장해 주세요.")
        return

    # --- 사이드바 필터 ---
    st.sidebar.title("필터 옵션")

    # 기업명 필터
    company_list = df["기업명"].dropna().unique()
    selected_company = st.sidebar.selectbox("기업명 선택", company_list)

    # 날짜 범위 필터
    min_date = df["날짜"].min().date()
    max_date = df["날짜"].max().date()
    date_range = st.sidebar.date_input(
        "날짜 범위 선택",
        [min_date, max_date]
    )

    # date_input에서 리스트가 아닐 가능성(단일 날짜 선택) 방어
    if isinstance(date_range, list) and len(date_range) == 2:
        start_date = pd.to_datetime(date_range[0])
        end_date = pd.to_datetime(date_range[1])
    else:
        # 단일 날짜 선택 시 시작/끝을 같은 날로
        start_date = pd.to_datetime(date_range)
        end_date = pd.to_datetime(date_range)

    # --- 필터링 ---
    filtered_df = df[
        (df["기업명"] == selected_company)
        & (df["날짜"].between(start_date, end_date))
    ]

    if filtered_df.empty:
        st.info("선택한 조건에 해당하는 문서가 없습니다.")
        return

    # --- 날짜별 그룹화 (원래 코드 유지) ---
    grouped_df = filtered_df.groupby("날짜").agg({
        "문서 카테고리": "first",
        "주요 이벤트": "first",
        "요약": "first"
    }).reset_index()

    # --- 결과 테이블 표시 ---
    st.subheader(f"{selected_company}의 문서 목록")
    st.dataframe(grouped_df[["날짜", "문서 카테고리", "주요 이벤트"]])

    # --- 요약 보기 ---
    if st.checkbox("요약 보기"):
        for idx, row in grouped_df.iterrows():
            st.subheader(f"{row['날짜'].date()} - {row['문서 카테고리']}")
            st.write(row["요약"])


if __name__ == "__main__":
    main()
