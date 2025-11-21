from openai import OpenAI
from gdeltdoc import GdeltDoc, Filters
from newspaper import Article
from pymongo import MongoClient
import datetime
import json
import os
from dotenv import load_dotenv

# 1. 환경변수(.env) 로드
load_dotenv()

# 2. OpenAI 클라이언트 생성
#   - OPENAI_API_KEY는 .env에 있어야 함
#   - 예: OPENAI_API_KEY=sk-xxxx...
api_key = os.getenv("OPENAI_API_KEY")
model = "gpt-4o-mini"
client = OpenAI(api_key=api_key)

# GDELT, MongoDB 설정
gd = GdeltDoc()
mongo_client = MongoClient(host="localhost", port=27017)
db = mongo_client["project1"]
collection = db["NewsAnalysis1"]


def chatgpt_generate(query: str) -> str:
    """
    입력된 query를 OpenAI ChatCompletion에 전달하고, 응답 텍스트를 반환한다.
    (OpenAI Python SDK v1.x 스타일)
    """
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": query},
    ]

    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        # 필요하면 temperature, max_tokens 등 옵션 추가 가능
        # response_format={"type": "json_object"} 로 강제 JSON도 가능
    )

    answer = completion.choices[0].message.content
    return answer


def get_url(keyword: str):
    """
    GDELT에서 특정 키워드/기간/도메인/국가에 해당하는 뉴스 목록 조회.
    반환값: pandas.DataFrame (url, title, seendate 등 포함 예상)
    """
    f = Filters(
        start_date="2024-03-20",
        end_date="2024-03-25",
        num_records=10,
        keyword=keyword,
        domain="nytimes.com",
        country="US",
    )

    articles = gd.article_search(f)
    return articles


def url_crawling(df):
    """
    GDELT 검색 결과 DataFrame에서 각 URL의 뉴스 본문을 크롤링해
    텍스트, 제목, 날짜 리스트를 반환한다.

    반환:
        texts:  [str, ...]
        titles: [str, ...]
        dates:  [값, ...]  (df['seendate'] 그대로 사용)
    """
    texts = []
    titles = []
    dates = []

    if df is None or df.empty:
        print("[INFO] GDELT 결과가 없습니다.")
        return texts, titles, dates

    # DataFrame을 row 단위로 순회하면서 url, title, seendate를 함께 처리
    for _, row in df.iterrows():
        url = row.get("url")
        title = row.get("title")
        seendate = row.get("seendate")

        if not url:
            continue

        try:
            article = Article(url)
            article.download()
            article.parse()
            text = article.text

            texts.append(text)
            titles.append(title)
            dates.append(seendate)
        except Exception as e:
            # 크롤링 실패한 경우는 스킵
            print(f"[WARN] 기사 크롤링 실패: {url} ({e})")
            continue

    return texts, titles, dates


def analysis():
    prompt = '''아래 뉴스에서 S&P500에 상장된 기업명을 모두 추출하고, 기업에 해당하는 감성을 분석하시오.
각 감성에 스코어링을 하시오. 각 스코어의 합은 1이 되어야 합니다. 소수점 첫번째까지만 생성하세요.
출력포맷은 리스트이며, 세부 내용은 다음과 같습니다.
반드시 출력포맷만을 생성하시오. 그 이외의 단어나 설명은 생성하지마시오.
[{"organization": <기업명>, "positive": 0~1, "negative": 0~1, "neutral": 0~1}, ...]

뉴스: '''

    orgs = ["microsoft", "apple", "tesla"]

    for org in orgs:
        print(f"[INFO] GDELT 기사 수집: {org}")
        df = get_url(org)

        if df is None or df.empty:
            print(f"[INFO] {org} 관련 GDELT 검색 결과가 없습니다.")
            continue

        texts, titles, dates = url_crawling(df)
        print(f"[INFO] {org} 수집된 기사 수(크롤링 성공 기준): {len(texts)}")

        for idx, text in enumerate(texts):
            news_item = {}

            try:
                answer = chatgpt_generate(prompt + text)
            except Exception as e:
                print(f"[WARN] OpenAI 호출 실패: {e}")
                continue

            # eval 대신 json.loads 사용 (모델이 순수 JSON 리스트를 준다고 가정)
            try:
                answer_list = json.loads(answer)
            except Exception as e:
                print(f"[WARN] json.loads 실패, 응답 무시: {e}")
                print(f"[DEBUG] raw answer: {answer}")
                continue

            # 리스트가 아닐 경우도 방어
            if not isinstance(answer_list, list):
                print("[WARN] 응답이 리스트 형식이 아닙니다. 응답 무시.")
                print(f"[DEBUG] parsed answer: {answer_list}")
                continue

            # MongoDB에 저장할 문서 구성
            news_item["text"] = text
            news_item["title"] = titles[idx] if idx < len(titles) else None

            # 각 sentiment 항목에 seendate 추가
            seendate = dates[idx] if idx < len(dates) else None
            for item in answer_list:
                if isinstance(item, dict):
                    item.update({"seendate": seendate})

            news_item["sentiments"] = answer_list
            news_item["date"] = datetime.datetime.utcnow()

            try:
                insert_result = collection.insert_one(news_item)
                print(f"[INFO] MongoDB insert 성공: {insert_result.inserted_id}")
            except Exception as e:
                print(f"[WARN] MongoDB insert 실패: {e}")
                continue

    return


if __name__ == "__main__":
    analysis()