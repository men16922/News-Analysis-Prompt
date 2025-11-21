# pipeline_gdelt_to_mongo.py

from gdeltdoc import GdeltDoc, Filters
from newspaper import Article
from dotenv import load_dotenv
from openai import OpenAI
from pymongo import MongoClient
import pandas as pd
import datetime
import os
import ast
import time
import json  # << 추가

# =======================
# 0. Common Settings
# =======================
load_dotenv()

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-4o"
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# MongoDB
MONGO_HOST = os.getenv("MONGO_HOST", "localhost")
MONGO_PORT = int(os.getenv("MONGO_PORT", 27017))
MONGO_DB = os.getenv("MONGO_DB", "project2")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "NewsAnalysis2")

print(f"[INFO] MongoDB target = {MONGO_HOST}:{MONGO_PORT} / db={MONGO_DB} / col={MONGO_COLLECTION}")

mongo_client = MongoClient(host=MONGO_HOST, port=MONGO_PORT)
db = mongo_client[MONGO_DB]
collection = db[MONGO_COLLECTION]

print(f"[INFO] Current document count BEFORE pipeline: {collection.count_documents({})}")

# GDELT
gd = GdeltDoc()


# =======================
# 1. Fetch article list from GDELT
# =======================
def get_urls(keyword: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch articles from GDELT for a given keyword and date range.
    We only filter by domain=nytimes.com to keep it US-focused.
    Also, GDELT does not like too-short phrases, so we pad them.
    """
    normalized = keyword.replace(" ", "")
    search_keyword = keyword

    if len(normalized) < 4:
        search_keyword = keyword + " news"

    f = Filters(
        start_date=start_date,
        end_date=end_date,
        num_records=100,
        keyword=search_keyword,
        domain="nytimes.com",
    )

    try:
        articles = gd.article_search(f)
    except ValueError as e:
        print(
            f"[ERROR] GDELT query failed for keyword='{keyword}' "
            f"(actual search='{search_keyword}'): {e}"
        )
        return pd.DataFrame()

    print(
        f"[DEBUG] GDELT returned {0 if articles is None else len(articles)} "
        f"rows for keyword='{keyword}' (search='{search_keyword}'), "
        f"{start_date}~{end_date}"
    )

    return articles


# =======================
# 2. Parse article full text
# =======================
def parse_text(article_df: pd.DataFrame, keyword: str):
    result = []
    for _, row in article_df.iterrows():
        url = row["url"]
        title = row["title"]
        date = row["seendate"]

        article = Article(url)
        try:
            article.download()
            article.parse()
        except Exception as e:
            print(f"[WARN] Failed to parse article: {url}, error={e}")
            continue

        text = article.text or ""
        print(f"[DEBUG] Parsed article '{title}' (len(text)={len(text)})")  # [CHANGED]

        result.append(
            {
                "title": title,
                "date": date,
                "text": text,
                "url": url,
                "keyword": keyword,
            }
        )
    return result


# =======================
# 3. GPT call helper
# =======================
def chatgpt_generate(query: str) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful financial news analysis assistant."},
        {"role": "user", "content": query},
    ]

    completion = openai_client.chat.completions.create(
        model=MODEL,
        messages=messages,
    )

    answer = completion.choices[0].message.content
    return answer


def prompting(news: str) -> dict:
    """
    Call GPT and return a dict with keys: category (list), summary (str), key_events (list).
    The model is instructed to return ONLY a single JSON object.
    """
    prompt = """
You are a financial news analysis assistant.

You are given a financial news article. Perform the following three tasks and return the result as a SINGLE JSON object.

Task #1:
Classify the article into one or more of the following categories.
If it does not fit any category, return an empty list [].

Allowed categories (exact strings):
- "Policy/Finance"
- "Bonds/Forex"
- "IB/Corporate"
- "Securities"
- "International News"
- "US Stocks"
- "Real Estate"

Task #2:
Summarize the article in at most 3 sentences in English.

Task #3:
Based on the article, generate related financial events.
You MUST create new event phrases that are relevant to the article (do NOT just copy the examples).
Examples of financial events: "New product launch", "M&A deal", "Product recall", "Embezzlement", "Owner risk", "Natural disaster", "Product defect", etc.

Output requirements (IMPORTANT):
- Output MUST be a single valid JSON object.
- Do NOT include any extra text before or after the JSON.
- Do NOT use code fences.
- Keys MUST be exactly: "category", "summary", "key_events".
- "category" MUST be a JSON array of strings.
- "summary" MUST be a JSON string.
- "key_events" MUST be a JSON array of strings.

Example of the ONLY allowed output shape (values are just examples):

{
  "category": ["International News", "Policy/Finance"],
  "summary": "....",
  "key_events": [
    "China's rapid nuclear expansion",
    "U.S. nuclear innovation initiatives"
  ]
}

Now, here is the article:

""" + news

    raw = chatgpt_generate(prompt)

    # 최대한 JSON 부분만 추출해서 파싱 시도
    try:
        # 1) 중괄호 블록만 추출 (혹시라도 모델이 앞뒤에 뭔가 붙였을 경우 대비)
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1:
            json_str = raw[start : end + 1]
        else:
            json_str = raw

        # 2) JSON 파싱
        answer_dict = json.loads(json_str)

        # 3) 최소 키 보정
        if "category" not in answer_dict or not isinstance(answer_dict["category"], list):
            answer_dict["category"] = []
        if "summary" not in answer_dict or not isinstance(answer_dict["summary"], str):
            answer_dict["summary"] = ""
        if "key_events" not in answer_dict or not isinstance(answer_dict["key_events"], list):
            answer_dict["key_events"] = []

    except Exception as e:
        print(f"[WARN] Failed to parse GPT JSON response: {e}, raw={raw}")
        answer_dict = {
            "category": [],
            "summary": "",
            "key_events": [],
        }

    return answer_dict



# =======================
# 4. Full pipeline
# =======================
def main():
    # Use up to (today - 1 day) to avoid any indexing lag
    today_utc = datetime.datetime.utcnow().date()
    end_date_dt = today_utc - datetime.timedelta(days=1)
    start_date_dt = end_date_dt - datetime.timedelta(days=30)  # last 30 days

    start_date = start_date_dt.strftime("%Y-%m-%d")
    end_date = end_date_dt.strftime("%Y-%m-%d")

    print(f"[INFO] Collecting US-related economic news for: {start_date} ~ {end_date}")

    keywords = [
        "inflation",
        "interest rates",
        "Federal Reserve",
        "unemployment",
        "GDP",
        "stock market",
        "real estate",
        "economy",
    ]

    total_list = []

    # 4-1. Fetch from GDELT + parse full text
    for keyword in keywords:
        print(f"[INFO] Fetching GDELT articles for keyword: {keyword}")
        df_articles = get_urls(keyword, start_date=start_date, end_date=end_date)

        if df_articles is None or df_articles.empty:
            print(f"[WARN] No articles found for keyword: {keyword}")
            continue

        parsed_list = parse_text(df_articles, keyword=keyword)
        print(
            f"[INFO] Parsed articles for keyword '{keyword}': "
            f"{len(parsed_list)} (before global deduplication)"
        )
        total_list.extend(parsed_list)

    # 4-2. Deduplicate by URL
    unique_dict = {item["url"]: item for item in total_list}
    unique_list = list(unique_dict.values())

    print(
        f"[INFO] Total collected articles: {len(total_list)} / "
        f"after URL deduplication: {len(unique_list)}"
    )

    if len(unique_list) == 0:
        print("[WARN] No articles collected. Please check GDELT filters or network connectivity.")
        print(f"[INFO] Document count AFTER pipeline: {collection.count_documents({})}")
        return

    # 4-3. GPT analysis + MongoDB insert
    inserted_count = 0  # [CHANGED]

    for idx, item in enumerate(unique_list, start=1):
        print(f"[INFO] Requesting ChatGPT analysis: {idx}/{len(unique_list)} - {item['title']}")

        news_text = item["text"]
        text_len = len(news_text.strip())
        print(f"[DEBUG] Article text length = {text_len}")  # [CHANGED]

        # [CHANGED] 너무 짧아도 일단 GPT 시도 (필요하면 여기서만 continue)
        if text_len < 50:
            print("[WARN] Article body extremely short, but will still try to process.")

        # GPT summarization (실패해도 prompting()에서 기본 dict로 반환)
        try:
            answer_dict = prompting(news_text)
        except Exception as e:
            print(f"[WARN] GPT call failed completely: {e}")
            answer_dict = {
                "category": [],
                "summary": "",
                "key_events": [],
            }

        # Parse date
        raw_date = str(item["date"])
        try:
            gdelt_dt = datetime.datetime.strptime(raw_date, "%Y%m%dT%H%M%SZ")
            formatted_date = gdelt_dt.strftime("%Y-%m-%d")
        except Exception as e:
            print(f"[WARN] Date parsing failed: {raw_date}, error={e}")
            formatted_date = None

        doc = {
            "company_name": None,
            "date": formatted_date,
            "category": answer_dict.get("category"),
            "summary": answer_dict.get("summary"),
            "key_events": answer_dict.get("key_events"),
            "original_title": item["title"],
            "original_url": item["url"],
            "keyword": item["keyword"],
            "full_text": news_text,
            "created_at": datetime.datetime.utcnow(),
        }

        collection.insert_one(doc)
        inserted_count += 1
        print(f"[INFO] Inserted document into MongoDB (#{inserted_count})")

        time.sleep(1)

    print(f"[INFO] Total inserted documents in this run: {inserted_count}")
    print(f"[INFO] Document count AFTER pipeline: {collection.count_documents({})}")


if __name__ == "__main__":
    main()
