from dotenv import load_dotenv
import os
from openai import OpenAI
from gdeltdoc import GdeltDoc, Filters
from newspaper import Article

# 1. 환경변수(.env) 로드
load_dotenv()

# 2. OpenAI 클라이언트 생성
#   - OPENAI_API_KEY는 .env에 있어야 함
#   - 예: OPENAI_API_KEY=sk-xxxx...
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")

client = OpenAI(api_key=api_key)

# 사용할 모델
model = "gpt-4o-mini"

# GDELT 객체
gd = GdeltDoc()


def chatgpt_generate(query: str) -> str:
    """
    입력된 query를 ChatGPT에 전달하고, 응답 텍스트를 반환한다.
    (OpenAI Python SDK v1.x 스타일)
    """
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": query},
    ]

    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        # 필요하면 temperature, max_tokens 등 추가 가능
        # temperature=0.2,
    )

    # v1.x에서는 message가 객체이므로 .content 로 접근
    answer = completion.choices[0].message.content
    return answer


def get_url(keyword: str):
    """
    GDELT에서 특정 키워드/기간/도메인/국가에 해당하는 뉴스 목록 조회.
    반환값: pandas.DataFrame (url, title 등 포함)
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
    GDELT 검색 결과 DataFrame에서 각 URL의 뉴스 본문을 크롤링해 리스트로 반환.
    """
    urls = df["url"]
    texts = []

    for url in urls:
        try:
            article = Article(url)
            article.download()
            article.parse()
            texts.append(article.text)
        except Exception as e:
            # 크롤링 실패한 경우는 스킵
            print(f"[WARN] 기사 크롤링 실패: {url} ({e})")
            continue

    return texts


prompt = '''
아래 뉴스에서 기업명을 모두 추출하고, 기업에 해당하는 감성을 분석하시오.
각 감성에 스코어링을 하시오. 각 스코어의 합은 1이 되어야 합니다.
소수점 첫번째까지만 생성하세요.
출력포맷은 리스트이며 반드시 다음과 같아야 함.
[{"organization": <기업명>, "positive": 0~1, "negative": 0~1, "neutral": 0~1}, ...]
뉴스: '''


if __name__ == "__main__":
    result = []
    orgs = ["microsoft", "apple"]

    for org in orgs:
        print(f"[INFO] GDELT 기사 수집: {org}")
        df = get_url(org)
        texts = url_crawling(df)

        print(f"[INFO] 수집된 기사 수: {len(texts)}")

        for idx, text in enumerate(texts, start=1):
            print(f"[INFO] ChatGPT 감성 분석 요청: {org} 기사 {idx}/{len(texts)}")
            answer = chatgpt_generate(prompt + text)
            # answer는 문자열(JSON 같은 형태)이고, 원래 코드처럼 eval 사용
            # (추후 json.loads로 바꾸는 것이 더 안전)
            try:
                parsed = eval(answer)
            except Exception as e:
                print(f"[WARN] eval 실패, 원본 응답 출력: {e}")
                parsed = answer
            result.append(parsed)

    print(result)
