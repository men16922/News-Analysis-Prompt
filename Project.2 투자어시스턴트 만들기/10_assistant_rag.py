from langchain_community.retrievers import BM25Retriever
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.retrievers import EnsembleRetriever
from openai import OpenAI
from pykrx import stock
from datetime import datetime
import ast
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

# ==============================
# 1. OpenAI 클라이언트 & 모델 설정
# ==============================
client = OpenAI(api_key=api_key)
MODEL = "gpt-4o"


# ==============================
# 2. 예시 데이터 정의
# ==============================
data = [
    {
        "기업명": "삼성전자",
        "날짜": "2024-03-02",
        "문서 카테고리": "인수합병",
        "요약": "삼성전자가 HVAC(냉난방공조) 사업 인수를 타진 중이며, 이는 기존 가전 사업의 약점 보완을 목적으로 한다.",
        "주요 이벤트": ["기업 인수합병"]
    },
    {
        "기업명": "삼성전자",
        "날짜": "2024-03-24",
        "문서 카테고리": "인수합병",
        "요약": "테스트 하나 둘 셋",
        "주요 이벤트": ["신제품 출시"]
    },
    {
        "기업명": "현대차",
        "날짜": "2024-04-02",
        "문서 카테고리": "인수합병",
        "요약": "삼성전자가 HVAC(냉난방공조) 사업 인수를 타진 중이며, 이는 기존 가전 사업의 약점 보완을 목적으로 한다.",
        "주요 이벤트": ["기업 인수합병", "신제품 출시"]
    },
]

# 요약 텍스트만 추출
doc_list = [item["요약"] for item in data]


# ==============================
# 3. BM25 Retriever (키워드 기반)
# ==============================
bm25_retriever = BM25Retriever.from_texts(
    doc_list,
    metadatas=[{"source": i} for i in range(len(data))]
)
bm25_retriever.k = 1  # 상위 1개 문서만


# ==============================
# 4. FAISS + 임베딩 기반 Retriever
# ==============================
embedding = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

faiss_vectorstore = FAISS.from_texts(
    doc_list,
    embedding,
    metadatas=[{"source": i} for i in range(len(data))]
)

faiss_retriever = faiss_vectorstore.as_retriever(
    search_kwargs={"k": 1}
)


# ==============================
# 5. Ensemble Retriever (BM25 + FAISS 결합)
# ==============================
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, faiss_retriever],
    weights=[0.2, 0.8]  # 의미 기반 검색에 가중치 더 높게
)


# ==============================
# 6. 공통 LLM 호출 함수
# ==============================
def chatgpt_generate(query: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": query
        }
    ]
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages
    )
    return response.choices[0].message.content


# ==============================
# 7. 뉴스 검색 함수 (Ensemble RAG)
# ==============================
def search(query: str):
    return ensemble_retriever.invoke(query)


# ==============================
# 8. 1차 체인: 질문에서 기업명 → 티커 추출
# ==============================
def extract_company_tickers(query: str):
    """
    질문에 등장하는 기업명을 기반으로
    {'삼성전자': '005930', '현대차': '005380'} 형식의 dict 문자열을 LLM으로부터 받아 파싱.

    기업명이 없다면 0만 출력하도록 유도.
    """
    prompt = """아래 질문에 한국 주식 시장(KOSPI, KOSDAQ)에 상장된 기업명이 포함되어 있다면,
해당 기업명과 종목코드(ticker)를 파이썬 딕셔너리 형태로만 출력하시오.

반드시 아래 형식을 지키시오.
- 출력 형식: {'기업명1': '티커1', '기업명2': '티커2'}
- 여러 개의 기업이 포함되어 있으면 모두 포함하시오.
- 질문에 상장 기업명이 전혀 포함되어 있지 않으면 0만 출력하시오.
- 설명, 주석, 추가 텍스트는 절대 출력하지 마시오.

예시 출력:
{'삼성전자': '005930'}
또는
{'삼성전자': '005930', '현대차': '005380'}
또는
0

질문: """ + query

    raw_answer = chatgpt_generate(prompt).strip()

    # 기업명이 없는 경우
    if raw_answer == "0":
        return {}

    # 가능한 경우에만 dict로 파싱
    try:
        parsed = ast.literal_eval(raw_answer)
        if isinstance(parsed, dict):
            return parsed
        else:
            return {}
    except Exception:
        # 파싱 실패 시 빈 dict 반환
        return {}


# ==============================
# 9. RAG 프롬프트 구성 + 답변 생성
# ==============================
def prompt_and_generate(query: str, docs, price):
    prompt = f"""아래 질문을 기반으로 검색된 뉴스를 참고하여 질문에 대한 답변을 생성하시오.
질문과 가장 적절한 뉴스에서 등장한 이벤트까지 함께 설명하시오.
또한 답변 마지막에 오늘의 종가 정보를 자연스럽게 포함시키시오.

오늘의 종가: {price}

질문: {query}
"""

    for i, doc in enumerate(docs, start=1):
        prompt += f"\n뉴스{i}\n"
        prompt += f"요약: {doc.page_content}\n"
        idx = doc.metadata["source"]
        prompt += f"카테고리: {data[idx]['문서 카테고리']}\n"
        prompt += f"이벤트: {data[idx]['주요 이벤트']}\n"

    # 디버깅용 프롬프트 출력
    print("===== 최종 프롬프트 =====")
    print(prompt)
    print("===== 프롬프트 끝 =====")

    answer = chatgpt_generate(prompt)
    return answer


# ==============================
# 10. 메인 실행 흐름
# ==============================
if __name__ == "__main__":
    query = "삼성전자가 인수하는 기업은?"

    # 1차 체인: 질문에서 기업명 → 티커 추출
    company_dict = extract_company_tickers(query)
    print("추출된 기업/티커:", company_dict)

    # 티커가 하나도 없을 경우
    if not company_dict:
        price_info = "오늘 종가 정보를 찾을 수 없습니다."
    else:
        # 여기서는 첫 번째 기업만 사용
        tickers = list(company_dict.values())
        ticker = tickers[0]

        today = datetime.today().strftime("%Y%m%d")
        prices = stock.get_market_ohlcv(today, today, ticker)

        if prices is not None and len(prices) > 0:
            # pykrx 컬럼: 시가, 고가, 저가, 종가, ...
            close_price = prices["종가"].iloc[0]
            price_info = f"{list(company_dict.keys())[0]}({ticker})의 오늘 종가: {close_price}원"
        else:
            price_info = "오늘 종가 데이터를 찾을 수 없습니다."

    # 2차 체인: RAG 검색
    retrieved_docs = list(search(query))

    # 3차 체인: 검색된 문서 + 종가 정보로 최종 답변 생성
    final_answer = prompt_and_generate(query, retrieved_docs, price_info)
    print("\n===== LLM 응답 =====")
    print(final_answer)
