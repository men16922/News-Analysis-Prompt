from langchain_community.retrievers import BM25Retriever
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.retrievers import EnsembleRetriever
from openai import OpenAI
from dotenv import load_dotenv
import os


# ==============================
# 1. 환경 변수 및 OpenAI 클라이언트 설정
# ==============================
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
model = "gpt-4o"

if not api_key:
    raise ValueError("OPENAI_API_KEY가 .env에 설정되어 있지 않습니다.")

# OpenAI Python SDK v1 방식: 키워드 인자로 api_key 전달
client = OpenAI(api_key=api_key)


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

# 요약만 떼어서 검색 대상 문서 리스트 구성
doc_list = [item["요약"] for item in data]


# ==============================
# 3. BM25 Retriever 설정 (키워드 기반)
# ==============================
bm25_retriever = BM25Retriever.from_texts(
    doc_list,
    metadatas=[{"source": i} for i in range(len(data))]
)
bm25_retriever.k = 1  # 상위 1개만


# ==============================
# 4. FAISS + 임베딩 기반 Retriever 설정
# ==============================
# OpenAIEmbeddings는 .env의 OPENAI_API_KEY를 자동으로 사용하므로
# 굳이 api_key를 직접 넘기지 않아도 됨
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
    weights=[0.2, 0.8]  # FAISS 쪽에 더 높은 가중치
)


# ==============================
# 6. 검색 함수
# ==============================
def search(query: str):
    ensemble_docs = ensemble_retriever.invoke(query)
    return ensemble_docs


# ==============================
# 7. LLM 호출 함수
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
    response = client.chat.completions.create(model=model, messages=messages)
    answer = response.choices[0].message.content
    return answer


# ==============================
# 8. RAG 프롬프트 구성 + 답변 생성
# ==============================
def prompt_and_generate(query: str, docs):
    prompt = f"""아래 질문을 기반으로 검색된 뉴스를 참고하여 질문에 대한 답변을 생성하시오. 질문과 가장 적절한 뉴스에서 등장한 이벤트까지 출력하시오. 

질문: {query}
"""
    for i in range(len(docs)):
        prompt += f"\n뉴스{i+1}\n"
        prompt += f"요약: {docs[i].page_content}\n"
        idx = docs[i].metadata["source"]
        prompt += f"카테고리: {data[idx]['문서 카테고리']}\n"
        prompt += f"이벤트: {data[idx]['주요 이벤트']}\n"

    print("===== 최종 프롬프트 =====")
    print(prompt)
    print("===== 프롬프트 끝 =====")

    answer = chatgpt_generate(prompt)
    return answer


# ==============================
# 9. 실행 예시
# ==============================
if __name__ == "__main__":
    query = "삼성전자가 인수하는 기업은?"
    retrieved = search(query)  # Document 리스트
    answer = prompt_and_generate(query, retrieved)
    print("\n===== LLM 응답 =====")
    print(answer)
