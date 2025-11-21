# 08_rag_llm.py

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
if not api_key:
    raise ValueError("OPENAI_API_KEY가 .env에 설정되어 있지 않습니다.")

# OpenAI SDK v1 스타일: 반드시 키워드 인자로 api_key 전달
client = OpenAI(api_key=api_key)
model = "gpt-4o"


# ==============================
# 2. 예시 문서 정의
# ==============================
doc_list = [
    "우리나라는 2022년에 코로나가 유행했다.",
    "우리나라 2024년 GDP 전망은 3.0%이다.",
    "우리나라는 2022년 국내총생산 중 연구개발 예산은 약 5%이다.",
    "삼성전자 2024년 1분기 매출액은 약 7조원으로 잠정 추청됩니다.",
    "2024년 7월 19일 삼성전자 주가는 64,500원입니다."
]


# ==============================
# 3. BM25 Retriever 설정
# ==============================
bm25_retriever = BM25Retriever.from_texts(
    doc_list,
    metadatas=[{"source": 1}] * len(doc_list)
)
bm25_retriever.k = 1  # 상위 1개 문서만 검색


# ==============================
# 4. FAISS + Embedding Retriever 설정
# ==============================
# OpenAIEmbeddings도 키워드 인자로 api_key 전달
embedding = OpenAIEmbeddings(
    api_key=api_key,
    model="text-embedding-3-small"  # 필요시 다른 임베딩 모델로 변경 가능
)

faiss_vectorstore = FAISS.from_texts(
    doc_list,
    embedding,
    metadatas=[{"source": 1}] * len(doc_list)
)

faiss_retriever = faiss_vectorstore.as_retriever(
    search_kwargs={"k": 1}  # 상위 1개
)


# ==============================
# 5. Ensemble Retriever 설정 (BM25 + FAISS)
# ==============================
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, faiss_retriever],
    weights=[0.2, 0.8]  # 벡터 검색 가중치를 더 크게
)


# ==============================
# 6. 검색 함수
# ==============================
def search(query: str):
    """
    EnsembleRetriever를 사용해 질의에 해당하는 문서를 검색.
    반환값: langchain.schema.Document 객체 리스트
    """
    ensemble_docs = ensemble_retriever.invoke(query)
    return ensemble_docs


# ==============================
# 7. LLM 호출 함수
# ==============================
def chatgpt_generate(query: str) -> str:
    """
    OpenAI Chat Completions API를 호출하여 답변 생성.
    """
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
        model=model,
        messages=messages
    )
    answer = response.choices[0].message.content
    return answer


# ==============================
# 8. RAG 프롬프트 생성 + LLM 호출
# ==============================
def prompt_and_generate(query: str, docs: list[str]) -> str:
    """
    검색된 문서 리스트(docs)를 기반으로 RAG 프롬프트를 만들고
    chatgpt_generate를 통해 최종 답변을 생성.
    """
    prompt = f"""아래 질문을 기반으로 검색된 문서를 참고하여 질문에 대한 답변을 생성하시오.

질문: {query}
"""
    for i, d in enumerate(docs, start=1):
        prompt += f"\n문서{i}: {d}"

    # 디버깅용: 실제 프롬프트 확인하고 싶으면 주석 해제
    # print("=== 최종 프롬프트 ===")
    # print(prompt)

    answer = chatgpt_generate(prompt)
    return answer


# ==============================
# 9. 실행 예시
# ==============================
if __name__ == "__main__":
    query = "삼성전자의 올해 매출액은?"

    # 1) 검색 수행 (Document 객체 리스트)
    retrieved_docs = search(query)

    # 2) page_content만 뽑아서 문자열 리스트로 변환
    retrieved_texts = [doc.page_content for doc in retrieved_docs]

    # 3) 프롬프트 구성 후 LLM 호출
    answer = prompt_and_generate(query, retrieved_texts)

    print("=== 검색된 문서 ===")
    for i, t in enumerate(retrieved_texts, start=1):
        print(f"[문서{i}] {t}")

    print("\n=== LLM 응답 ===")
    print(answer)
