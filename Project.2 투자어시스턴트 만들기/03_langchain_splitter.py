from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter

loader = PyPDFLoader("/Users/men1692/Desktop/Study/News-Analysis-Prompt/Project.2 투자어시스턴트 만들기/bok_sample.pdf")
pages = loader.load_and_split()

text = pages[0].page_content

text_splitter = CharacterTextSplitter(
    separator=' .\n',
    chunk_size=500,
    chunk_overlap=100,
    length_function=len
)

texts = text_splitter.split_text(text)

print(texts[0])
print(len(texts[0]))
print(len(texts))