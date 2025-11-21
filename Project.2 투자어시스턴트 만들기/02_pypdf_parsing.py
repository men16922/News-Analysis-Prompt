from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("/Users/men1692/Desktop/Study/News-Analysis-Prompt/Project.2 투자어시스턴트 만들기/bok_sample.pdf")
pages = loader.load_and_split()

text = pages[0].page_content
print(text)