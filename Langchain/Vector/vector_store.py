from sentence_transformers import SentenceTransformer

from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
import os
from langchain.schema import Document

file_path=os.path.abspath('dl-curriculum.pdf')
loader=PyPDFLoader(file_path)
docs=loader.load()

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

docs=text_splitter.split_documents(docs)

vector_store=Chroma(
    embedding_function=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
    persist_directory='chromadb',
    collection_name='sample'
)

# vector_store.add_documents(docs)

vector_store.get(include=['embeddings','documents','metadatas'])

result=vector_store.similarity_search(
    query="Give me last five topic",
    k=2
)
# print(result)

result1=vector_store.similarity_search_with_score(
    query="Give me last five topic",
    k=2
)
# print(result1)

print(docs[1])



#Update document
updated_docs1=Document(
    page_content="Hi my name is deepak kumar",
    metadata={'producer': 'Skia/PDF m131 Google Docs Renderer', 'creator': 'PyPDF', 'creationdate': '', 'title': 'Deep Learning Curriculum', 'source': 'C:\\Users\\DEEPAKUM\\OneDrive - Capgemini\\Desktop\\GEN_AI\\dl-curriculum.pdf', 'total_pages': 23, 'page': 0, 'page_label': '1'}
)
vector_store.update_document(document_id='a12f8687-b3fc-4c7d-8905-534c94061086',document=updated_docs1)

result2=vector_store.similarity_search_with_score(
    query="What is my name",
    k=2
)

print(result2)

vector_store.delete(ids=['132c2c7e-f866-44a4-8dac-b62d98cf69a7'])