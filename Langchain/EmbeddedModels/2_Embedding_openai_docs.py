from langchain_openai import OpenAIEmbeddings
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv()

# embedding=OpenAIEmbeddings(model='text-embedding-3-large',dimensions=32)
model = SentenceTransformer('all-MiniLM-L12-v2')
documents=[
    "Delhi is capital of india",
    "Kolkata is captial of west bengal",
    "Chennai is capital of Tamil nandu"
]
# result = embedding.embed_documents(documents)
result=model.encode(str(documents))
print(result)