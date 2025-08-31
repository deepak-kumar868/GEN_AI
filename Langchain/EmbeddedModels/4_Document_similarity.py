from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model=SentenceTransformer("all-MiniLM-L6-v2")
documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query="Tell me about bumrah"

docs_embedding=model.encode(documents)
query_embedding=model.encode(query)

similarities_score=cosine_similarity([query_embedding],docs_embedding)
scores=similarities_score[0]

# print(sorted(list(enumerate(scores)),key=lambda x:x[1]))

# index,score=sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]
index=scores.argmax()

print(query)
print(documents[index])
