from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()


# Initialize the model with a smaller, definitely available model
llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",  # Changed to a smaller, commonly available model
    task="text-generation",      # Changed task type for this model
)

model = ChatHuggingFace(llm=llm)
result = model.invoke("What is the capital city of india")
print(result)