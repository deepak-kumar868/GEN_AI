from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

from dotenv import load_dotenv
load_dotenv()

llm=HuggingFacePipeline(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task='text-genertion'
)

model=ChatHuggingFace(llm=llm)
result=model.invoke("What is capital city of india")
print(result)