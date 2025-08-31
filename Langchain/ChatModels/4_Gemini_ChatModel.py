from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
load_dotenv()

chatmodel=ChatGoogleGenerativeAI(model="gemini-1.5-pro")
result=chatmodel.invoke("What is the capital city of india")
print(result.content)