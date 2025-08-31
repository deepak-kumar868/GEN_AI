from langchain_openai import AzureChatOpenAI
import os
from langchain_core.prompts import PromptTemplate,load_prompt
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage

from dotenv import load_dotenv
load_dotenv()

OPENAI_API_VERSION = os.getenv("OPENAI_API_VERSION")
OPENAI_ENDPOINT = os.getenv("OPENAI_API_BASE")

#---------------# LLM INITIALIZATION #---------------#
chatmodel = AzureChatOpenAI(
    deployment_name='gpt-4o-mini',
    model_name='gpt-4o-mini',
    api_version=OPENAI_API_VERSION,
    azure_endpoint=OPENAI_ENDPOINT,
    streaming=True
)
chat_history=[SystemMessage(content="You are a helpful AI Assistant")]
while True:
    user_input=input("You: ")
    chat_history.append(HumanMessage(content=user_input))
    if user_input.lower()=='exit':
        break
    result=chatmodel.invoke(chat_history)
    chat_history.append(result.content)
    print(f"AI: {result.content}")