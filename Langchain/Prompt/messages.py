from langchain_openai import AzureChatOpenAI
import os
from langchain_core.prompts import PromptTemplate,load_prompt
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage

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

messages=[
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content="Tell me about langchain")
]

result=chatmodel.invoke(messages)
messages.append(AIMessage(content=result.content))
print(messages)