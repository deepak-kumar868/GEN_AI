from langchain_core.prompts import ChatPromptTemplate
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

chatprompttemplate=ChatPromptTemplate([
    ('system','you are helpful {domain} expert'),
    ('human','explain in simple terms, what is {topic}')]
)

prompt=chatprompttemplate.format(domain='cricket',topic='dusra')
result=chatmodel.invoke(prompt)
print(result.content)