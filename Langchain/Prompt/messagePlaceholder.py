from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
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

chat_history=[]
with open('chat_history.txt') as ch:
    chat_history.extend(ch.readlines())


chat_template=ChatPromptTemplate([
    ('system','you are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])

prompt = chat_template.format(chat_history=chat_history,query="what is the current status")
result =chatmodel.invoke(prompt)

###Alternative appraoch
# chain=chat_template|chatmodel
# result = chain.invoke({
#     'chat_history':chat_history,
#     'query':"what is the status"
# })

print(result.content)