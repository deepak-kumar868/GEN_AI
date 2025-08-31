from langchain_openai import AzureChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
import os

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

prompt=PromptTemplate(
    template="Summarize this text : {poem}",
    input_variables=['poem']
)

file_path = os.path.abspath("cricket.txt")
loader=TextLoader(file_path,encoding='utf-8')
docs=loader.load()
print(docs[0])
parser=StrOutputParser()
chain=prompt|chatmodel|parser
result=chain.invoke({'poem':docs[0].page_content})
print(result)