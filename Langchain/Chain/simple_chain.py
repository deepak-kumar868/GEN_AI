from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

prompt=PromptTemplate(
    template="Generate 5 interesting thing about {topic}",
    input_variables=['topic']
)

OPENAI_API_VERSION = os.getenv("OPENAI_API_VERSION")
OPENAI_ENDPOINT = os.getenv("OPENAI_API_BASE")

#---------------# LLM INITIALIZATION #---------------#
model = AzureChatOpenAI(
    deployment_name='gpt-4o-mini',
    model_name='gpt-4o-mini',
    api_version=OPENAI_API_VERSION,
    azure_endpoint=OPENAI_ENDPOINT,
    streaming=False
)
parser=StrOutputParser()

chain=prompt|model|parser

result=chain.invoke({'topic':'black hole'})
print(result)

chain.get_graph().print_ascii()