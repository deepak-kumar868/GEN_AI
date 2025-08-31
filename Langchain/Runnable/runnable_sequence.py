from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence
import os

OPENAI_API_VERSION = os.getenv("OPENAI_API_VERSION")
OPENAI_ENDPOINT = os.getenv("OPENAI_API_BASE")

#---------------# LLM INITIALIZATION #---------------#
chatmodel = AzureChatOpenAI(
    deployment_name='gpt-4o-mini',
    model_name='gpt-4o-mini',
    api_version=OPENAI_API_VERSION,
    azure_endpoint=OPENAI_ENDPOINT,
    streaming=False
)

prompt1=PromptTemplate(
    template="Write a joke on topic: {topic}",
    input_variables=['topic']
)

prompt2=PromptTemplate(
    template="Explain me this joke : {joke}",
    input_variables=['joke']
)

parser=StrOutputParser()

chain=RunnableSequence(prompt1,chatmodel,parser,prompt2,chatmodel,parser)
resutlt=chain.invoke({'topic':'AI'})
print(resutlt)


