from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence,RunnableParallel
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
    template="Generate tweet on topic: {topic}",
    input_variables=['topic']
)

prompt2=PromptTemplate(
    template="Generate Linkedin post on topic : {topic}",
    input_variables=['topic']
)

parser=StrOutputParser()

parallel_chain=RunnableParallel({
    'tweet':RunnableSequence(prompt1,chatmodel,parser),
    'linkedin':RunnableSequence(prompt1,chatmodel,parser)
})

resutlt=parallel_chain.invoke({'topic':'AI'})
print(resutlt)


