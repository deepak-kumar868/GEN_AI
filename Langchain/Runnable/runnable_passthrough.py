from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence,RunnableParallel,RunnablePassthrough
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
    template="Generate joke on topic: {topic}",
    input_variables=['topic']
)

prompt2=PromptTemplate(
    template="Explain me this joke : {joke}",
    input_variables=['topic']
)

parser=StrOutputParser()

joke_gen_chain=prompt1|chatmodel|parser

parallel_chain=RunnableParallel({
    'joke':RunnablePassthrough(),
    'explaination':RunnableSequence(prompt2,chatmodel,parser)
})

final_chain=joke_gen_chain|parallel_chain
resutlt=final_chain.invoke({'topic':'cricket'})
print(resutlt)


