from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda,RunnableBranch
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
    template="Generate detailed report on topic: {topic}",
    input_variables=['topic']
)

prompt2=PromptTemplate(
    template="Write the summary of the following text : {text}",
    input_variables=['text']
)

parser=StrOutputParser()

report_gen_chain=prompt1|chatmodel|parser

branch_chain=RunnableBranch(
    (lambda x:len(x.split())>300,RunnableSequence(prompt2,chatmodel,parser)),
    RunnablePassthrough()
)

final_chain=report_gen_chain|branch_chain
resutlt=final_chain.invoke({'topic':'cricket'})
print(resutlt)


