from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from langchain.schema.runnable import RunnableParallel,RunnableBranch,RunnableLambda
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from typing import Literal

parser=StrOutputParser()

class Feedback(BaseModel):
    sentiment:Literal['positive','negative']=Field(description="Give the sentiment of the feedback")

parser2=PydanticOutputParser(pydantic_object=Feedback)    

prompt1=PromptTemplate(
    template="Provide the feedback positive or negative for feedback : {feedback}\n {format_instruction}",
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)


prompt2=PromptTemplate(
    template="write the appropriate response to this positive feedback: {feedback}",
    input_variables=['feedback']
)

prompt3=PromptTemplate(
    template="write the appropriate response to this negative feedback: {feedback}",
    input_variables=['feedback']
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

classifier_chain=prompt1|model|parser2

branch_chain=RunnableBranch(
    (lambda x:x.sentiment=='positive',prompt2|model|parser),
    (lambda x:x.sentiment=='negative',prompt3|model|parser),
    RunnableLambda(lambda x:"could not find sentiment")
    
)

chain=classifier_chain|branch_chain
result=chain.invoke({'feedback':'This is terrible phone'})
print(result)
chain.get_graph().print_ascii()