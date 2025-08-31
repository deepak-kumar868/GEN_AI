from langchain_openai import AzureChatOpenAI
import os
from pydantic import BaseModel,Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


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
    streaming=False
)

template1="Write the detailed report on {topic}"
prompt_template1=PromptTemplate(
    template=template1,
    input_variables=['topic']
)


template2="Write five line summary on following {text}"
prompt_template2=PromptTemplate(
    template=template2,
    input_variables=['text']
)

parser=StrOutputParser()
chain=prompt_template1|chatmodel|parser|prompt_template2|chatmodel|parser
result=chain.invoke({'topic':'black hole'})
print(result)