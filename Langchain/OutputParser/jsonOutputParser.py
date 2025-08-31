from langchain_openai import AzureChatOpenAI
import os
from pydantic import BaseModel,Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser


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
parser=JsonOutputParser()

template="Give me the name, age and city of fictional person \n {format_instruction}"
prompt_template=PromptTemplate(
    template=template,
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)


chain=prompt_template|chatmodel|parser
result=chain.invoke({})
print(result)