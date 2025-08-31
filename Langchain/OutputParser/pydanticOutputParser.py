from langchain_openai import AzureChatOpenAI
import os
from pydantic import BaseModel,Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser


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

class Person(BaseModel):
    name:str=Field(description="Name of the person")
    age:str=Field(description="Age of the person")
    city:str=Field(description="Name of the city the person belongs to")

parser=PydanticOutputParser(pydantic_object=Person)

template=PromptTemplate(
    template="Generate the name,age and city of a ficional {Nationality} person \n {fromat_instruction}",
    input_variables=['Nationality'],
    partial_variables={'fromat_instruction':parser.get_format_instructions()}
)

chain=template|chatmodel|parser
result=chain.invoke({'Nationality':'Indian'})
print(result)