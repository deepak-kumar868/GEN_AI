from langchain_openai import AzureChatOpenAI
import os
from pydantic import BaseModel,Field
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser,ResponseSchema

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

schema=[
    ResponseSchema(name='fact_1',description='fact_1 of the topic'),
    ResponseSchema(name='fact_2',description='fact_2 of the topic'),
    ResponseSchema(name='fact_3',description='fact_3 of the topic')
]

parser=StructuredOutputParser.from_response_schemas(schema)

template=PromptTemplate(
    template="Give 3 fact about topic  \n {format_instruction}",
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions}
)


chain=template|chatmodel|parser
result = chain.invoke({'topic':'black hole'})
print(result)
