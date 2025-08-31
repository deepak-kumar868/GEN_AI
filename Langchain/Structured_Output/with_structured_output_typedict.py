from langchain_openai import AzureChatOpenAI
import os
from typing import TypedDict,Annotated,Optional,Literal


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

class Review(TypedDict):
    key_themes:Annotated[str,"write down all the key themes discussed in the review in a list"]
    summary:Annotated[str,"A brief summary of review"]
    sentiment:Annotated[Literal['pos','neg'],"Sentiment of reivew either positive, negative or neutral"]
    pros:Annotated[Optional[list[str]],"write down all the pros inside the list"]
    cons:Annotated[Optional[list[str]],"write down all the cons inside the list"]

structured_model=chatmodel.with_structured_output(Review)  

result=structured_model.invoke("The Samsung Galaxy S25 Ultra is a powerhouse flagship phone with a stunning AMOLED display and top-tier performance. Its 200MP camera captures incredible detail, and AI features enhance productivity and creativity. Though pricey, it's ideal for users seeking the best Android experience in 2025.")
print(result)