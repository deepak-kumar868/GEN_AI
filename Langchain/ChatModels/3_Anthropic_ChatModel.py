from langchain_anthropic import ChatAnthropic

from dotenv import load_dotenv
load_dotenv()

chatmodel=ChatAnthropic(model="claude-3-5-sonnet-20241002")
result=chatmodel.invoke("What is the capital city of india")
print(result.content)