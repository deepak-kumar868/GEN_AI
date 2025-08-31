from langgraph.graph import StateGraph,MessagesState,END,START
from typing import Annotated,Literal,TypedDict
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()

from langchain_openai import AzureChatOpenAI
import os

OPENAI_API_VERSION = os.getenv("OPENAI_API_VERSION")
OPENAI_ENDPOINT = os.getenv("OPENAI_API_BASE")

#---------------# LLM INITIALIZATION #---------------#
chatmodel = AzureChatOpenAI(
    deployment_name='gpt-4o-mini',
    model_name='gpt-4o-mini',
    api_version=OPENAI_API_VERSION,
    azure_endpoint=OPENAI_ENDPOINT,
    streaming=True
)

class chatbot:
    def __init__(self):
        self.llm=chatmodel

    def call_tool(self):
        tool = TavilySearchResults(max_results=2)
        tools = [tool] 
        self.tool_node=ToolNode(tools)
        self.llm_with_tools=self.llm.bind_tools(tools) 

    def call_model(self,state:MessagesState):
        message=state['messages']
        response=self.llm_with_tools.invoke(message)
        return {'messages':[response]}
    
    def router(self,state:MessagesState):
        message=state['messages']
        last_message=message[-1]
        if last_message.tool_calls:
            return 'tools'
        return END 

    def __call__(self):
        self.call_tool()
        workflow=StateGraph(MessagesState)
        workflow.add_node('agent',self.call_model)   
        workflow.add_node('tool',self.tool_node)
        workflow.add_edge('agent','tool')
        workflow.add_edge('tool','agent')
        workflow.add_edge(START,'agent')
        workflow.add_edge('agent',END)
        workflow.add_conditional_edges('agent',self.router,{'tools':'tool',END:END})
        self.app=workflow.compile()
        return self.app
    
if __name__=="__main__":
    mybot=chatbot()
    workflow=mybot()
    response=workflow.invoke({"messages": ["who is a current prime minister of USA?"]})
    print(response['messages'][-1].content)