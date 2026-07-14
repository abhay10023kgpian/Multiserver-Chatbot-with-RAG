
from langgraph.graph import StateGraph, START, END
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import os

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

load_dotenv()


import httpx
http_client = httpx.Client(verify=False)
def chat_node(state: ChatState):
    llm = AzureChatOpenAI(
        http_client=http_client,
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )
    
    messages = state['messages']
    response = llm.invoke(messages)
    state['messages'] = [AIMessage(content=response.content)]
    return {'messages': [response]}



 
initial_state = {
        'messages': [HumanMessage(content="are you under teh water")]
    }

checkpointer = MemorySaver()
graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot0 = graph.compile()
chatbot = graph.compile(checkpointer=checkpointer)
chatbot0.invoke(initial_state)['messages'][-1].content



