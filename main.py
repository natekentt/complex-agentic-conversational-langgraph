from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

llm = init_chat_model(
    "anthropic:claude-3-5-sonnet-latest"  # change to ollama
)


class State(TypedDict):
    # use add_messages to add messages to list each time [type, how to modify type]
    messages: Annotated[list, add_messages]


graph_builder = StateGraph(State)

# takes in state, and return next/modified state


def chatbot(state: State):
    # sends current state of messages to the LLM
    # and adds it to the state, so whatever the new message
    # is that the LLM adds will be part of the updated state
    return {"messages": [llm.invoke(state["messages"])]}


# must add the chatbot node and point to function
graph_builder.add_node("chatbot", chatbot)

# must have a start and end node
graph_builder.add_edge(START, "end_key": "chatbot")
graph_builder.add_edge("start_key": "chatbot", END)
