import sys
import os 
from pprint import pprint


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from langchain.tools import tool
from utils.web_utils import fetch_web_content
from utils.llm_utils import llm_picker
from models.agent_schemas import MainAgent_Schema
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from agents.webber_agent import webber_agent
from agents.datalake_agent import datalake_agent
from agents.analyst_agent import analyst_agent

def route_node(state: MainAgent_Schema) -> MainAgent_Schema:
    messages = state.messages

    prompt = f"""

                You are acting as a judge or a router. You are supposed to route the incoming request
                to the right agent based on the nature of the request. There are intotal 3 agents - 
                datalake agent - Handles requests related to data lake operations and management.
                analyst agent - Handles requests related to data analysis and insights generation.
                web agent - Handles requests related to web content fetching and processing.

                You need to generate the appropriate value and the value can only have the following options: 
                "datalake" for data lake operations, "analyst" for data analysis and insights generation, "web" for web content fetching and processing.

                You just need to generate the final answer which should have just one word from the options "datalake", "analyst", or "web".
                Do not include any explanations or additional text.
                Only output the single word corresponding to the appropriate agent.

                User's request: {messages}

    """
    llm_picker_obj = llm_picker()
    llm_obj = llm_picker_obj.agentic_llm()

    response = llm_obj.invoke(prompt).content

    state.route = response.strip()
    print(f"Routing decision: {state.route}")
    return state


def webber_agent_node(state: MainAgent_Schema) -> MainAgent_Schema:
    query = state.messages[-1].content

    response = webber_agent.invoke({
        "messages": [HumanMessage(content=query)]
    })

    state.messages = state.messages + [response]

    return state

def datalake_agent_node(state: MainAgent_Schema) -> MainAgent_Schema:
    query = state.messages[-1].content

    response = datalake_agent.invoke({
        "messages":[HumanMessage(content=query)]
    })

    state.messages = state.messages + [response]

    return state

def analyst_agent_node(state: MainAgent_Schema) -> MainAgent_Schema:
    query = state.messages[-1].content

    response = analyst_agent.invoke({
        "messages": [HumanMessage(content=query)]
    })

    state.messages = state.messages + [response]

    return state

main_agent_graph = StateGraph(MainAgent_Schema)

main_agent_graph.add_node("route", route_node)
main_agent_graph.add_node("webber", webber_agent_node)
main_agent_graph.add_node("datalake", datalake_agent_node)
main_agent_graph.add_node("analyst", analyst_agent_node)

main_agent_graph.add_edge(START, "route")


# contional funtion to pick

def which_subagent(state: MainAgent_Schema) -> str:
    route_key = state.route

    if route_key == "web":
        return "webber"
    elif route_key == "datalake":
        return "datalake"
    elif route_key == "analyst":
        return "analyst"

main_agent_graph.add_conditional_edges("route", which_subagent,
                                       {
                                           "webber": "webber",
                                           "datalake": "datalake",
                                           "analyst": "analyst"
                                       }
)

main_agent_graph.add_edge("webber", END)
main_agent_graph.add_edge("datalake", END)
main_agent_graph.add_edge("analyst", END)

main_agent = main_agent_graph.compile()

if __name__ == "__main__":
    # from IPython.display import display, Image
    # img = Image(main_agent.get_graph().draw_mermaid_png())

    # with open("main_agent_graph.png", "wb") as f:
    #     f.write(img.data)

    query = "I want to analyze how many products do we have in each category and give how many unique category are they in products.csv"

    response = main_agent.invoke(
        {"messages": [HumanMessage(content=query)],
         "route": "pseudo"}
    )

    print(response)

    with open("main_agent_response.txt", "w", encoding="utf-8") as f:
        f.write(str(response))