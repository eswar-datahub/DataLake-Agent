import os
import pprint
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from langchain.tools import tool
from utils.web_utils import fetch_web_content, get_web_content
from utils.llm_utils import llm_picker
from models.agent_schemas import WebberAgent_Schema
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END


@tool
def search_tool(query: str) -> str:
    """
    what it does:
    performs a web search using the DuckDuckGoSearchRun tool and returns the search results as a string.

    parameters:
    query(str): the search query string.

    returns:
    str: the search results as a string.
    """

    result = get_web_content(query)
    return result

tools_list = [search_tool]

# LLM


llm_picker_obj = llm_picker()
llm_obj = llm_picker_obj.agentic_llm()

llm_bind = llm_obj.bind_tools(tools_list)


# AGENT

def llm_node(state: WebberAgent_Schema) -> WebberAgent_Schema:
    message_input = state.messages

    response = llm_bind.invoke(f"Answer the following question based on the conversation : {str(message_input)}")

    state.messages = message_input + [response]
    return state

def tool_node(state: WebberAgent_Schema) -> WebberAgent_Schema:
    message_input = state.messages

    tool_results = []
    tools_by_name = {tool.name: tool for tool in tools_list}

    tools_call = state.messages[-1].tool_calls
    for tool_call in tools_call:
        tool = tools_by_name[tool_call['name']]
        observation = tool.invoke(tool_call['args'])
        tool_results = tool_results + [ToolMessage(content=observation, tool_call_id=tool_call['id'])]
    state.messages = message_input + tool_results
    return state

# compose the agent

webber_agent_graph = StateGraph(WebberAgent_Schema)

webber_agent_graph.add_node("llm_node", llm_node)
webber_agent_graph.add_node("tool_node", tool_node)

webber_agent_graph.add_edge(START, "llm_node")

def is_tool_call(state: WebberAgent_Schema) -> bool:
    tool_calls = state.messages[-1].tool_calls

    if tool_calls:
        return "tool_node"
    else:
        return "end"
webber_agent_graph.add_conditional_edges("llm_node", is_tool_call,
                                        {
                                            "tool_node": "tool_node",
                                            "end": END
                                        })

webber_agent_graph.add_edge("tool_node", "llm_node")

webber_agent = webber_agent_graph.compile()




if __name__ == "__main__":
    from IPython.display import display, Image
    img= Image(webber_agent.get_graph().draw_mermaid_png())

    with open("webber_agent_graph.png", "wb") as f:
        f.write(img.data)


    query = "what's the latest news on NVIDIA?"

    response = webber_agent.invoke(
        {
            "messages": [HumanMessage(content=query)]

        }
    )

    print(response)
