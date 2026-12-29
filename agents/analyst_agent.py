import sys
import os 
from pathlib import Path


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "upload"

from langchain.tools import tool
from utils.web_utils import get_web_content
from utils.llm_utils import llm_picker
from models.agent_schemas import AnalystAgent_Schema
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
import pandas 
import ast
import io
from contextlib import redirect_stdout


# ---------------------------------------------- TOOLS ----------------------------------------------

@tool
def run_python_code(code: str):

    """Use this tool to execute Python code and return its result. Use it as your 
    dedicated Python code executor tool. The input should be valid Python code formatted as a string.
    
    Args:
        code (str): The Python code to execute.
    
    Returns:
        The result of the executed code if available, otherwise the captured output.

    
    Examples for tool arguements:
        Examples of tool arguments (provide Python source in the `code` field):

        Single expression:
            {"code": "1 + 2"}

        Multiple lines; the last expression is returned:
            {"code": "values = [1, 2, 3]\nsum(values)"}

        A loop with an indented body:
            {"code": "for value in [1, 2, 3]:\n    print(value)"}

        Pandas Code to analyze data:
            {"code": "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2, 3]})\ndf['a'].sum()"}

        In the argument string, use `\n` between lines and spaces after it for
        Python indentation. Pass the code as a string in `code`; do not include
        Markdown fences.
    """
    tree = ast.parse(code)
    namespace = {"UPLOAD_DIR": UPLOAD_DIR}
    output = io.StringIO()

    with redirect_stdout(output):
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            final_expression = tree.body[-1]
            tree.body.pop()

            if tree.body:
                exec(compile(tree, "<run_python_code>", "exec"), namespace)

            result = eval(
                compile(ast.Expression(final_expression.value), "<run_python_code>", "eval"),
                namespace,
            )
        else:
            exec(compile(tree, "<run_python_code>", "exec"), namespace)
            result = namespace.get("result")

    if result is not None:
        return result
    return output.getvalue().strip() or None

Tools_List = [run_python_code]


#-------------------------------------- LLM -------------------------------------------

llm_picker_obj = llm_picker()

llm_obj = llm_picker_obj.agentic_llm()

llm_bind = llm_obj.bind_tools(Tools_List)


#-------------------------------------- AGENT -------------------------------------------

def llm_node(state: AnalystAgent_Schema)-> AnalystAgent_Schema:

    messages = state.messages

    prompt = f"""
                You are an insights analyst which provides insights as per the user request. User-uploaded files
                are stored in the project's 'upload' directory: {UPLOAD_DIR}.
                The Python execution tool provides this directory as a pathlib.Path variable named UPLOAD_DIR.
                Use UPLOAD_DIR to list or load files, for example:
                pd.read_csv(UPLOAD_DIR / "products.csv")
                Do not assume a folder named 'uploads' or use paths relative to the current working directory.
                You can use Pandas or Python code to process and analyze the data as needed.
                You can use run_python_code tool to execute Python code for your analysis.

                Here's the message history you have received so far:
                {str(messages)}
            """

    response = llm_bind.invoke(prompt)

    state.messages = messages + [response]
    
    return state
                

def tool_node(state: AnalystAgent_Schema) -> AnalystAgent_Schema:

    messages_input = state.messages # Bcz it's a pydantic model

    tool_results = []
    tools_by_name = {tool.name: tool for tool in Tools_List}

    tool_calls = state.messages[-1].tool_calls

    for tool_call in tool_calls:
        
        tool = tools_by_name[tool_call['name']]

        observation = tool.invoke(tool_call['args'])

        tool_message = ToolMessage(content=observation,tool_call_id=tool_call['id'])
        print(tool_message)
        tool_results = tool_results + [tool_message]

    state.messages = messages_input + tool_results

    return state



insightsanalyst_agent_graph = StateGraph(AnalystAgent_Schema)
insightsanalyst_agent_graph.add_node("llm_node", llm_node)
insightsanalyst_agent_graph.add_node("tool_node", tool_node)

insightsanalyst_agent_graph.add_edge(START,"llm_node")

# Function for conditional edge
def is_tool_call(state: AnalystAgent_Schema) -> bool:
    
    tool_calls = state.messages[-1].tool_calls

    if tool_calls:
        return "tool_node"

    else: 
        return "end"

insightsanalyst_agent_graph.add_conditional_edges(
    "llm_node", is_tool_call,
    {
        "tool_node": "tool_node",
        "end": END
    }
)    

insightsanalyst_agent_graph.add_edge("tool_node", "llm_node")

analyst_agent = insightsanalyst_agent_graph.compile()


if __name__ == "__main__":

    from IPython.display import display, Image
    img = Image(analyst_agent.get_graph().draw_mermaid_png())

    with open("insightsanalyst_agent_graph.png", "wb") as f:
                f.write(img.data)


    query = "I want to analyze how many products do we have in each category and give how many unique category are they in products.csv"
    

    # Using pretty print for better readability
    response = analyst_agent.invoke(
        {"messages": [HumanMessage(content=query)]}
    )

    print(response)


    with open("insightsanalyst_agent_response.txt", "w", encoding="utf-8") as f:
        f.write(str(response))
