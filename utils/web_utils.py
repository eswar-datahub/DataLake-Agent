from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from tavily import TavilyClient
from dotenv import load_dotenv
import os   
load_dotenv()

def get_web_content(query:str)-> str:
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    client = TavilyClient(api_key=tavily_api_key)
    response = client.search(query)
    return str(response['results'])

def fetch_web_content(query:str)-> str:

    search_tool = DuckDuckGoSearchRun(
        api_wrapper=DuckDuckGoSearchAPIWrapper(
            backend="brave,duckduckgo,mojeek,startpage,yahoo"
        )
    )
    search_results = search_tool.invoke(query)
    return search_results


if __name__ == "__main__":
    # query = "Latest AI developments?"
    # content = fetch_web_content(query)
    # print(content)
    query = "who is leo messi"
    content_tavily = get_web_content(query)
    print(content_tavily)