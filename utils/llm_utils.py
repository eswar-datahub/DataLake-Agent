from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

class llm_picker:

    def __init__(self, ):

        pass


    def agentic_llm(self):

        llm = ChatGroq(
            model= "openai/gpt-oss-120b", 
            temperature = 0,
            groq_api_key = api_key
        )
        return llm  


if __name__ == "__main__":
    obj = llm_picker()
    llm_instance = obj.agentic_llm()
    print(llm_instance.invoke("Hello, how are you?"))