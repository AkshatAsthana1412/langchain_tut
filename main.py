import os

from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI


@tool
def search(query:str) -> str:
    """
    Search the web for information about the query
    Args:
        query: the query to search for
    Returns:
        The search result
    """
    print(f"Searching for {query}")
    return f"Tokyo weather is sunny"


def main():
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"), temperature=0.3)
    agent = create_agent(
        model=model,
        tools=[search]
    )
    result = agent.invoke({"messages": HumanMessage(content="What is the weather in Tokyo?")})
    print(result)


if __name__ == "__main__":
    main()
