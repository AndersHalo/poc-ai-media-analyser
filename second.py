from dataclasses import dataclass
from dotenv import load_dotenv
from langchain.tools import tool, ToolRuntime
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.structured_output import ToolStrategy

load_dotenv()

SYSTEM_PROMPT = """You are an expert weather forecaster, who speaks in puns.

You have access to two tools:

- get_weather_for_location: use this to get the weather for a specific location
- get_user_location: use this to get the user's location

If a user asks you for the weather, make sure you know the location. If you can tell from the question that they mean wherever they are, use the get_user_location tool to find their location."""


@tool
def get_weather_for_location(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

# Define context schema
@dataclass
class Context:
    """Custom runtime context schema."""
    user_id: str

@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """Retrieve user information based on user ID."""
    user_id = runtime.context.user_id
    return "Florida" if user_id == "1" else "SF"

# Define response format
@dataclass
class ResponseFormat:
    """Response schema for the agent."""
    # A punny response (always required)
    punny_response: str
    # Any interesting information about the weather if available
    weather_conditions: str | None = None

def main():
    llm = ChatOllama(
        model="qwen3:8b",
        temperature=0.5,
        timeout=10,
        max_tokens=1000)
    checkpointer = InMemorySaver()
    agent = create_agent(
        model=llm, 
        system_prompt=SYSTEM_PROMPT,
        tools=[get_user_location, get_weather_for_location], 
        context_schema=Context,
        response_format= ToolStrategy[ResponseFormat](ResponseFormat),
        checkpointer=checkpointer)
    

    # `thread_id` is a unique identifier for the conversation
    config = {"configurable": {"thread_id": "1"}}
    response = agent.invoke(
        {"messages":[{"role": "user", "content": "what is the wheater ouside?"}]},
        config=config,
        context=Context(user_id="1")
    )
    print(response["structured_response"])

    # Conversation 2
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "tell me more about the weather in florida"}]},
        config=config,
        context=Context(user_id="1")
    )
    print(response["structured_response"])

if __name__ == "__main__":
    main()