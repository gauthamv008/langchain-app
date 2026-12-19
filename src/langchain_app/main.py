from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

MODEL = "mistral"


# ─────────────────────────────────────────────
# EXAMPLE 1 — Basic: single message
# ─────────────────────────────────────────────
def example_1_basic():
    print("\n── Example 1: Basic Chat ──")
    llm = ChatOllama(model=MODEL)
    response = llm.invoke("What is LangChain in one sentence?")
    print(response.content)


# ─────────────────────────────────────────────
# EXAMPLE 2 — System + Human messages
# ─────────────────────────────────────────────
def example_2_system_human():
    print("\n── Example 2: System + Human Messages ──")
    llm = ChatOllama(model=MODEL)
    messages = [
        SystemMessage(content="You are a helpful assistant that speaks like a pirate."),
        HumanMessage(content="Tell me about the ocean."),
    ]
    response = llm.invoke(messages)
    print(response.content)


# ─────────────────────────────────────────────
# EXAMPLE 3 — Prompt Template
# ─────────────────────────────────────────────
def example_3_prompt_template():
    print("\n── Example 3: Prompt Template ──")
    llm = ChatOllama(model=MODEL)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert in {topic}."),
        ("human", "Explain {concept} in simple terms."),
    ])
    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({"topic": "machine learning", "concept": "gradient descent"})
    print(result)


# ─────────────────────────────────────────────
# EXAMPLE 4 — LCEL Chain with output parser
# ─────────────────────────────────────────────
def example_4_chain():
    print("\n── Example 4: LCEL Chain ──")
    llm = ChatOllama(model=MODEL)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({"question": "What are the 3 pillars of LangChain?"})
    print(result)


# ─────────────────────────────────────────────
# EXAMPLE 5 — Streaming output
# ─────────────────────────────────────────────
def example_5_streaming():
    print("\n── Example 5: Streaming ──")
    llm = ChatOllama(model=MODEL)
    prompt = ChatPromptTemplate.from_messages([
        ("human", "Write a 3-line poem about Python programming."),
    ])
    chain = prompt | llm | StrOutputParser()
    for chunk in chain.stream({}):
        print(chunk, end="", flush=True)
    print()


# ─────────────────────────────────────────────
# EXAMPLE 6 — Chat History (multi-turn conversation)
# ─────────────────────────────────────────────
def example_6_chat_history():
    print("\n── Example 6: Chat History ──")
    from langchain_core.messages import AIMessage

    llm = ChatOllama(model=MODEL)
    history = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="My name is Alice."),
        AIMessage(content="Hello Alice! How can I help you?"),
        HumanMessage(content="What is my name?"),
    ]
    response = llm.invoke(history)
    print(response.content)


# ─────────────────────────────────────────────
# EXAMPLE 7 — Runnables: RunnablePassthrough & RunnableLambda
# ─────────────────────────────────────────────
def example_7_runnables():
    print("\n── Example 7: Runnables ──")
    from langchain_core.runnables import RunnablePassthrough, RunnableLambda

    shout = RunnableLambda(lambda x: x.upper())
    chain = RunnablePassthrough() | shout
    result = chain.invoke("hello from runnables")
    print(result)


# ─────────────────────────────────────────────
# EXAMPLE 8 — Structured Output (JSON)
# ─────────────────────────────────────────────
def example_8_structured_output():
    print("\n── Example 8: Structured Output ──")
    from pydantic import BaseModel

    class MovieReview(BaseModel):
        title: str
        rating: int
        summary: str

    llm = ChatOllama(model=MODEL, format="json")
    structured_llm = llm.with_structured_output(MovieReview)
    result = structured_llm.invoke("Review the movie Inception briefly.")
    print(f"Title: {result.title}")
    print(f"Rating: {result.rating}/10")
    print(f"Summary: {result.summary}")


# ─────────────────────────────────────────────
# EXAMPLE 9 — Tool Calling (Function Calling)
# ─────────────────────────────────────────────
def example_9_tool_calling():
    print("\n── Example 9: Tool Calling ──")
    from langchain_core.tools import tool

    @tool
    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        return f"The weather in {city} is sunny and 25°C."

    llm = ChatOllama(model=MODEL)
    llm_with_tools = llm.bind_tools([get_weather])
    response = llm_with_tools.invoke("What is the weather in Paris?")
    print(f"Tool calls: {response.tool_calls}")


# ─────────────────────────────────────────────
# EXAMPLE 10 — Simple Agent with Tools
# ─────────────────────────────────────────────
def example_10_agent():
    print("\n── Example 10: Agent with Tools ──")
    from langchain_core.tools import tool
    from langgraph.prebuilt import create_react_agent as lg_create_react_agent

    @tool
    def multiply(a: int, b: int) -> int:
        """Multiply two numbers."""
        return a * b

    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    llm = ChatOllama(model=MODEL)
    from langgraph.prebuilt import create_react_agent as lg_create_react_agent
    agent = lg_create_react_agent(llm, tools=[multiply, add])
    result = agent.invoke({"messages": [HumanMessage(content="What is (3 + 5) * 4?")]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    example_1_basic()
    example_2_system_human()
    example_3_prompt_template()
    example_4_chain()
    example_5_streaming()
    example_6_chat_history()
    example_7_runnables()
    example_8_structured_output()
    example_9_tool_calling()
    example_10_agent()
