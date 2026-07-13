from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"

# --- Tools ---
@tool 
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog"""
    print(f"   >> Executing get_product_price tool for product: {product}")
    prices = {"laptop": 1000, "phone": 500, "tablet": 300}
    return prices.get(product, 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """ Apply a discount tier to the price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"   >> Executing apply_discount tool for price: {price} and discount_tier: {discount_tier}")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)

# --- Agent loop ---

def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tool_dict = {tool.name: tool for tool in tools}
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0.0)
    llm_with_tools = llm.bind_tools(tools)
    print(f"Question: {question}")
    print("="*60)
    messages = [
        SystemMessage(content=(
            "You are a helpful shopping assistant that can help with product pricing and discounts."
            "You have access to a product catalog tool"
            "and a discount tool.\n\n"
            "STRICT RULES - you must follow these exactly:\n"
            "1. NEVER guess or assume any product price. "
            "you must call get_product_price tool to get the price of the product.\n"
            "2. Only call apply_discount AFTER you have received a price from get_product_price tool."
            "3. Never calculate discounts yourself using math, you must call apply_discount tool to get the final price."
            "4. If the user doesn't specify a discount tier, ask them for it. Never assume.")
            ),
        HumanMessage(content=question),
    ]

    for i in range(MAX_ITERATIONS):
        print(f"Iteration {i+1} of {MAX_ITERATIONS}")
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # if no tool calls, then this is the final answer
        if not tool_calls:
            print(f"final answer: {ai_message.content}")
            return ai_message.content

        # if tool calls, execute the tool and add the result to the messages, to keep it simple, just invoking the first tool call
        # and add the result to the messages
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args")
        print(f"   >> Tool call: {tool_name} with args: {tool_args}")
        tool = tool_dict[tool_name]
        if not tool:
            raise ValueError(f"Tool {tool_name} not found")
        observation = tool.invoke(tool_args)
        print(f"   >> Observation: {observation}")
        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call.get("id")))

    print("Max iterations reached, no final answer found")
    return None

if __name__ == "__main__":
    load_dotenv()
    question = "What is the price of the laptop after applying a gold discount?"
    answer = run_agent(question)
    # print(f"Answer: {answer}")