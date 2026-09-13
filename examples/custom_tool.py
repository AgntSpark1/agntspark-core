"""Custom tool example.

Shows how to build an agent that can call user-defined tools. The agent
receives a question, decides which tool to use, invokes it, and incorporates
the tool's result into its final answer.

Run::

    python examples/custom_tool.py

Requires OPENAI_API_KEY.
"""

from __future__ import annotations

import os
import sys

from agntspark_core import Agent, AgentConfig, LLMConfig, LLMProvider

# ── Define tools ──────────────────────────────────────────────────────


def get_weather(city: str = "San Francisco", unit: str = "celsius") -> str:
    """Simulate a weather API call."""
    weather_data = {
        "San Francisco": {"temp": 18, "condition": "Foggy"},
        "New York": {"temp": 22, "condition": "Sunny"},
        "London": {"temp": 14, "condition": "Rainy"},
        "Tokyo": {"temp": 26, "condition": "Clear"},
    }
    data = weather_data.get(city, {"temp": 20, "condition": "Unknown"})
    temp = data["temp"]
    if unit.lower() == "fahrenheit":
        temp = int(temp * 9 / 5 + 32)
    return f"Weather in {city}: {temp}°{unit[0].upper()}, {data['condition']}"


def get_stock_price(symbol: str = "AAPL") -> str:
    """Simulate a stock price API call."""
    prices = {"AAPL": 234.50, "GOOGL": 178.25, "MSFT": 420.75, "TSLA": 255.10}
    price = prices.get(symbol.upper(), 0.0)
    return f"{symbol.upper()} current price: ${price:.2f}"


def calculate(expression: str = "2 + 2") -> str:
    """Safely evaluate a mathematical expression."""
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return f"Invalid expression: {expression!r}"
    try:
        result = eval(expression)  # noqa: S307 — sanitized input
        return f"{expression} = {result}"
    except Exception as exc:
        return f"Calculation error: {exc}"


# ── Main ─────────────────────────────────────────────────────────────


def main() -> int:
    config = AgentConfig(
        name="tool-agent",
        system_prompt=(
            "You are a helpful assistant with access to tools. "
            "When a user asks about weather, stocks, or math, "
            "respond with a JSON code block in this exact format:\n"
            "```json\n"
            '{"tool": "get_weather", "args": {"city": "Tokyo", "unit": "celsius"}}\n'
            "```\n"
            "Available tools:\n"
            "- get_weather(city, unit): Get weather for a city\n"
            "- get_stock_price(symbol): Get current stock price\n"
            "- calculate(expression): Evaluate a math expression\n\n"
            "After receiving the tool result, provide a natural response."
        ),
        llm=LLMConfig(
            provider=LLMProvider.OPENAI,
            model="gpt-4o",
            temperature=0.3,
            api_key_env="OPENAI_API_KEY",
        ),
    )

    agent = Agent(
        config,
        tools={
            "get_weather": get_weather,
            "get_stock_price": get_stock_price,
            "calculate": calculate,
        },
    )

    agent.init()
    agent.start()

    queries = [
        "What's the weather like in Tokyo right now?",
        "How much is Apple stock trading at?",
        "What is 15 * 23 + 47?",
    ]

    for q in queries:
        print(f"User: {q}")
        response = agent.run(q)
        print(f"Agent: {response}")
        print("-" * 50)

    agent.stop()
    return 0


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY environment variable first.")
        sys.exit(1)
    sys.exit(main())
