"""Simple single-agent example.

Run::

    python examples/simple_agent.py

Requires OPENAI_API_KEY (or change the provider below).
"""

from __future__ import annotations

import os
import sys

from agntspark_core import Agent, AgentConfig, LLMConfig, LLMProvider


def main() -> int:
    config = AgentConfig(
        name="greeter",
        system_prompt=(
            "You are a friendly assistant who gives concise, "
            "helpful answers. Keep responses under 3 sentences."
        ),
        llm=LLMConfig(
            provider=LLMProvider.OPENAI,
            model="gpt-4o",
            temperature=0.7,
            api_key_env="OPENAI_API_KEY",
        ),
    )

    agent = Agent(config)
    agent.init()
    agent.start()

    print(f"Agent ready: {agent}")
    print(f"Health: {agent.health_check()}")
    print()

    # Simple conversation
    questions = [
        "What is AgntSpark?",
        "How do I deploy an AI agent to production?",
        "What's the difference between sequential and parallel pipelines?",
    ]

    for q in questions:
        print(f"Q: {q}")
        response = agent.run(q)
        print(f"A: {response}\n")

    # Show memory
    if agent.memory:
        print(f"--- Conversation memory ({len(agent.memory.messages())} messages) ---")
        for msg in agent.memory.messages():
            print(f"  [{msg.role}] {msg.content[:80]}...")

    agent.stop()
    return 0


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY environment variable first.")
        sys.exit(1)
    sys.exit(main())
