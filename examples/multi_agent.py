"""Multi-agent pipeline example.

Demonstrates a sequential pipeline: a researcher agent gathers information,
a writer agent drafts content, and an editor agent polishes the final output.

Run::

    python examples/multi_agent.py

Requires OPENAI_API_KEY.
"""

from __future__ import annotations

import os
import sys

from agntspark_core import (
    Agent,
    AgentConfig,
    AgentOrchestrator,
    LLMConfig,
    LLMProvider,
    OrchestrationMode,
    PipelineStep,
)


def make_agent(name: str, system_prompt: str) -> Agent:
    return Agent(
        AgentConfig(
            name=name,
            system_prompt=system_prompt,
            llm=LLMConfig(
                provider=LLMProvider.OPENAI,
                model="gpt-4o",
                temperature=0.7,
                api_key_env="OPENAI_API_KEY",
            ),
        )
    )


def main() -> int:
    researcher = make_agent(
        "researcher",
        "You are a research assistant. Given a topic, provide 3 key facts "
        "and 2 relevant data points. Be precise and factual.",
    )
    writer = make_agent(
        "writer",
        "You are a content writer. Given research notes, write an engaging "
        "blog post intro (2-3 paragraphs). Make it compelling.",
    )
    editor = make_agent(
        "editor",
        "You are an editor. Polish the text for clarity, grammar, and flow. "
        "Return only the final polished text without commentary.",
    )

    orchestrator = AgentOrchestrator(
        mode=OrchestrationMode.SEQUENTIAL,
        max_iterations=5,
    )

    topic = "The future of AI agent orchestration in enterprise environments"

    print(f"Running 3-stage pipeline for topic: {topic!r}")
    print("=" * 60)

    result = orchestrator.run_pipeline(
        user_input=topic,
        steps=[
            PipelineStep(agent=researcher, name="research"),
            PipelineStep(agent=writer, name="write"),
            PipelineStep(agent=editor, name="edit"),
        ],
    )

    print()
    print(f"Final output:\n{result.final_output}")
    print()
    print(f"Execution time: {result.execution_time_s:.2f}s")
    print(f"Steps completed: {len(result.step_outputs)}")
    for step_name, output in result.step_outputs.items():
        print(f"  {step_name}: {output[:100]}...")

    return 0


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY environment variable first.")
        sys.exit(1)
    sys.exit(main())
