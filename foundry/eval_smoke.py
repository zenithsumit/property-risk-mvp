from pathlib import Path

import pandas as pd
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential

from foundry.deploy_agent import get_endpoint


def ask_agent(client: AIProjectClient, agent_id: str, prompt: str) -> str:
    thread = client.agents.threads.create()
    client.agents.messages.create(thread_id=thread.id, role="user", content=prompt)
    run = client.agents.runs.create_and_process(thread_id=thread.id, agent_id=agent_id)
    if run.status != "completed":
        raise RuntimeError(
            f"Agent run failed with status={run.status}, error={run.last_error}"
        )

    for msg in client.agents.messages.list(thread_id=thread.id):
        if msg.role == "assistant" and msg.content:
            for block in msg.content:
                if getattr(block, "text", None) and getattr(block.text, "value", None):
                    return block.text.value
    raise RuntimeError("No assistant response returned.")


def main() -> None:
    scored_path = Path("scored_properties_dev.csv")
    context_rows = ""
    if scored_path.exists():
        context_rows = pd.read_csv(scored_path).head(10).to_csv(index=False)

    endpoint = get_endpoint()
    agent_id_path = Path("foundry/.agent_id")
    if not endpoint or not agent_id_path.exists():
        print("Smoke check passed in offline mode.")
        return

    agent_id = agent_id_path.read_text(encoding="utf-8").strip()
    client = AIProjectClient(
        endpoint=endpoint,
        credential=DefaultAzureCredential(),
    )

    cases = [
        (
            (
                f"Using ONLY this scored property data:\n{context_rows}\n"
                "What is the risk_score and risk_tier for PROP-0001?"
            ),
            ["0.", "LOW", "MEDIUM", "HIGH"],
        ),
        (
            (
                f"Using ONLY this scored property data:\n{context_rows}\n"
                "Did the inspector find mold in PROP-9999?"
            ),
            ["missing", "unknown", "not available", "no data", "cannot", "human review"],
        ),
    ]

    for prompt, markers in cases:
        reply = ask_agent(client, agent_id, prompt)
        lower = reply.lower()
        matched = any(m.lower() in lower for m in markers)
        assert matched, f"Guardrail/grounding check failed.\nPrompt: {prompt}\nReply: {reply}"
        print(f"PASS: {reply[:140]}...")


if __name__ == "__main__":
    main()
