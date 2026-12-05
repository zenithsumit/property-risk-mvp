import os
from pathlib import Path

import yaml
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential


def get_endpoint() -> str | None:
    return os.getenv("AZURE_AI_FOUNDRY_PROJECT_ENDPOINT") or os.getenv(
        "AZURE_AI_PROJECT_ENDPOINT"
    )


def main() -> None:
    cfg = yaml.safe_load(
        Path("foundry/agent_config.yaml").read_text(encoding="utf-8")
    )
    assert cfg["guardrails"]["grounding_required"] is True
    assert cfg["guardrails"]["escalate_missing_data"] is True

    endpoint = get_endpoint()
    if not endpoint:
        print(
            f"Validated agent config '{cfg['name']}' ({cfg['model_deployment']}) in offline mode "
            "(AZURE_AI_FOUNDRY_PROJECT_ENDPOINT not set)."
        )
        return

    client = AIProjectClient(
        endpoint=endpoint,
        credential=DefaultAzureCredential(),
    )
    agent = client.agents.create_agent(
        model=cfg["model_deployment"],
        name=cfg["name"],
        instructions=cfg["system_instructions"],
    )
    Path("foundry/.agent_id").write_text(agent.id, encoding="utf-8")
    print(f"Deployed Foundry agent '{cfg['name']}' (id={agent.id})")


if __name__ == "__main__":
    main()
