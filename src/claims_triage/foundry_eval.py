"""Quality evaluation of handler notes with the Microsoft Foundry evaluation SDK (azure-ai-evaluation).

Only notes written by the Foundry chat model are scored. Template notes are grounded by construction.
Groundedness and relevance are judged by a model deployment, and the run is logged to the Foundry project
when CLAIMS_PROJECT_ENDPOINT is set. Settings come from CLAIMS_* environment variables.
Run with:  python -m claims_triage.foundry_eval
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from .azure_services import AzureSettings, build_agent
from .data import load_eval_cases, load_guideline_documents, load_policies
from .evaluate import run_cases
from .models import TriageResult


def groundedness_rows(results: list[TriageResult], documents: list[Document]) -> list[dict]:
    text_by_id = {d.metadata["id"]: d.page_content for d in documents}
    rows = []
    for result in results:
        source = next((s["source"] for s in result.audit if s["step"] == "explain"), None)
        if source != "llm":
            continue
        rows.append({
            "query": f"Handling checks for claim {result.claim_id}",
            "context": "\n".join(text_by_id[c] for c in result.citations),
            "response": result.explanation,
        })
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def run_foundry_evaluation(rows: list[dict], settings: AzureSettings) -> dict[str, Any]:
    """Batch groundedness and relevance evaluation. Results are logged to the Foundry project if one is set."""
    from azure.ai.evaluation import (
        AzureOpenAIModelConfiguration,
        GroundednessEvaluator,
        RelevanceEvaluator,
        evaluate,
    )
    from azure.identity import DefaultAzureCredential

    if not (settings.judge_endpoint and settings.judge_deployment):
        raise ValueError("Set CLAIMS_JUDGE_ENDPOINT and CLAIMS_JUDGE_DEPLOYMENT (or CLAIMS_CHAT_DEPLOYMENT)")
    judge = AzureOpenAIModelConfiguration(
        azure_endpoint=settings.judge_endpoint,
        azure_deployment=settings.judge_deployment,
        api_version=settings.judge_api_version,
        credential=DefaultAzureCredential(),
    )
    mapping = {"query": "${data.query}", "context": "${data.context}", "response": "${data.response}"}
    with tempfile.TemporaryDirectory() as tmp:
        data_path = Path(tmp) / "handler_notes.jsonl"
        write_jsonl(rows, data_path)
        return evaluate(
            data=str(data_path),
            evaluators={"groundedness": GroundednessEvaluator(judge), "relevance": RelevanceEvaluator(judge)},
            evaluator_config={
                "groundedness": {"column_mapping": mapping},
                "relevance": {"column_mapping": mapping},
            },
            azure_ai_project=settings.project_endpoint,
            evaluation_name="claims-handler-notes",
        )


def main() -> None:
    settings = AzureSettings.from_env()
    agent = build_agent(load_policies(), settings)
    results = [o.result for o in run_cases(load_eval_cases(), load_policies(), agent=agent)]

    rows = groundedness_rows(results, load_guideline_documents())
    if not rows:
        print("No chat-model notes to evaluate. Set CLAIMS_FOUNDRY_ENDPOINT and CLAIMS_CHAT_DEPLOYMENT.")
        return
    outcome = run_foundry_evaluation(rows, settings)
    print(f"Handler notes evaluated: {len(rows)}")
    for name, value in sorted(outcome.get("metrics", {}).items()):
        print(f"{name}: {value}")
    if outcome.get("studio_url"):
        print(f"Results in Foundry: {outcome['studio_url']}")


if __name__ == "__main__":
    main()
