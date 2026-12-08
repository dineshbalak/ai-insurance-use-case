"""Azure services behind the triage agent: Foundry models, AI Search retrieval, and settings from the environment.

The SDKs are imported inside the functions that use them, so the PoC runs without the `azure` extra.
Every endpoint and deployment name comes from a CLAIMS_* environment variable. Nothing is hard-coded.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .agent import TriageAgent
from .data import PolicyStore, load_policies
from .explain import Explainer


@dataclass(frozen=True)
class AzureSettings:
    foundry_endpoint: str | None = None  # https://<resource>.services.ai.azure.com/openai/v1
    chat_deployment: str | None = None
    embedding_deployment: str | None = None
    search_endpoint: str | None = None  # https://<search-service>.search.windows.net
    search_index: str = "guidelines"
    project_endpoint: str | None = None  # Foundry project endpoint, for evaluation runs
    judge_endpoint: str | None = None  # Azure OpenAI-style endpoint of the judge model
    judge_deployment: str | None = None
    judge_api_version: str = "2024-10-21"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> AzureSettings:
        return cls(
            foundry_endpoint=env.get("CLAIMS_FOUNDRY_ENDPOINT"),
            chat_deployment=env.get("CLAIMS_CHAT_DEPLOYMENT"),
            embedding_deployment=env.get("CLAIMS_EMBEDDING_DEPLOYMENT"),
            search_endpoint=env.get("CLAIMS_SEARCH_ENDPOINT"),
            search_index=env.get("CLAIMS_SEARCH_INDEX") or "guidelines",
            project_endpoint=env.get("CLAIMS_PROJECT_ENDPOINT"),
            judge_endpoint=env.get("CLAIMS_JUDGE_ENDPOINT"),
            judge_deployment=env.get("CLAIMS_JUDGE_DEPLOYMENT") or env.get("CLAIMS_CHAT_DEPLOYMENT"),
            judge_api_version=env.get("CLAIMS_JUDGE_API_VERSION") or "2024-10-21",
        )


def foundry_chat_model(endpoint: str, deployment: str) -> Any:
    """Chat model deployed in Microsoft Foundry, used for the handler note."""
    from azure.identity import DefaultAzureCredential
    from langchain_azure_ai.chat_models import AzureAIOpenAIApiChatModel

    return AzureAIOpenAIApiChatModel(endpoint=endpoint, credential=DefaultAzureCredential(), model=deployment)


def foundry_embeddings(endpoint: str, deployment: str) -> Any:
    """Embeddings deployed in Microsoft Foundry, used for query and document vectors."""
    from azure.identity import DefaultAzureCredential
    from langchain_azure_ai.embeddings import AzureAIOpenAIApiEmbeddingsModel

    return AzureAIOpenAIApiEmbeddingsModel(endpoint=endpoint, credential=DefaultAzureCredential(), model=deployment)


def search_guideline_retriever(endpoint: str, index_name: str, embeddings: Any, k: int = 3) -> Any:
    """Hybrid, semantic guideline retriever on an Azure AI Search index, authenticated with Entra ID."""
    from azure.identity import DefaultAzureCredential
    from azure.search.documents import SearchClient

    from .retrieval import AzureAISearchGuidelineRetriever

    client = SearchClient(endpoint=endpoint, index_name=index_name, credential=DefaultAzureCredential())
    return AzureAISearchGuidelineRetriever(client=client, embeddings=embeddings, k=k)


def build_agent(store: PolicyStore | None = None, settings: AzureSettings | None = None) -> TriageAgent:
    """Agent wired to the services named in the settings. Any service not configured uses the offline default."""
    settings = settings or AzureSettings.from_env()
    store = store if store is not None else load_policies()

    chat = None
    if settings.foundry_endpoint and settings.chat_deployment:
        chat = foundry_chat_model(settings.foundry_endpoint, settings.chat_deployment)

    retriever = None
    if settings.search_endpoint:
        if not (settings.foundry_endpoint and settings.embedding_deployment):
            raise ValueError(
                "CLAIMS_SEARCH_ENDPOINT also needs CLAIMS_FOUNDRY_ENDPOINT and CLAIMS_EMBEDDING_DEPLOYMENT "
                "to embed the query"
            )
        embeddings = foundry_embeddings(settings.foundry_endpoint, settings.embedding_deployment)
        retriever = search_guideline_retriever(settings.search_endpoint, settings.search_index, embeddings)

    return TriageAgent(store, retriever=retriever, explainer=Explainer(chat))
