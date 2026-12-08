"""Guideline retrieval for grounded handler notes.

Two retrievers share one LangChain interface:
- GuidelineRetriever: TF-IDF over the local guideline set (scikit-learn). Runs offline.
- AzureAISearchGuidelineRetriever: the same query sent to an Azure AI Search index with semantic ranking.

The query is built from structured fields only (loss type and rule flags), never from claimant text.
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def build_query(loss_type: str, flags: list[str]) -> str:
    return " ".join([loss_type, *(flag.lower().replace("_", " ") for flag in flags)])


class GuidelineRetriever(BaseRetriever):
    documents: list[Document]
    k: int = 3
    _vectorizer: Any = PrivateAttr()
    _matrix: Any = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform([d.page_content for d in self.documents])

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        scores = linear_kernel(self._vectorizer.transform([query]), self._matrix).ravel()
        ranked = scores.argsort()[::-1][: self.k]
        return [self.documents[i] for i in ranked if scores[i] > 0]


class AzureAISearchGuidelineRetriever(BaseRetriever):
    """Hybrid retrieval: keyword search, a vector query, and semantic ranking on an Azure AI Search index.

    The query embedding comes from a Foundry embeddings deployment (any LangChain Embeddings object).
    The index needs the fields written by claims_triage.search_index.
    """

    client: Any
    embeddings: Any
    semantic_configuration: str = "guidelines-semantic"
    vector_field: str = "content_vector"
    k: int = 3

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        from azure.search.documents.models import VectorizedQuery

        vector_query = VectorizedQuery(
            vector=self.embeddings.embed_query(query),
            k_nearest_neighbors=self.k,
            fields=self.vector_field,
        )
        results = self.client.search(
            search_text=query,
            vector_queries=[vector_query],
            top=self.k,
            query_type="semantic",
            semantic_configuration_name=self.semantic_configuration,
        )
        return [
            Document(
                page_content=r["content"],
                metadata={"id": r["id"], "title": r["title"], "topics": r["topics"]},
            )
            for r in results
        ]
