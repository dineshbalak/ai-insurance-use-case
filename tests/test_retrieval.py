import pytest

from claims_triage.data import load_local_retriever
from claims_triage.retrieval import AzureAISearchGuidelineRetriever, build_query


def test_flagged_query_retrieves_the_guideline_for_that_flag():
    docs = load_local_retriever().invoke(build_query("collision", ["FREQUENT_CLAIMANT"]))
    assert "G-03" in [d.metadata["id"] for d in docs]


def test_query_with_no_matching_terms_retrieves_nothing():
    assert load_local_retriever().invoke("zebra quantum saxophone") == []


def test_index_definition_matches_the_retriever_settings():
    pytest.importorskip("azure.search.documents")
    from claims_triage.search_index import VECTOR_FIELD, build_index

    index = build_index("guidelines")
    retriever = AzureAISearchGuidelineRetriever(client=None, embeddings=None)
    assert index.semantic_search.configurations[0].name == retriever.semantic_configuration
    assert VECTOR_FIELD == retriever.vector_field
    assert VECTOR_FIELD in [f.name for f in index.fields]


class FakeSearchClient:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return self.rows


class FakeEmbeddings:
    def embed_query(self, text):
        return [0.1, 0.2, 0.3]


def test_azure_search_runs_hybrid_query_and_maps_results_to_documents():
    pytest.importorskip("azure.search.documents")
    rows = [{"id": "G-03", "title": "Frequent claimant", "topics": ["FREQUENT_CLAIMANT"], "content": "Three claims."}]
    client = FakeSearchClient(rows)
    retriever = AzureAISearchGuidelineRetriever(client=client, embeddings=FakeEmbeddings(), k=2)

    docs = retriever.invoke("collision frequent claimant")

    call = client.calls[0]
    assert call["search_text"] == "collision frequent claimant"
    assert call["top"] == 2
    assert call["query_type"] == "semantic"
    assert call["vector_queries"][0].fields == "content_vector"
    assert call["vector_queries"][0].k_nearest_neighbors == 2
    assert [d.metadata["id"] for d in docs] == ["G-03"]
    assert docs[0].page_content == "Three claims."
