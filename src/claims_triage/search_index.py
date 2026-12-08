"""Create the guidelines index in Azure AI Search and upload the guidelines with Foundry embeddings.

Run once per environment, or after the guidelines change:
    python -m claims_triage.search_index --search-endpoint <search-endpoint> \
        --foundry-endpoint <foundry-openai-v1-endpoint> --embedding-deployment <embedding-deployment>

Authentication uses DefaultAzureCredential (Entra ID). Nothing is stored in the repo.
"""

from __future__ import annotations

import argparse
import os

from .data import load_guideline_documents

SEMANTIC_CONFIGURATION = "guidelines-semantic"
VECTOR_FIELD = "content_vector"
VECTOR_PROFILE = "guidelines-profile"
# Dimension of text-embedding-3-small. Change it if the deployed embedding model is different.
EMBEDDING_DIMENSIONS = 1536


def build_index(name: str):
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SemanticConfiguration,
        SemanticField,
        SemanticPrioritizedFields,
        SemanticSearch,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SearchableField(name="title", type=SearchFieldDataType.String),
        SimpleField(name="topics", type=SearchFieldDataType.Collection(SearchFieldDataType.String), filterable=True),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchField(
            name=VECTOR_FIELD,
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name=VECTOR_PROFILE,
        ),
    ]
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="guidelines-hnsw")],
        profiles=[VectorSearchProfile(name=VECTOR_PROFILE, algorithm_configuration_name="guidelines-hnsw")],
    )
    semantic_search = SemanticSearch(
        configurations=[
            SemanticConfiguration(
                name=SEMANTIC_CONFIGURATION,
                prioritized_fields=SemanticPrioritizedFields(
                    title_field=SemanticField(field_name="title"),
                    content_fields=[SemanticField(field_name="content")],
                ),
            )
        ]
    )
    return SearchIndex(name=name, fields=fields, vector_search=vector_search, semantic_search=semantic_search)


def main() -> None:
    from azure.identity import DefaultAzureCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from langchain_azure_ai.embeddings import AzureAIOpenAIApiEmbeddingsModel

    parser = argparse.ArgumentParser(description="Create and load the guidelines index in Azure AI Search.")
    parser.add_argument("--search-endpoint", default=os.environ.get("CLAIMS_SEARCH_ENDPOINT"))
    parser.add_argument("--index", default=os.environ.get("CLAIMS_SEARCH_INDEX", "guidelines"))
    parser.add_argument("--foundry-endpoint", default=os.environ.get("CLAIMS_FOUNDRY_ENDPOINT"))
    parser.add_argument("--embedding-deployment", default=os.environ.get("CLAIMS_EMBEDDING_DEPLOYMENT"))
    args = parser.parse_args()
    missing = [n for n, v in [("--search-endpoint", args.search_endpoint), ("--foundry-endpoint", args.foundry_endpoint),
                              ("--embedding-deployment", args.embedding_deployment)] if not v]
    if missing:
        parser.error(f"missing: {', '.join(missing)} (or set the CLAIMS_* environment variables)")

    credential = DefaultAzureCredential()
    SearchIndexClient(endpoint=args.search_endpoint, credential=credential).create_or_update_index(
        build_index(args.index)
    )

    embeddings = AzureAIOpenAIApiEmbeddingsModel(
        endpoint=args.foundry_endpoint, credential=credential, model=args.embedding_deployment
    )
    documents = load_guideline_documents()
    vectors = embeddings.embed_documents([d.page_content for d in documents])
    payload = [
        {
            "id": d.metadata["id"],
            "title": d.metadata["title"],
            "topics": d.metadata["topics"],
            "content": d.page_content,
            VECTOR_FIELD: vector,
        }
        for d, vector in zip(documents, vectors, strict=True)
    ]
    result = SearchClient(endpoint=args.search_endpoint, index_name=args.index, credential=credential).upload_documents(
        payload
    )
    print(f"Uploaded {sum(r.succeeded for r in result)} of {len(payload)} guidelines to index '{args.index}'.")


if __name__ == "__main__":
    main()
