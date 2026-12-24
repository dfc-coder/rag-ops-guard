"""Build only the explicitly requested knowledge capability."""

from __future__ import annotations

from dataclasses import dataclass

from rag_ops_guard.adapters.aws.s3_store import S3ObjectStore
from rag_ops_guard.adapters.aws.s3_vectors import S3VectorsStore
from rag_ops_guard.adapters.embeddings.llamacpp_embeddings import LlamaCppEmbeddingAdapter
from rag_ops_guard.domain.models import QueryContext
from rag_ops_guard.knowledge.config import (
    IngestionSettings,
    KnowledgeStorageSettings,
    RetrievalSettings,
)
from rag_ops_guard.knowledge.keys import KeyLayout
from rag_ops_guard.ports.interfaces import EmbeddingProvider, ObjectStore, Tool, VectorStore


@dataclass(frozen=True)
class KnowledgeResources:
    objects: ObjectStore
    vectors: VectorStore
    embeddings: EmbeddingProvider
    keys: KeyLayout


def _resources(settings: KnowledgeStorageSettings) -> KnowledgeResources:
    keys = KeyLayout(settings.knowledge_scope)
    objects = S3ObjectStore(
        settings.s3_document_bucket, settings.aws_endpoint_url, settings.aws_region
    )
    vectors = S3VectorsStore(
        settings.s3_vector_bucket,
        settings.s3_vector_index,
        objects,
        settings.aws_endpoint_url,
        settings.aws_region,
        key_layout=keys,
    )
    embeddings = LlamaCppEmbeddingAdapter(
        settings.embedding_base_url,
        settings.embedding_model,
        settings.embedding_dimension,
        api_key=settings.embedding_api_key.get_secret_value()
        if settings.embedding_api_key
        else None,
    )
    return KnowledgeResources(objects, vectors, embeddings, keys)


def build_knowledge_tools(
    settings: RetrievalSettings, context: QueryContext | None = None
) -> list[Tool]:
    from rag_ops_guard.adapters.reranking.llamacpp_reranker import LlamaCppRerankerAdapter
    from rag_ops_guard.knowledge.catalog import KnowledgeCatalog
    from rag_ops_guard.knowledge.tools import ListDocumentsTool, SearchDocumentsTool
    from rag_ops_guard.retrieval.hybrid import KnowledgeSearch
    from rag_ops_guard.retrieval.resolver import EvidenceResolver

    resources = _resources(settings)
    search = KnowledgeSearch(
        embeddings=resources.embeddings,
        vectors=resources.vectors,
        objects=resources.objects,
        resolver=EvidenceResolver(),
        reranker=LlamaCppRerankerAdapter(
            settings.reranker_base_url,
            settings.reranker_model,
            api_key=settings.reranker_api_key.get_secret_value()
            if settings.reranker_api_key
            else None,
        ),
        candidate_k=settings.retrieval_top_k,
        context_k=settings.retrieval_context_k,
        min_relevance=settings.retrieval_min_relevance,
        domain_min_relevance=settings.retrieval_domain_min_relevance,
        key_layout=resources.keys,
    )
    scope = context or QueryContext()

    def context_provider() -> QueryContext:
        return scope

    return [
        SearchDocumentsTool(search, context_provider, resources.keys),
        ListDocumentsTool(KnowledgeCatalog(resources.objects, resources.keys), context_provider),
    ]


def ingest_document(settings: IngestionSettings, filename: str, content: str) -> str:
    from rag_ops_guard.adapters.llm.tokenizer import LlamaCppTokenCounter, estimate_tokens
    from rag_ops_guard.ingestion.chunker import MarkdownChunker
    from rag_ops_guard.ingestion.service import IngestionService

    resources = _resources(settings)
    ingestion = IngestionService(
        resources.objects,
        resources.vectors,
        resources.embeddings,
        MarkdownChunker(
            LlamaCppTokenCounter(settings.tokenizer_base_url)
            if settings.tokenizer_base_url
            else estimate_tokens,
            settings.chunk_tokens,
            settings.chunk_overlap,
        ),
        resources.keys,
    )
    key = resources.keys.raw_key(filename)
    resources.objects.put_text(key, content)
    return ingestion.ingest(key).model_dump_json()
