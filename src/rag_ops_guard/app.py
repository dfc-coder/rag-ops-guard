"""One composition root. Knowledge infrastructure is never built unless enabled."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from rag_ops_guard.adapters.llm.openai_tool_calling import OpenAIToolCallingAdapter
from rag_ops_guard.agent.core import Agent
from rag_ops_guard.config import Settings
from rag_ops_guard.ports.interfaces import ObjectStore, Tool, ToolCallingModel

if TYPE_CHECKING:
    from rag_ops_guard.domain.models import QueryContext
    from rag_ops_guard.ingestion.service import IngestionService
    from rag_ops_guard.knowledge.keys import KeyLayout


@dataclass(frozen=True)
class Knowledge:
    objects: ObjectStore
    keys: KeyLayout
    ingestion: IngestionService
    tools: tuple[Tool, ...]


def build_knowledge(settings: Settings, context: QueryContext | None = None) -> Knowledge:
    if not settings.knowledge_enabled:
        raise ValueError("knowledge is disabled")
    # Optional dependency and clients are intentionally loaded only here.
    from rag_ops_guard.adapters.aws.s3_store import S3ObjectStore
    from rag_ops_guard.adapters.aws.s3_vectors import S3VectorsStore
    from rag_ops_guard.adapters.embeddings.llamacpp_embeddings import LlamaCppEmbeddingAdapter
    from rag_ops_guard.adapters.llm.tokenizer import LlamaCppTokenCounter, estimate_tokens
    from rag_ops_guard.adapters.reranking.llamacpp_reranker import LlamaCppRerankerAdapter
    from rag_ops_guard.domain.models import QueryContext
    from rag_ops_guard.ingestion.chunker import MarkdownChunker
    from rag_ops_guard.ingestion.service import IngestionService
    from rag_ops_guard.knowledge.catalog import KnowledgeCatalog
    from rag_ops_guard.knowledge.keys import KeyLayout
    from rag_ops_guard.knowledge.tools import ListDocumentsTool, SearchDocumentsTool
    from rag_ops_guard.retrieval.hybrid import KnowledgeSearch
    from rag_ops_guard.retrieval.resolver import EvidenceResolver

    keys = KeyLayout(settings.knowledge_scope)
    if not (settings.s3_document_bucket and settings.s3_vector_bucket and settings.s3_vector_index):
        raise ValueError("missing knowledge resources")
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
    if not settings.embedding_base_url or not settings.reranker_base_url:
        raise ValueError("missing knowledge endpoints")
    embeddings = LlamaCppEmbeddingAdapter(
        settings.embedding_base_url,
        settings.embedding_model,
        settings.embedding_dimension,
        api_key=settings.embedding_api_key.get_secret_value()
        if settings.embedding_api_key
        else None,
    )
    ingestion = IngestionService(
        objects,
        vectors,
        embeddings,
        MarkdownChunker(
            LlamaCppTokenCounter(settings.tokenizer_base_url)
            if settings.tokenizer_base_url
            else estimate_tokens,
            settings.chunk_tokens,
            settings.chunk_overlap,
        ),
        keys,
    )
    search = KnowledgeSearch(
        embeddings=embeddings,
        vectors=vectors,
        objects=objects,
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
        key_layout=keys,
    )
    scope = context or QueryContext()

    def context_provider() -> QueryContext:
        return scope

    return Knowledge(
        objects,
        keys,
        ingestion,
        (
            SearchDocumentsTool(search, context_provider, keys),
            ListDocumentsTool(KnowledgeCatalog(objects, keys), context_provider),
        ),
    )


def build_agent(
    settings: Settings,
    *,
    model: ToolCallingModel | None = None,
    tools: list[Tool] | None = None,
) -> Agent:
    registered = list(tools or [])
    if settings.knowledge_enabled:
        registered.extend(build_knowledge(settings).tools)
    return Agent(
        model if model is not None else _build_model(settings),
        registered,
        max_tool_calls=settings.max_tool_calls,
    )


def _build_model(settings: Settings) -> ToolCallingModel:
    if settings.llm_provider == "cloud":
        if not (
            settings.cloud_llm_base_url and settings.cloud_llm_model and settings.cloud_llm_api_key
        ):
            raise ValueError("missing cloud model configuration")
        return OpenAIToolCallingAdapter(
            base_url=settings.cloud_llm_base_url,
            model=settings.cloud_llm_model,
            api_key=settings.cloud_llm_api_key.get_secret_value(),
            timeout_seconds=settings.llm_timeout_seconds,
            max_completion_tokens=settings.llm_max_tokens,
            temperature=None,
            token_limit_parameter="max_completion_tokens",
        )
    return OpenAIToolCallingAdapter(
        base_url=settings.local_llm_base_url,
        model=settings.local_llm_model,
        api_key=settings.local_llm_api_key.get_secret_value()
        if settings.local_llm_api_key
        else None,
        timeout_seconds=settings.llm_timeout_seconds,
        temperature=settings.llm_temperature,
        max_completion_tokens=settings.llm_max_tokens,
    )
