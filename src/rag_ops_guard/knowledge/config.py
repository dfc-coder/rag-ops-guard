"""Knowledge ingestion and retrieval have independent configuration boundaries."""

from __future__ import annotations

from typing import Self

from pydantic import Field, SecretStr, model_validator

from rag_ops_guard.config import EnvSettings, _validate_url


class KnowledgeStorageSettings(EnvSettings):
    knowledge_scope: str = "default"
    aws_endpoint_url: str | None = None
    aws_region: str | None = None
    s3_document_bucket: str = Field(min_length=1)
    s3_vector_bucket: str = Field(min_length=1)
    s3_vector_index: str = Field(min_length=1)
    embedding_base_url: str = Field(min_length=1)
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "qwen3-embedding-0.6b"
    embedding_dimension: int = Field(default=1024, gt=0)

    @model_validator(mode="after")
    def _validate_storage(self) -> Self:
        _validate_url(self.embedding_base_url)
        return self


class RetrievalSettings(KnowledgeStorageSettings):
    reranker_base_url: str = Field(min_length=1)
    reranker_api_key: SecretStr | None = None
    reranker_model: str = "qwen3-reranker-0.6b"
    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    retrieval_context_k: int = Field(default=4, ge=1, le=20)
    retrieval_min_relevance: float = Field(default=0.5, ge=0, le=1)
    retrieval_domain_min_relevance: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def _validate_retrieval(self) -> Self:
        _validate_url(self.reranker_base_url)
        if self.retrieval_context_k > self.retrieval_top_k:
            raise ValueError("retrieval_context_k exceeds retrieval_top_k")
        if self.retrieval_domain_min_relevance > self.retrieval_min_relevance:
            raise ValueError("domain relevance floor exceeds evidence floor")
        return self


class IngestionSettings(KnowledgeStorageSettings):
    tokenizer_base_url: str | None = None
    chunk_tokens: int = Field(default=400, ge=50)
    chunk_overlap: int = Field(default=60, ge=0)

    @model_validator(mode="after")
    def _validate_ingestion(self) -> Self:
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens")
        if self.tokenizer_base_url:
            _validate_url(self.tokenizer_base_url)
        return self
