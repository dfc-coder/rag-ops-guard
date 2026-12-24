"""One explicit startup configuration, independent of any cloud control plane."""

from __future__ import annotations

import os
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_model: str = "rag-ops-model"
    llm_api_key: SecretStr | None = None
    llm_timeout_seconds: float = Field(default=60, gt=0, le=300)
    llm_temperature: float = Field(default=0.7, ge=0, le=2)
    llm_max_tokens: int = Field(default=1024, gt=0)
    max_tool_calls: int = Field(default=6, ge=1, le=32)
    knowledge_enabled: bool = False
    knowledge_scope: str = "default"
    aws_endpoint_url: str | None = None
    aws_region: str | None = None
    s3_document_bucket: str | None = None
    s3_vector_bucket: str | None = None
    s3_vector_index: str | None = None
    embedding_base_url: str = "http://127.0.0.1:8081/v1"
    embedding_model: str = "qwen3-embedding-0.6b"
    embedding_dimension: int = Field(default=1024, gt=0)
    reranker_base_url: str = "http://127.0.0.1:8082"
    reranker_model: str = "qwen3-reranker-0.6b"
    chunk_tokens: int = Field(default=400, ge=50)
    chunk_overlap: int = Field(default=60, ge=0)
    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    retrieval_context_k: int = Field(default=4, ge=1, le=20)
    retrieval_min_relevance: float = Field(default=0.5, ge=0, le=1)
    retrieval_domain_min_relevance: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens")
        if self.retrieval_context_k > self.retrieval_top_k:
            raise ValueError("retrieval_context_k exceeds retrieval_top_k")
        if self.retrieval_domain_min_relevance > self.retrieval_min_relevance:
            raise ValueError("domain relevance floor exceeds evidence floor")
        if self.knowledge_enabled and not all(
            (self.s3_document_bucket, self.s3_vector_bucket, self.s3_vector_index)
        ):
            raise ValueError("knowledge requires both S3 buckets and an existing vector index")
        return self

    @classmethod
    def from_env(cls) -> Self:
        prefix = "RAG_OPS_"
        values = {
            k: os.environ[prefix + k.upper()]
            for k in cls.model_fields
            if prefix + k.upper() in os.environ
        }
        return cls.model_validate(values)
