"""One explicit startup configuration, independent of any cloud control plane."""

from __future__ import annotations

import os
from typing import Literal, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    llm_provider: Literal["local", "cloud"] = "local"
    local_llm_base_url: str = "http://127.0.0.1:8080/v1"
    local_llm_model: str = "rag-ops-model"
    local_llm_api_key: SecretStr | None = None
    cloud_llm_base_url: str | None = None
    cloud_llm_model: str | None = None
    cloud_llm_api_key: SecretStr | None = None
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
    embedding_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "qwen3-embedding-0.6b"
    embedding_dimension: int = Field(default=1024, gt=0)
    reranker_base_url: str | None = None
    reranker_api_key: SecretStr | None = None
    reranker_model: str = "qwen3-reranker-0.6b"
    tokenizer_base_url: str | None = None
    chunk_tokens: int = Field(default=400, ge=50)
    chunk_overlap: int = Field(default=60, ge=0)
    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    retrieval_context_k: int = Field(default=4, ge=1, le=20)
    retrieval_min_relevance: float = Field(default=0.5, ge=0, le=1)
    retrieval_domain_min_relevance: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.llm_provider == "cloud":
            if not (
                self.cloud_llm_base_url
                and self.cloud_llm_model
                and self.cloud_llm_model.strip()
                and self.cloud_llm_api_key
                and self.cloud_llm_api_key.get_secret_value().strip()
            ):
                raise ValueError("cloud requires an explicit endpoint, model and API key")
            _validate_url(self.cloud_llm_base_url, https_only=True)
        else:
            if not self.local_llm_model.strip():
                raise ValueError("local requires a model name")
            _validate_url(self.local_llm_base_url)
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
        if self.knowledge_enabled:
            if not self.embedding_base_url or not self.reranker_base_url:
                raise ValueError("knowledge requires explicit embedding and reranker endpoints")
            _validate_url(self.embedding_base_url)
            _validate_url(self.reranker_base_url)
            if self.tokenizer_base_url:
                _validate_url(self.tokenizer_base_url)
        return self

    @classmethod
    def from_env(cls) -> Self:
        prefix = "RAG_OPS_"
        if any(
            prefix + name in os.environ for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")
        ):
            raise ValueError("replace legacy LLM settings with LOCAL_LLM_* or CLOUD_LLM_*")
        values = {
            k: os.environ[prefix + k.upper()]
            for k in cls.model_fields
            if prefix + k.upper() in os.environ
        }
        return cls.model_validate(values)


def _validate_url(value: str, *, https_only: bool = False) -> None:
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL:
        raise ValueError("invalid endpoint URL") from None
    schemes = ("https",) if https_only else ("http", "https")
    if url.scheme not in schemes or not url.host or url.userinfo or url.query or url.fragment:
        raise ValueError("endpoint must be an absolute HTTP(S) URL without credentials or query")
