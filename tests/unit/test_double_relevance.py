from typing import Any

from rag_ops_guard.agent.core import Agent, TaskStatus
from rag_ops_guard.domain.models import QueryContext
from rag_ops_guard.knowledge.keys import KeyLayout
from rag_ops_guard.knowledge.tools import SearchDocumentsTool
from rag_ops_guard.ports.interfaces import ModelTurn
from rag_ops_guard.retrieval.hybrid import KnowledgeSearch
from tests.fixtures.builders import evidence
from tests.fixtures.fakes import (
    FakeEmbeddingProvider,
    FakeObjectStore,
    FakeReranker,
    FakeVectorStore,
)
from tests.unit.test_agent_runtime import Model


class DropResolver:
    def resolve(self, _items: list[Any], _context: QueryContext, limit: int = 5) -> list[Any]:
        return []


class KeepResolver:
    def resolve(self, items: list[Any], _context: QueryContext, limit: int = 5) -> list[Any]:
        return items[:limit]


def _search(
    resolver: Any,
    *,
    score: float = 0.91,
    domain_floor: float = 0.5,
    grounded_floor: float = 0.5,
) -> KnowledgeSearch:
    item = evidence(text="Widget policy contains the internal deployment rules.")
    item.chunk.title = "Widget Policy"
    objects = FakeObjectStore()
    objects.put_text(
        KeyLayout("default").chunk_key(item.chunk.logical_id, item.chunk.version, 0),
        item.chunk.model_dump_json(),
    )
    return KnowledgeSearch(
        embeddings=FakeEmbeddingProvider(),
        vectors=FakeVectorStore(evidence=[item]),
        objects=objects,
        resolver=resolver,
        reranker=FakeReranker(default_score=score, default_relevant=True),
        candidate_k=5,
        context_k=2,
        min_relevance=grounded_floor,
        domain_min_relevance=domain_floor,
    )


def test_domain_score_before_governance_and_grounding_after() -> None:
    removed = _search(DropResolver()).search("widget policy", QueryContext())
    assert removed.domain_relevance == 0.91
    assert removed.grounded_relevance == 0
    assert not removed.admitted
    kept = _search(KeepResolver()).search("widget policy", QueryContext())
    assert kept.domain_relevance == kept.grounded_relevance == 0.91
    assert kept.supported


def test_domain_floor_prohibits_grounding_even_when_evidence_floor_is_lower() -> None:
    result = _search(KeepResolver(), score=0.70, domain_floor=0.80, grounded_floor=0.60).search(
        "widget policy", QueryContext()
    )
    assert result.domain_relevance == result.grounded_relevance == 0.70
    assert not result.domain_related and not result.admitted and not result.supported


def test_direct_answer_does_not_search_even_when_knowledge_tool_registered() -> None:
    class NeverSearch:
        def search(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("unexpected retrieval")

    model = Model([ModelTurn(content="eight")])
    agent = Agent(model, [SearchDocumentsTool(NeverSearch())])  # type: ignore[arg-type]
    result = agent.run("How many planets orbit the sun?")
    assert result.status == TaskStatus.COMPLETED
    assert not result.observations
    assert len(model.messages) == 1
