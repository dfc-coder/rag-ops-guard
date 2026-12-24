from __future__ import annotations

from dataclasses import dataclass

from rag_ops_guard.domain.models import Chunk, DocumentStatus, QueryContext
from rag_ops_guard.knowledge.keys import KeyLayout
from rag_ops_guard.ports import ObjectStore


@dataclass(frozen=True)
class CatalogEntry:
    title: str
    document_type: str
    system: str
    version: str


class KnowledgeCatalog:
    def __init__(self, objects: ObjectStore, key_layout: KeyLayout | None = None) -> None:
        self._objects = objects
        self._keys = key_layout or KeyLayout("default")

    def entries(self, context: QueryContext | None = None) -> list[CatalogEntry]:
        context = context or QueryContext()
        seen: set[tuple[str, str]] = set()
        entries: list[CatalogEntry] = []
        for key in self._objects.list_keys(self._keys.chunks_prefix):
            if not key.endswith(".json"):
                continue
            chunk = Chunk.model_validate_json(self._objects.get_text(key))
            meta = chunk.metadata
            if meta.status is not None and meta.status != DocumentStatus.ACTIVE:
                continue
            if context.system and meta.system is not None and meta.system != context.system:
                continue
            if (
                context.environment
                and meta.environment is not None
                and meta.environment not in {context.environment, "all"}
            ):
                continue
            identity = (meta.logical_id, meta.version)
            if identity in seen:
                continue
            seen.add(identity)
            entries.append(
                CatalogEntry(
                    title=meta.title,
                    document_type=meta.document_type.value if meta.document_type else "document",
                    system=meta.system or "general",
                    version=meta.version,
                )
            )
        return sorted(entries, key=lambda item: (item.document_type, item.title.casefold()))
