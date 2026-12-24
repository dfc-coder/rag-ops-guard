class RagOpsError(Exception):
    """Base domain error."""


class DocumentValidationError(RagOpsError):
    """Raised when a knowledge document is invalid."""


class EvidenceConflictError(RagOpsError):
    """Raised when equally authoritative active documents cannot be resolved safely."""
