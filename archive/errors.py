"""Exception hierarchy. Frozen contract (RULES R1)."""


class ArchiveError(Exception):
    """Base for every error Archive raises on purpose."""


class NotFound(ArchiveError):
    """A node, edge, episode or task id does not exist."""


class DuplicateId(ArchiveError):
    """An id that must be new already exists."""


class EmbedderMismatch(ArchiveError):
    """A vector from one embedder met a store or query of another (R10)."""


class BudgetExceeded(ArchiveError):
    """Short-term memory alone does not fit the model's context window."""


class NoActiveTask(ArchiveError):
    """An operation needs a current task and there is none."""


class ConfigError(ArchiveError):
    """Invalid configuration or missing optional dependency."""


class LockTimeout(ArchiveError):
    """The memory file (or another thread's operation) stayed locked longer than the timeout."""


class UserError(ArchiveError, ValueError):
    """A user name or user-scoped operation that is not allowed."""


class FileError(ArchiveError):
    """A file Archive cannot take: unreadable, unknown id, wrong kind (vB4.2)."""


class FileLimitError(FileError):
    """A file over a limit: size, pages, pixels, duration, expansion ratio or time (vB4.2)."""


class ProcessorUnavailable(ConfigError):
    """A file processor lacks a library, a model or a converter; the message names the command."""
