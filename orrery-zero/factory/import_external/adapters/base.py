"""Adapter protocol: turns a local, already-downloaded input into ``Row`` objects. No network, no execution."""
from __future__ import annotations

from typing import Any, Iterator, Protocol

from ..framework import Row
from ..intake import ContentFetcher, SchemaError  # re-exported

__all__ = ["Adapter", "SchemaError", "ContentFetcher", "RepoSignals", "MetadataJoinerProtocol"]


class RepoSignals(Protocol):
    """MidTool repo quarantine signals (mcp/agent/llm names or topics, agent config files, AI co-author trailers)."""

    def is_ai_repo(self, repo: str) -> bool: ...


class MetadataJoinerProtocol(Protocol):
    def __call__(self, row: Row) -> Any: ...


class Adapter(Protocol):
    name: str
    path_blocklist: tuple[tuple[str, str], ...]

    def units(self) -> list[str]:
        """Stable, sorted input-unit ids (parquet row group, manifest chunk, git tree)."""

    def rows(self, unit_id: str) -> Iterator[Row]:
        """Rows of one unit. Raises ``SchemaError`` when the unit does not match this adapter's schema."""

    def date_providers(self) -> list[Any]: ...

    def fetcher(self) -> Any: ...
