"""Security-hardened LangGraph PostgreSQL checkpoint construction."""

from __future__ import annotations

from types import ModuleType

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from mosaic.agents import models as agent_models
from mosaic.domain import models as domain_models
from mosaic.storage.postgres import PostgresDatabase


class PostgresCheckpointStore:
    """Expose a configured saver and one-time schema setup command."""

    def __init__(self, database: PostgresDatabase) -> None:
        serializer = JsonPlusSerializer(
            pickle_fallback=False,
            allowed_msgpack_modules=_trusted_checkpoint_types(
                domain_models,
                agent_models,
            ),
        )
        self.saver = PostgresSaver(database.pool, serde=serializer)

    def setup(self) -> None:
        self.saver.setup()


def _trusted_checkpoint_types(*modules: ModuleType) -> list[type[object]]:
    trusted: list[type[object]] = []
    for module in modules:
        for value in vars(module).values():
            if isinstance(value, type) and value.__module__ == module.__name__:
                trusted.append(value)
    return trusted
