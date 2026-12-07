"""Extension plugin protocol and host registration helpers for custom metrics."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from movement_core.metrics import MetricRegistry, MetricRegistryError


@runtime_checkable
class MetricPlugin(Protocol):
    """Protocol implemented by external domain metric plugins (outside MovementCore)."""

    @property
    def plugin_id(self) -> str: ...

    @property
    def version(self) -> str: ...

    def register_metrics(self, registry: MetricRegistry) -> None: ...


def apply_metric_plugins(
    registry: MetricRegistry,
    plugins: Iterable[MetricPlugin],
) -> tuple[str, ...]:
    """Validate and apply ``plugins`` onto a session-owned ``MetricRegistry``."""
    if not isinstance(registry, MetricRegistry):
        raise TypeError("registry must be a MetricRegistry instance")
    applied: list[str] = []
    seen_ids: set[str] = set()
    for plugin in plugins:
        if not isinstance(plugin, MetricPlugin):
            raise TypeError(f"Plugin {plugin!r} does not implement MetricPlugin")
        pid = plugin.plugin_id
        ver = plugin.version
        if not isinstance(pid, str) or not pid.strip():
            raise MetricRegistryError("MetricPlugin.plugin_id must be a non-empty string")
        if not isinstance(ver, str) or not ver.strip():
            raise MetricRegistryError("MetricPlugin.version must be a non-empty string")
        if pid in seen_ids:
            raise MetricRegistryError(f"Duplicate plugin_id {pid!r}")
        seen_ids.add(pid)
        plugin.register_metrics(registry)
        applied.append(pid)
    return tuple(applied)
