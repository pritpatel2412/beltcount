"""JSONL event logging per architecture spec §9."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

EventType = Literal["COUNT", "STATE", "SLIP", "RECONCILE", "FLAG", "CROSS_REV"]
ConfLevel = Literal["high", "med", "low"]

VALID_EVENT_TYPES: frozenset[str] = frozenset(
    {"COUNT", "STATE", "SLIP", "RECONCILE", "FLAG", "CROSS_REV"}
)
VALID_CONF_LEVELS: frozenset[str] = frozenset({"high", "med", "low"})


@dataclass
class BeltEvent:
    """Structured event emitted to events.jsonl."""

    t: float
    type: EventType
    count: int
    v_belt: float
    conf: ConfLevel
    frame: int
    id: int | None = None
    v_obj: float | None = None
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize event into spec §9 dictionary format."""
        if self.type not in VALID_EVENT_TYPES:
            raise ValueError(f"Invalid event type: {self.type}")
        if self.conf not in VALID_CONF_LEVELS:
            raise ValueError(f"Invalid conf level: {self.conf}")
        payload: dict[str, Any] = {
            "t": round(float(self.t), 4),
            "type": self.type,
            "count": int(self.count),
            "v_belt": round(float(self.v_belt), 4),
            "conf": self.conf,
            "frame": int(self.frame),
        }
        if self.id is not None:
            payload["id"] = int(self.id)
        if self.v_obj is not None:
            payload["v_obj"] = round(float(self.v_obj), 4)
        if self.extra:
            for k, v in self.extra.items():
                if k not in payload:
                    payload[k] = v
        return payload


class EventWriter:
    """Append-only JSONL event log writer."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("w", encoding="utf-8")
        self.events: list[dict[str, Any]] = []

    def emit(self, event: BeltEvent) -> dict[str, Any]:
        """Validate, serialize, write, and buffer one event."""
        record = event.to_dict()
        self._fp.write(json.dumps(record) + "\n")
        self._fp.flush()
        self.events.append(record)
        return record

    def close(self) -> None:
        """Close the underlying JSONL file handle."""
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> EventWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
