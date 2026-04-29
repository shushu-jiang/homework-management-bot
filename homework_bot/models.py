from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from homework_bot.school_week import beijing_now


@dataclass(slots=True)
class HomeworkEntry:
    weekday: str
    subject: str
    homework: str
    source_excerpt: str = ""
    created_at: str = field(default_factory=lambda: beijing_now().isoformat(timespec="seconds"))
    source_trigger_hash: str = ""
    iso_year: int = 0
    iso_week: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HomeworkEntry":
        return cls(**data)


@dataclass(slots=True)
class ParsedHomework:
    summary: str
    entries: list[HomeworkEntry]


@dataclass(slots=True)
class ChatSnapshot:
    text: str
    captured_at: datetime
    fingerprint: str
