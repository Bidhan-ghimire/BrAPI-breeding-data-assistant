"""Public BrAPI v2 sources available to the hosted chat. Visitors choose a name, never a URL."""
from __future__ import annotations

from dataclasses import dataclass, replace

from brapi_assistant.brapi_client import Settings


@dataclass(frozen=True)
class Database:
    crop: str
    url: str
    example: str


DEFAULT = "SweetPotatoBase"
SOURCES = {
    DEFAULT: Database("Sweet potato", "https://sweetpotatobase.org/brapi/v2",
                      "In study 05DISE178HFLNO7, what is the pooled mean of the variable 'Reaction to Fusarium Wilt estimating 0-5'?"),
    "CassavaBase": Database("Cassava", "https://cassavabase.org/brapi/v2", "List traits with root"),
    "YamBase": Database("Yam", "https://yambase.org/brapi/v2", "List traits with tuber"),
    "MusaBase": Database("Banana and plantain", "https://musabase.org/brapi/v2", "List traits with bunch"),
}
# Only verified public servers may receive queries. On 2026-12-23 the other three
# required login and permission for studies, variables and serverinfo (HTTP 401).
ENABLED = (DEFAULT,)


def choices() -> list[tuple[str, str]]:
    """Show access status in the menu. A label never grants permission to query."""
    return [(f"{name} · {db.crop}" + ("" if name in ENABLED else " · Access required"), name)
            for name, db in SOURCES.items()]


def source(name: str) -> Database:
    if name not in ENABLED:
        raise ValueError("Choose an available breeding database.")
    return SOURCES[name]


def for_run(settings: Settings, name: str | None) -> Settings:
    """Bind a single immutable settings object without writing to the process environment."""
    return settings if name is None else replace(settings, base_url=source(name).url)
