"""Reconcile GitHub's rolling clone report with the saved UTC calendar days."""

import csv
import json
from datetime import date, datetime, timezone
from pathlib import Path

START = date(2026, 12, 8)
HEADER = "date_utc,clones"


def reconcile(previous, report, today):
    rows = csv.reader(previous.splitlines())
    if next(rows, None) != HEADER.split(","):
        raise ValueError("Invalid clone history header")
    history = {}
    for key, count in rows:
        day = date.fromisoformat(key)
        if not START <= day < today or day in history or not count.isdecimal():
            raise ValueError("Invalid day or count in clone history")
        history[day] = int(count)
    if START not in history:
        raise ValueError("Missing start of clone history")

    daily = {}
    for entry in report["clones"]:
        day = datetime.strptime(entry["timestamp"], "%Y-%m-%dT00:00:00Z").date()
        count = entry["count"]
        if type(count) is not int or count < 0 or day in daily or day > today:
            raise ValueError("Invalid day or count in GitHub report")
        daily[day] = count
    if not daily or sum(daily.values()) != report["count"]:
        raise ValueError("Incomplete GitHub report")

    # Re-read overlapping days to pick up corrections. Ignore today's partial count.
    history.update({day: n for day, n in daily.items() if START <= day < today})
    return dict(sorted(history.items()))


def badge(history):
    latest = max(history)
    gaps = (latest - START).days + 1 - len(history)
    total = f"{sum(history.values()):,}"
    if gaps:
        print(f"::warning::Missing {gaps} days in clone history. Displaying a lower bound.")
        total = "≥" + total
    label = "Clones since Dec 8, 2026"
    title = f"{label} through {latest.isoformat()} UTC · {total}"
    right = max(34, 9 * len(total) + 16)
    width = 166 + right
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="22" role="img" aria-label="{title}">
  <title>{title}</title>
  <clipPath id="outline"><rect width="{width}" height="22" rx="4"/></clipPath>
  <g clip-path="url(#outline)">
    <rect width="166" height="22" fill="#334155"/>
    <rect x="166" width="{right}" height="22" fill="#087766"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="Verdana,DejaVu Sans,sans-serif" font-size="11">
    <text x="83" y="15">{label}</text>
    <text x="{166 + right / 2:g}" y="15" font-weight="bold">{total}</text>
  </g>
</svg>
"""


if __name__ == "__main__":
    history = reconcile(
        Path("previous.csv").read_text(encoding="utf-8"),
        json.loads(Path("traffic.json").read_text(encoding="utf-8")),
        datetime.now(timezone.utc).date(),
    )
    lines = [HEADER, *(f"{day},{count}" for day, count in history.items())]
    Path("clones.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    Path("clones.svg").write_text(badge(history), encoding="utf-8", newline="\n")
    print(f"{sum(history.values())} clones over {len(history)} days through {max(history)} UTC.")
