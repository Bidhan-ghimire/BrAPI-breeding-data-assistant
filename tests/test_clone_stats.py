"""Offline checks for the README badge and rolling clone history."""

import runpy
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

import pytest

tracker = runpy.run_path(str(Path(__file__).resolve().parents[1] / ".github/scripts/clone_stats.py"))
reconcile = tracker["reconcile"]
badge = tracker["badge"]
HISTORY = "date_utc,clones\n2026-12-08,1\n2026-12-09,1\n"
TODAY = date(2026, 12, 12)


def report(*counts):
    return {
        "count": sum(n for _, n in counts),
        "clones": [
            {"timestamp": f"2026-12-{day:02d}T00:00:00Z", "count": n, "uniques": 1}
            for day, n in counts
        ],
    }


def test_revisions_and_reruns_preserve_older_days_and_count_each_day_once():
    window = report((9, 3), (10, 0), (11, 2), (12, 7))
    days = reconcile(HISTORY, window, TODAY)
    assert list(days.values()) == [1, 3, 0, 2]
    saved = "date_utc,clones\n" + "".join(f"{d},{n}\n" for d, n in days.items())
    assert reconcile(saved, window, TODAY) == days
    title = ElementTree.fromstring(badge(days)).get("aria-label")
    assert title == "Clones since Dec 8, 2026 through 2026-12-11 UTC · 6"


def test_before_start_and_partial_day_are_excluded():
    days = reconcile(HISTORY, report((7, 20), (8, 1), (9, 1), (12, 4)), TODAY)
    assert sum(days.values()) == 2
    assert min(days) == date(2026, 12, 8)
    assert max(days) == date(2026, 12, 9)


def test_gap_is_marked_as_a_lower_bound_until_backfilled():
    days = reconcile(HISTORY, report((11, 1)), TODAY)
    assert "≥3" in badge(days)
    repaired = reconcile(HISTORY, report((10, 0), (11, 1)), TODAY)
    assert "≥" not in badge(repaired)


@pytest.mark.parametrize("invalid", [
    report(), report((10, -1)), report((10, 1), (10, 2)), report((13, 2)),
    {**report((10, 1)), "count": 50},
])
def test_invalid_reports_are_rejected(invalid):
    with pytest.raises(ValueError):
        reconcile(HISTORY, invalid, TODAY)


def test_a_truncated_history_cannot_reset_the_counter():
    with pytest.raises(ValueError):
        reconcile("date_utc,clones\n2026-12-09,1\n", report((10, 2)), TODAY)
