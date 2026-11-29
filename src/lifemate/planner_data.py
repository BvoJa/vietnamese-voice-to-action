"""Apply reviewed planner labels without changing Caller traces or the held-out split."""
from __future__ import annotations

import json
from pathlib import Path

from .data import Sample


DEFAULT_OVERRIDES = Path(__file__).resolve().parents[2] / "data/planner_app_overrides.json"


def apply_planner_overrides(samples: list[Sample], path: Path = DEFAULT_OVERRIDES) -> tuple[list[Sample], list[str]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    overrides = document["overrides"]
    by_id = {sample.id: sample for sample in samples}
    if len(by_id) != len(samples):
        raise ValueError("duplicate sample IDs in planner data")
    if set(overrides) - by_id.keys():
        raise ValueError("Planner overrides contain unknown sample IDs")
    updated = []
    for sample in samples:
        record = overrides.get(sample.id)
        if record is None:
            updated.append(sample)
            continue
        apps = record["planner_apps"]
        if (not isinstance(apps, list) or any(not isinstance(app, str) for app in apps)
                or len(apps) != len(set(apps)) or len(apps) > 5
                or not set(apps) <= set(sample.installed_apps)):
            raise ValueError(f"Invalid planner app override: {sample.id}")
        if record["gold_apps"] != sample.gold_apps or not set(sample.gold_apps) <= set(apps):
            raise ValueError(f"Planner override does not match the reviewed gold trace: {sample.id}")
        label = {**sample.label, "planner_apps": apps}
        updated.append(Sample({**sample.raw, "label": label}, sample.split, sample.root))
    return updated, sorted(overrides)
