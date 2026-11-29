"""App-level planner: one model call, ranked installed-app shortlist."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .catalog import Catalog
from .data import PreparedSample
from .llm import ChatBackend, GenerationSettings
from .prompts import planner_messages
from .text import extract_json_values, fold, token_f1, tokens, unique_preserve


@dataclass
class PlanDecision:
    apps: list[str] = field(default_factory=list)
    raw_text: str = ""
    parsed: bool = False
    error: str | None = None
    fallback: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "apps": self.apps,
            "parsed": self.parsed,
            "error": self.error,
            "fallback": self.fallback,
        }


def _normalise_app(token: Any, catalog: Catalog, installed: set[str]) -> str | None:
    if token is None:
        return None
    text = str(token).strip().strip("\"'`")
    if not text:
        return None
    low = fold(text)
    if low in installed:
        return low
    # Tolerate "weather (Thời tiết)" or "app: weather".
    text = re.sub(r"^(app|ứng dụng|ung dung)\s*[:=-]\s*", "", text, flags=re.I)
    low = fold(text)
    if low in installed:
        return low
    alias = catalog.app_name_map()
    if low in alias and alias[low] in installed:
        return alias[low]
    # Try the first token / id-like substring.
    for match in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text):
        key = fold(match)
        if key in installed:
            return key
        if key in alias and alias[key] in installed:
            return alias[key]
    return None


def parse_plan(
    text: str,
    catalog: Catalog,
    installed_apps: dict[str, Any] | Iterable[str],
    top_k: int = 4,
) -> PlanDecision:
    installed = set(catalog.installed_app_ids(installed_apps))
    raw_apps: list[Any] | None = None
    parsed = False
    explicit_empty = False
    for value in extract_json_values(text or ""):
        if isinstance(value, dict):
            if "apps" in value:
                raw_apps = value.get("apps")
                if isinstance(raw_apps, str):
                    raw_apps = [raw_apps]
                if raw_apps is None:
                    raw_apps = []
                explicit_empty = not raw_apps or bool(value.get("no_app"))
                parsed = True
                break
            if "app" in value:
                raw_apps = [value.get("app")]
                parsed = True
                break
        elif isinstance(value, list):
            raw_apps = value
            parsed = True
            break
    if raw_apps is None:
        # Last-resort recovery: scan the model output for installed ids.
        raw_apps = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", text or "")
    apps: list[str] = []
    for token in raw_apps or []:
        app = _normalise_app(token, catalog, installed)
        if app:
            apps.append(app)
    apps = unique_preserve(apps)
    if explicit_empty:
        apps = []
    return PlanDecision(apps=apps[: max(0, top_k)], raw_text=text or "", parsed=parsed and (parsed or explicit_empty))


class Planner:
    def __init__(
        self,
        backend: ChatBackend,
        catalog: Catalog,
        *,
        top_k: int = 4,
        max_new_tokens: int = 120,
        max_history_chars: int = 3200,
        seed: int = 13,
    ):
        self.backend = backend
        self.catalog = catalog
        self.top_k = int(top_k)
        self.max_new_tokens = int(max_new_tokens)
        self.max_history_chars = int(max_history_chars)
        self.seed = int(seed)

    def plan(self, prepared: PreparedSample) -> PlanDecision:
        messages = planner_messages(
            prepared,
            self.catalog,
            top_k=self.top_k,
            max_history_chars=self.max_history_chars,
        )
        try:
            raw = self.backend.complete(
                messages,
                GenerationSettings(max_new_tokens=self.max_new_tokens, temperature=0.0, seed=self.seed),
            )
        except Exception as exc:  # the runtime should still be able to answer with a fallback
            return PlanDecision(apps=[], raw_text="", parsed=False, error=f"{type(exc).__name__}: {exc}")
        decision = parse_plan(raw, self.catalog, prepared.sample.installed_apps, self.top_k)
        if not decision.parsed:
            decision.fallback = True
            decision.apps = lexical_fallback(prepared, self.catalog, self.top_k)
        return decision


class GoldPlanner:
    """Debug-only oracle planner used to isolate caller errors from planner errors."""

    def __init__(self, catalog: Catalog, top_k: int = 4):
        self.catalog = catalog
        self.top_k = int(top_k)

    def plan(self, prepared: PreparedSample) -> PlanDecision:
        installed = set(self.catalog.installed_app_ids(prepared.sample.installed_apps))
        apps = [a for a in prepared.sample.gold_apps if a in installed]
        return PlanDecision(apps=apps[: self.top_k], raw_text="", parsed=True)


class EmptyPlanner:
    def __init__(self, catalog: Catalog | None = None):
        self.catalog = catalog

    def plan(self, prepared: PreparedSample) -> PlanDecision:
        return PlanDecision(apps=[], raw_text="", parsed=True)


def lexical_fallback(prepared: PreparedSample, catalog: Catalog, top_k: int) -> list[str]:
    """Cheap recovery when a prompt-only planner emits unparseable text.

    This is a safety net, not the intended router: it only runs when parsing fails.
    """
    request = fold(prepared.request_text)
    request_tokens = tokens(request)
    scored: list[tuple[float, str]] = []
    for app_id in catalog.installed_app_ids(prepared.sample.installed_apps):
        app = catalog.apps[app_id]
        haystack = " ".join([app.id, app.name_vi, app.description] + [t.name + " " + t.description for t in app.tools])
        hay_tokens = tokens(haystack)
        overlap = len(request_tokens & hay_tokens)
        if not overlap:
            continue
        score = token_f1(request, haystack) + 0.02 * overlap
        scored.append((score, app_id))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [app_id for _, app_id in scored[: max(0, top_k)]]
