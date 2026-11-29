"""LifeMate planner -> caller agent for ZAC 2026.

Core flow:
    planner: installed app descriptions -> ranked app shortlist
    caller: full schemas for focused apps + compact fallback -> one action/turn
    resolver: symbolic refs, exact ids, Vietnamese dates/times, money, enums
    runtime: exactly one ToolEnv per sample, every call recorded for submission
"""
from .caller import Caller, CallerAction, parse_caller_action
from .catalog import AppSpec, Catalog, ToolSpec
from .data import PreparedSample, Sample, load_samples, prepare_sample
from .planner import GoldPlanner, PlanDecision, Planner, parse_plan
from .resolvers import ResolutionContext, ResolutionError, resolve_arguments
from .runtime import AgentConfig, LifeMateAgent, RunResult, make_tool_env
from .scoring import SampleScore, aggregate, evaluate_predictions, score_prediction

__all__ = [
    "AgentConfig",
    "AppSpec",
    "Caller",
    "CallerAction",
    "Catalog",
    "GoldPlanner",
    "LifeMateAgent",
    "PlanDecision",
    "Planner",
    "PreparedSample",
    "ResolutionContext",
    "ResolutionError",
    "RunResult",
    "Sample",
    "SampleScore",
    "ToolSpec",
    "aggregate",
    "evaluate_predictions",
    "load_samples",
    "make_tool_env",
    "parse_caller_action",
    "parse_plan",
    "prepare_sample",
    "resolve_arguments",
    "score_prediction",
]
