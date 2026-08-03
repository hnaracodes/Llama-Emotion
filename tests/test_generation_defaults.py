"""NEXT_STEPS T12 — Microscope API / CLI / Modal worker generation defaults.

These tests resolve the defaults the way the surfaces actually resolve them
(a real request through the FastAPI app, a real `chat._repl` loop driven by a
stubbed stdin) and compare what each one hands to `generate_reply`, rather than
re-stating the constants in `src/config.py`.
"""

from __future__ import annotations

import builtins
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import chat as chat_cli
from src.config import CHAT_MAX_NEW_TOKENS, DEFAULT_TEMPERATURE
from src.serve import microscope_api


class _RecordingSession:
    """Minimal ChatSession stand-in for the CLI / API plumbing under test."""

    def __init__(self) -> None:
        self.affect_vector = np.zeros(32, dtype=np.float32)
        self.traits: dict[str, float] = {"engagement": 0.0}
        self.dominant_tone = "neutral"
        self.turn_index = 1
        self.affect_trajectory: list = []
        self.messages: list = []
        self.turn_metrics: list = []

    def to_log_dict(self) -> dict[str, Any]:
        return {"messages": [], "turn_metrics": []}


class _RecordingEngine:
    """Records the generation kwargs each surface resolves and passes down."""

    calls: list[dict[str, Any]] = []

    def __init__(self) -> None:
        self.session = _RecordingSession()
        self._last_affect_source = "encoder:test"

    def generate_reply(self, user_text: str, **kwargs: Any) -> dict[str, Any]:
        type(self).calls.append(dict(kwargs))
        return {
            "reply": "I hear you.",
            "traits": dict(self.session.traits),
            "dominant_tone": "neutral",
            "collapse_detected": False,
            "collapse_score": 0.0,
            "recovered": False,
            "introspection": {},
        }

    def gate_health(self) -> dict[str, Any]:
        return {"source": "trained", "warning": None}

    def cleanup(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _reset_recorder():
    _RecordingEngine.calls = []
    microscope_api._sessions.clear()
    microscope_api.set_engine_factory(_RecordingEngine)
    yield
    microscope_api._sessions.clear()
    microscope_api.set_engine_factory(None)


def _api_resolved_kwargs(payload: dict[str, Any]) -> dict[str, Any]:
    client = TestClient(microscope_api.app)
    resp = client.post("/chat", json=payload)
    assert resp.status_code == 200
    assert _RecordingEngine.calls, "engine.generate_reply was never called"
    return _RecordingEngine.calls[-1]


def _cli_resolved_kwargs(tmp_path, monkeypatch, argv: list[str]) -> dict[str, Any]:
    """Drive the real `chat._repl` loop with one message, then /quit."""
    args = chat_cli.build_arg_parser().parse_args(argv)
    args.output = str(tmp_path / "phase_chat.json")

    lines = iter(["I failed my exam today.", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda *_a, **_k: next(lines))

    engine = _RecordingEngine()
    assert chat_cli._repl(engine, modal_worker=None, args=args) == 0
    assert _RecordingEngine.calls, "engine.generate_reply was never called"
    return _RecordingEngine.calls[-1]


def test_cli_and_api_share_generation_defaults(tmp_path, monkeypatch):
    """T12: both entry points must resolve to identical generation defaults."""
    api_kwargs = _api_resolved_kwargs({"message": "I failed my exam today."})
    cli_kwargs = _cli_resolved_kwargs(tmp_path, monkeypatch, [])

    assert api_kwargs["max_new_tokens"] == cli_kwargs["max_new_tokens"]
    assert api_kwargs["temperature"] == cli_kwargs["temperature"]
    # Anchored to config so a future edit can't reconcile the two surfaces by
    # drifting both away from the documented chat generation settings.
    assert cli_kwargs["max_new_tokens"] == CHAT_MAX_NEW_TOKENS
    assert cli_kwargs["temperature"] == DEFAULT_TEMPERATURE


def test_modal_worker_shares_generation_defaults():
    """`chat.py --modal` must behave like `chat.py --local`."""
    from run_chat import worker_generation_defaults

    defaults = worker_generation_defaults()
    cli_args = chat_cli.build_arg_parser().parse_args([])
    request_defaults = microscope_api.ChatRequest(message="hi")

    assert defaults["max_new_tokens"] == cli_args.max_new_tokens
    assert defaults["temperature"] == cli_args.temperature
    assert defaults["max_new_tokens"] == request_defaults.max_new_tokens
    assert defaults["temperature"] == request_defaults.temperature


def test_introspection_default_diverges_only_through_named_constants(
    tmp_path, monkeypatch
):
    """The one intentional divergence (docs/chat_hardening_plan.md line 44) is
    introspection, and each surface must resolve it from its named constant."""
    from run_chat import WORKER_RETURN_INTROSPECTION

    api_kwargs = _api_resolved_kwargs({"message": "hello"})
    cli_kwargs = _cli_resolved_kwargs(tmp_path, monkeypatch, [])

    assert api_kwargs["return_introspection"] is (
        microscope_api.MICROSCOPE_RETURN_INTROSPECTION
    )
    assert cli_kwargs["return_introspection"] is chat_cli.CLI_RETURN_INTROSPECTION
    assert WORKER_RETURN_INTROSPECTION is chat_cli.CLI_RETURN_INTROSPECTION
    assert (
        microscope_api.MICROSCOPE_RETURN_INTROSPECTION
        is not chat_cli.CLI_RETURN_INTROSPECTION
    )


def test_cli_introspect_flag_and_api_overrides_reach_the_engine(
    tmp_path, monkeypatch
):
    """Both surfaces expose the same knobs, not just the same defaults."""
    cli_kwargs = _cli_resolved_kwargs(
        tmp_path, monkeypatch, ["--introspect", "--max-new-tokens", "64", "--temperature", "0.0"]
    )
    assert cli_kwargs["return_introspection"] is True
    assert cli_kwargs["max_new_tokens"] == 64
    assert cli_kwargs["temperature"] == 0.0

    api_kwargs = _api_resolved_kwargs(
        {
            "message": "hello",
            "return_introspection": False,
            "max_new_tokens": 64,
            "temperature": 0.0,
        }
    )
    assert api_kwargs["return_introspection"] is False
    assert api_kwargs["max_new_tokens"] == 64
    assert api_kwargs["temperature"] == 0.0
