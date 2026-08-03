"""Emotion Microscope API — live affect introspection (Track E)."""

from __future__ import annotations

import os
from typing import Any, Callable

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.config import CHAT_MAX_NEW_TOKENS, DEFAULT_TEMPERATURE

app = FastAPI(title="Llama-Emotion Microscope")

# NEXT_STEPS T12 / docs/chat_hardening_plan.md gap 6: the API and the CLI used
# to diverge on generation defaults, so the web UI and `chat.py` could produce
# different behavior from identical input. Generation defaults now come from
# src/config.py on both surfaces; the only remaining divergence is introspection,
# which is a *reporting* choice rather than a generation parameter and is
# declared explicitly below.
#
# Divergence justified: the Microscope UI exists to render live introspection
# (rolling KL vs hooks-off, effective affect norm), so this surface asks for it
# by default. It costs two extra forward passes per turn, which is why it is not
# the shared default — the CLI opts in with `--introspect`.
MICROSCOPE_RETURN_INTROSPECTION = True

# Allow the Vite/React web UI (local dev + deployed static origin).
_cors_origins = os.environ.get(
    "CHAT_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine_factory: Callable[[], Any] | None = None
_shared_engine: Any | None = None
_sessions: dict[str, Any] = {}


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    max_new_tokens: int = CHAT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    return_introspection: bool = MICROSCOPE_RETURN_INTROSPECTION


def set_engine_factory(factory: Callable[[], Any] | None) -> None:
    """Test hook: inject mock ChatEngine factory."""
    global _engine_factory
    _engine_factory = factory


def set_shared_engine(engine: Any | None) -> None:
    """Production hook: one warm ChatEngine (Modal GPU worker / web deploy)."""
    global _shared_engine
    _shared_engine = engine


def _get_engine(session_id: str):
    if _shared_engine is not None:
        return _shared_engine
    if session_id not in _sessions:
        if _engine_factory is not None:
            _sessions[session_id] = _engine_factory()
        else:
            from src.llm.loader import load_quantized_llama
            from src.chat.engine import ChatEngine

            model, tokenizer = load_quantized_llama()
            _sessions[session_id] = ChatEngine(model, tokenizer)
    return _sessions[session_id]


@app.get("/state/{session_id}")
def get_state(session_id: str = "default") -> dict[str, Any]:
    if session_id not in _sessions:
        return {"source": "none", "session_id": session_id, "ok": False}
    engine = _sessions[session_id]
    vec = engine.session.affect_vector
    return {
        "ok": True,
        "session_id": session_id,
        "source": engine._last_affect_source or "encoder:pending",
        "dominant_tone": engine.session.dominant_tone,
        "traits": dict(engine.session.traits),
        "turn_index": engine.session.turn_index,
        "affect_vector": vec.tolist() if vec is not None else None,
        "affect_trajectory": engine.session.affect_trajectory,
    }


def _gate_health_from_engine(engine: Any) -> dict[str, Any]:
    gate_health_fn = getattr(engine, "gate_health", None)
    return gate_health_fn() if callable(gate_health_fn) else {}


@app.post("/reset/{session_id}")
def reset_session(session_id: str = "default") -> dict[str, str]:
    if _shared_engine is not None:
        reset_fn = getattr(_shared_engine, "reset_conversation", None)
        if callable(reset_fn):
            reset_fn()
        return {"status": "reset", "session_id": session_id}
    if session_id in _sessions:
        eng = _sessions.pop(session_id)
        eng.cleanup()
    return {"status": "reset", "session_id": session_id}


@app.get("/health")
def health_global() -> dict[str, Any]:
    """Liveness + aggregate gate status (no session required)."""
    if _shared_engine is not None:
        gate = _gate_health_from_engine(_shared_engine)
        return {"ok": True, "sessions": 1, "shared": True, "gate": gate}
    if not _sessions:
        return {"ok": True, "sessions": 0, "gate": None}
    gate = _gate_health_from_engine(next(iter(_sessions.values())))
    return {"ok": True, "sessions": len(_sessions), "gate": gate}


@app.get("/health/{session_id}")
def health(session_id: str = "default") -> dict[str, Any]:
    """Phase 5 (docs/chat_hardening_plan.md): gate provenance for a live
    session, so callers can detect an untrained/stale-version gate without
    parsing a full chat response."""
    if _shared_engine is not None:
        gate = _gate_health_from_engine(_shared_engine)
        return {"ok": True, "session_id": session_id, "shared": True, "gate": gate}
    if session_id not in _sessions:
        return {"ok": False, "session_id": session_id, "reason": "no active session"}
    gate = _gate_health_from_engine(_sessions[session_id])
    return {"ok": True, "session_id": session_id, "gate": gate}


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    engine = _get_engine(req.session_id)
    result = engine.generate_reply(
        req.message,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        return_introspection=req.return_introspection,
    )
    vec = engine.session.affect_vector
    return {
        "reply": result["reply"],
        "source": result.get("affect_source", ""),
        "encoder_source": result.get("encoder_source"),
        "gate_source": result.get("gate_source"),
        "gate_version": result.get("gate_version"),
        "gate_healthy": result.get("gate_healthy"),
        "amygdala_source": result.get("amygdala_source"),
        "dominant_tone": result.get("dominant_tone"),
        "traits": result.get("traits"),
        "affect_vector": vec.tolist() if vec is not None else None,
        "collapse_detected": result.get("collapse_detected", False),
        "collapse_score": result.get("collapse_score", 0.0),
        "recovered": result.get("recovered", False),
        "introspection": result.get("introspection", {}),
    }
