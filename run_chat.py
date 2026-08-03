"""
Modal persistent chat worker — warm GPU with W4 Llama + affective hooks.

Usage:
  modal run run_chat.py --help
  .venv\\Scripts\\python.exe chat.py --modal
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

from src.common import app, gpu_kwargs, image, model_volume
from src.config import (
    ARTIFACTS_MOUNT,
    CHAT_HOOK_STRENGTH,
    CHAT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    MODEL_ID,
)

# NEXT_STEPS T12: this worker is a transport for `chat.py --modal`, not a
# user-facing surface of its own, so a `--modal` session must resolve to exactly
# the same generation defaults as a `--local` one. Callers pass `None` to mean
# "use the shared default"; the defaults themselves come from src/config.py.
# Introspection stays off unless the caller asks for it, mirroring
# chat.CLI_RETURN_INTROSPECTION (it costs two extra forward passes per turn and
# the CLI has nowhere to render it).
WORKER_RETURN_INTROSPECTION = False


def worker_generation_defaults() -> dict[str, Any]:
    """Resolved defaults used by `chat_turn` when the caller passes None."""
    return {
        "max_new_tokens": CHAT_MAX_NEW_TOKENS,
        "temperature": DEFAULT_TEMPERATURE,
        "return_introspection": WORKER_RETURN_INTROSPECTION,
    }


@app.cls(image=image, **gpu_kwargs())
class EmotionalChatWorker:
    """Load model once; serve chat_turn and refresh_affect."""

    @modal.enter()
    def setup(self) -> None:
        from src.chat.engine import ChatEngine
        from src.llm.loader import load_quantized_llama

        self.model, self.tokenizer = load_quantized_llama()
        self.engine = ChatEngine(
            self.model,
            self.tokenizer,
            hook_strength=CHAT_HOOK_STRENGTH,
        )
        # Phase 4 (docs/chat_hardening_plan.md): a warm worker serving real
        # users must fail fast rather than silently serve an untrained
        # (random-init) gate — a version mismatch is only a warning, since
        # that's still a real trained checkpoint, just possibly predating
        # the v3.1 hardening pass.
        health = self.engine.gate_health()
        if health["source"] != "trained":
            raise RuntimeError(
                "EmotionalChatWorker refusing to serve: "
                f"{health['warning']}"
            )
        if health["warning"]:
            print(f"[EmotionalChatWorker] WARNING: {health['warning']}")
        # Initial affect from empty/synthetic transcript seed
        self.engine.session.dominant_tone = "neutral"
        self.engine.session.traits = {
            "engagement": 0.0,
            "arousal": 0.0,
            "tension": 0.0,
            "warmth": 0.0,
            "stability": 1.0,
            "shift": 0.0,
        }

    @modal.method()
    def chat_turn(
        self,
        user_text: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        return_introspection: bool | None = None,
    ) -> dict[str, Any]:
        defaults = worker_generation_defaults()
        return self.engine.generate_reply(
            user_text,
            max_new_tokens=(
                defaults["max_new_tokens"] if max_new_tokens is None else max_new_tokens
            ),
            temperature=(
                defaults["temperature"] if temperature is None else temperature
            ),
            return_introspection=(
                defaults["return_introspection"]
                if return_introspection is None
                else return_introspection
            ),
        )

    @modal.method()
    def refresh_affect(self, force: bool = True) -> dict[str, Any]:
        return self.engine.refresh_affect(force=force)

    @modal.method()
    def set_strength(self, strength: float) -> dict[str, Any]:
        self.engine.set_hook_strength(strength)
        return {"hook_strength": strength}

    @modal.method()
    def set_manual_affect(self, scale: float | None) -> dict[str, Any]:
        self.engine.set_manual_affect(scale)
        return {"manual_affect_scale": scale}

    @modal.method()
    def get_session_state(self) -> dict[str, Any]:
        return self.engine.session.to_log_dict()

    @modal.method()
    def get_health(self) -> dict[str, Any]:
        return self.engine.gate_health()

    @modal.method()
    def save_session_artifact(self, filename: str = "phase_chat.json") -> str:
        out = Path(ARTIFACTS_MOUNT) / "benchmarks" / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": MODEL_ID,
            **self.engine.session.to_log_dict(),
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        model_volume.commit()
        return str(out)

    @modal.exit()
    def teardown(self) -> None:
        if hasattr(self, "engine"):
            self.engine.cleanup()


@app.local_entrypoint(name="chat_worker")
def main(user_text: str = "Hello, how are you?"):
    worker = EmotionalChatWorker()
    print(json.dumps(worker.chat_turn.remote(user_text), indent=2))
