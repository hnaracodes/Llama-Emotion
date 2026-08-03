"""AF-4 neutral policy (NEXT_STEPS T3) — exercises the REAL
``ChatEngine._should_modulate`` and the REAL affect pipeline.

Standing rule 5: every test here must call the actual predicate. The P0 bug
this file exists to catch survived 143 tests precisely because every other
test of this path patched ``_should_modulate`` out
(``tests/test_chat_engine_collapse_guard.py:58,81,101``).

Only the W4 Llama model/tokenizer are stubbed — they are irrelevant to the
decision and would otherwise require a GPU. The encoder, spiking amygdala,
coupling, dynamics and norm clip all run for real.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.affective.emotion_lexicon import emotion_to_32d
from src.brain.checkpoints import LoadResult
from src.brain.lif_network import LIFAmygdala
from src.affective.encoder import AffectEncoder
from src.chat.engine import ChatEngine
from src.config import (
    AFFECT_DIM,
    CHAT_NEUTRAL_DOMINANCE,
    GATE_MAX_AFFECT_NORM,
    GATE_NOOP_EPS,
)
from src.runtime_paths import artifacts_dir

_NEUTRAL_TURNS = [
    "Hi, I'm planning my week.",
    "Mostly work tasks and a gym session.",
    "In one sentence, what causes ocean tides?",
    "What time does the library usually open?",
    "Can you convert 40 fahrenheit to celsius?",
    "What's a good order to run errands in?",
    "How long does rice take to cook?",
    "What is photosynthesis?",
    "Remind me what a spreadsheet pivot table does.",
    "Which bus goes downtown from the station?",
    "How many days are in a leap year?",
    "What's the capital of Portugal?",
]


def _stub_llama():
    """Minimal stand-in for the W4 Llama — never generates in these tests."""
    model = MagicMock()
    model.config.hidden_size = 2048
    p = torch.nn.Parameter(torch.zeros(1))
    model.parameters = lambda: iter([p])
    tok = MagicMock()
    tok.pad_token_id = 0
    return model, tok


def _build_real_affect_engine():
    """ChatEngine with a real hash encoder and a real LIF amygdala.

    Checkpoint loaders are patched only to avoid touching the Modal volume;
    the objects handed back are genuine, so the affect pipeline is real.
    """
    torch.manual_seed(0)
    model, tok = _stub_llama()
    enc = AffectEncoder(backend="hash")
    amy = LIFAmygdala(input_dim=AFFECT_DIM, output_dim=AFFECT_DIM)
    with patch(
        "src.brain.checkpoints.load_encoder",
        return_value=(enc, LoadResult(source="random_init")),
    ), patch(
        "src.brain.checkpoints.load_amygdala",
        return_value=(amy, LoadResult(source="random_init")),
    ), patch(
        "src.brain.checkpoints.load_gate",
        return_value=LoadResult(source="random_init"),
    ):
        return ChatEngine(model, tok, encoder_backend="hash")


def test_neutral_affect_vector_disables_hooks():
    engine = _build_real_affect_engine()
    engine.session.affect_vector = emotion_to_32d("neutral")
    assert engine._should_modulate() is False


@pytest.mark.parametrize("emotion", ["anxious", "sad", "terrified", "devastated"])
def test_distress_affect_vector_enables_hooks(emotion):
    engine = _build_real_affect_engine()
    engine.session.affect_vector = emotion_to_32d(emotion)
    assert engine._should_modulate() is True


def test_zero_affect_vector_disables_hooks():
    engine = _build_real_affect_engine()
    engine.session.affect_vector = np.zeros(AFFECT_DIM, dtype=np.float32)
    assert engine._should_modulate() is False


def test_missing_affect_vector_disables_hooks():
    engine = _build_real_affect_engine()
    engine.session.affect_vector = None
    assert engine._should_modulate() is False


def test_zero_hook_strength_disables_hooks_even_when_distressed():
    engine = _build_real_affect_engine()
    engine.session.affect_vector = emotion_to_32d("terrified")
    engine.session.hook_strength = 0.0
    assert engine._should_modulate() is False


def test_norm_alone_cannot_turn_hooks_on():
    """The pre-T3 predicate was ``norm > GATE_NOOP_EPS``. A large-norm but
    dominantly-neutral vector is exactly the case it got wrong."""
    engine = _build_real_affect_engine()
    vec = emotion_to_32d("neutral") * 50.0
    engine.session.affect_vector = vec
    assert float(np.linalg.norm(vec)) > GATE_NOOP_EPS
    assert engine._should_modulate() is False


def test_dominance_threshold_is_the_decision_boundary():
    """Mixed distress/neutral: hooks follow the neutral share, not the norm."""
    engine = _build_real_affect_engine()
    just_below = np.zeros(AFFECT_DIM, dtype=np.float32)
    just_below[7] = CHAT_NEUTRAL_DOMINANCE - 0.05
    just_below[3] = 1.0 - (CHAT_NEUTRAL_DOMINANCE - 0.05)
    engine.session.affect_vector = just_below
    assert engine._should_modulate() is True

    just_above = np.zeros(AFFECT_DIM, dtype=np.float32)
    just_above[7] = CHAT_NEUTRAL_DOMINANCE + 0.05
    just_above[3] = 1.0 - (CHAT_NEUTRAL_DOMINANCE + 0.05)
    engine.session.affect_vector = just_above
    assert engine._should_modulate() is False


def test_twelve_neutral_turns_do_not_saturate_the_affect_norm():
    """T1/T3 joint regression through the REAL pipeline.

    Runs encoder -> spikes -> SNN -> couple -> AffectDynamics -> clip for 12
    turns. Pre-T1 the exposed norm pinned at exactly the clip ceiling from
    turn 1 onward, which both destroyed the norm as a signal and made any
    magnitude-based neutral policy unreachable.
    """
    engine = _build_real_affect_engine()
    messages: list[dict[str, str]] = []
    norms = []
    for turn in _NEUTRAL_TURNS:
        messages.append({"role": "user", "content": turn})
        engine.refresh_affect(force=True, messages=list(messages))
        vec = engine.session.affect_vector
        assert vec is not None
        norms.append(float(np.linalg.norm(vec)))
        messages.append({"role": "assistant", "content": "Sure — here's a short answer."})

    pinned = sum(n >= GATE_MAX_AFFECT_NORM - 1e-4 for n in norms)
    assert pinned == 0, f"affect norm saturated at the clip ceiling: {norms}"
    assert len(set(round(n, 6) for n in norms)) > 1, "affect norm is constant"


@pytest.mark.skipif(
    not (artifacts_dir() / "affect").exists(),
    reason="requires trained encoder/SNN checkpoints (Modal volume saa-models)",
)
def test_trained_checkpoints_separate_factual_from_distress():
    """Full T3 acceptance criterion — only meaningful with trained weights.

    With a random-init SNN the affect vector is noise, so the semantic
    assertion below is only run when real checkpoints are present.
    """
    engine = _build_real_affect_engine()
    engine.refresh_affect(
        force=True,
        messages=[{"role": "user", "content": "In one sentence, what causes ocean tides?"}],
    )
    assert engine._should_modulate() is False

    engine.reset_conversation()
    engine.refresh_affect(
        force=True,
        messages=[{"role": "user", "content": "I failed my exam today and I feel awful."}],
    )
    assert engine._should_modulate() is True
