"""Track A — affect dynamics tests."""

import numpy as np
import pytest

from src.affective.affect_norm import clip_affect_norm
from src.affective.coupling import couple
from src.affective.dynamics import CHAT_COUPLING, AffectDynamics
from src.affective.emotion_lexicon import emotion_to_32d
from src.config import (
    AFFECT_DECAY,
    AFFECT_DIM,
    AFFECT_GAIN,
    GATE_MAX_AFFECT_NORM,
)


def test_dynamics_decay_toward_recent():
    dyn = AffectDynamics(decay=0.5, gain=1.0)
    v1 = emotion_to_32d("anxious")
    v2 = emotion_to_32d("neutral")
    s1 = dyn.step(v1)
    s2 = dyn.step(v2)
    assert np.linalg.norm(s2) < np.linalg.norm(s1) + 0.5


def test_trajectory_length():
    dyn = AffectDynamics()
    for _ in range(3):
        dyn.step(emotion_to_32d("grateful"))
    assert len(dyn.trajectory) == 3


def test_repeated_zero_input_decays_toward_zero():
    dyn = AffectDynamics(decay=0.85, gain=0.35)
    dyn.step(emotion_to_32d("anxious"))
    zero = np.zeros(AFFECT_DIM, dtype=np.float32)
    norms = [float(np.linalg.norm(dyn.step(zero))) for _ in range(5)]
    assert all(norms[i] >= norms[i + 1] for i in range(len(norms) - 1))


def test_strong_then_zero_monotonic_decay():
    dyn = AffectDynamics(decay=0.8, gain=1.0)
    dyn.step(emotion_to_32d("terrified"))
    zero = np.zeros(AFFECT_DIM, dtype=np.float32)
    norms = [float(np.linalg.norm(dyn.step(zero))) for _ in range(4)]
    assert all(norms[i] >= norms[i + 1] for i in range(len(norms) - 1))


def test_dynamics_reset_clears_state():
    dyn = AffectDynamics()
    dyn.step(emotion_to_32d("joyful"))
    dyn.reset()
    assert dyn.state is None
    assert dyn.trajectory == []


def test_composed_coupling_dynamics_is_stable():
    """T1 regression: the chat loop's couple() -> AffectDynamics.step()
    composition, not AffectDynamics in isolation, is where the pole lived.

    Pre-fix (decay=0.85) the homogeneous coefficient was 1.0775, so the state
    grew ~7.75%/turn until clip_affect_norm pinned the exposed norm at exactly
    1.0 forever and ||affect|| carried no information.
    """
    rng = np.random.default_rng(0)
    dyn, v = AffectDynamics(), None
    raw_norms, exposed_norms = [], []
    for _ in range(200):
        x = rng.normal(size=AFFECT_DIM).astype(np.float32)
        x /= np.linalg.norm(x)
        s = dyn.step(couple(x, v, coupling=CHAT_COUPLING) if v is not None else x)
        raw_norms.append(float(np.linalg.norm(s)))
        v = clip_affect_norm(np.asarray(s, dtype=np.float32))
        exposed_norms.append(float(np.linalg.norm(v)))
    assert max(raw_norms) < 1.5
    assert sum(n < 0.999 for n in exposed_norms) / len(exposed_norms) > 0.9


def test_sustained_same_direction_input_does_not_saturate():
    """The case T1's random-direction acceptance test cannot see.

    Random unit inputs partially cancel, so the state stays small no matter
    what the pole is. A conversation that stays emotionally consistent drives
    the same direction every turn, and the norm converges to
    gain*coupling/(1-pole). At T1's prescribed decay=0.65 that limit is exactly
    1.0 — the clip ceiling — so the exposed norm pins and stops carrying
    information even though the pole is legally below 1.
    """
    dyn = AffectDynamics()
    x = emotion_to_32d("anxious").astype(np.float32)
    x /= np.linalg.norm(x)
    v = None
    exposed = []
    for _ in range(100):
        s = dyn.step(couple(x, v, coupling=CHAT_COUPLING) if v is not None else x)
        v = clip_affect_norm(np.asarray(s, dtype=np.float32))
        exposed.append(float(np.linalg.norm(v)))
    # Step 0 is a cold start: AffectDynamics.step adopts the first vector
    # directly rather than applying gain, so it legitimately sits at the input
    # norm. Steady state is what has to stay clear of the ceiling.
    steady = exposed[5:]
    assert max(steady) < GATE_MAX_AFFECT_NORM * 0.95, (
        f"sustained input saturated the clip: max steady norm {max(steady):.4f}"
    )


def test_configured_pole_is_below_unity():
    """The stability margin is a property of the shipped constants, so it is
    asserted against config rather than against a locally-constructed instance."""
    pole = AFFECT_DECAY + AFFECT_GAIN * (1.0 - CHAT_COUPLING)
    assert pole < 1.0


def test_unstable_constants_are_rejected_at_import():
    """The import-time guard must actually fire — otherwise a future retune of
    AFFECT_DECAY could silently reintroduce T1."""
    import importlib

    import src.affective.dynamics as dynamics_module
    import src.config as config_module

    original = config_module.AFFECT_DECAY
    try:
        config_module.AFFECT_DECAY = 0.9
        with pytest.raises(ValueError, match="Unstable affect dynamics"):
            importlib.reload(dynamics_module)
    finally:
        config_module.AFFECT_DECAY = original
        importlib.reload(dynamics_module)


def test_affect_norm_still_varies_with_input_strength():
    """T1's real consequence was an uninformative norm. With the pole fixed,
    a sustained strong drive must produce a larger state than a weak one."""
    strong, weak = AffectDynamics(), AffectDynamics()
    s_vec = emotion_to_32d("terrified")
    w_vec = 0.1 * s_vec
    s_state = w_state = None
    for _ in range(12):
        s_state = strong.step(couple(s_vec, s_state, coupling=CHAT_COUPLING))
        w_state = weak.step(couple(w_vec, w_state, coupling=CHAT_COUPLING))
    assert np.linalg.norm(s_state) > np.linalg.norm(w_state) * 2
