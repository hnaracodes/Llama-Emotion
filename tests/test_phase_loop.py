"""Phase loop coupling logic tests."""

import numpy as np

from src.affective.coupling import (
    COUPLING_INSUFFICIENT_DATA,
    MIN_COUPLING_SAMPLES,
    affect_coupling_corr,
    couple,
    format_coupling_corr,
)
from src.affective.dynamics import AffectDynamics
from src.affective.emotion_lexicon import emotion_to_32d

_LONG_ARC = (
    "sad",
    "anxious",
    "afraid",
    "lonely",
    "angry",
    "guilty",
    "hopeful",
    "grateful",
    "content",
    "neutral",
    "sad",
    "hopeful",
)


def _run_loop(emotions):
    """The phase-loop recursion: couple(user, prior_state) then dynamics.step."""
    user_vecs = [emotion_to_32d(e) for e in emotions]
    dyn = AffectDynamics()
    internal = []
    state = None
    for u in user_vecs:
        state = couple(u, state, coupling=0.35)
        internal.append(dyn.step(state))
    return user_vecs, internal


def test_loop_coupling_threads_prior_state():
    """N-2 fix: couple(user, prior_state) not couple(user, amygdala_t)."""
    user_vecs, internal = _run_loop(("sad", "anxious", "afraid"))
    assert len(internal) == 3
    # T9: 3 turns = 2 delta pairs, where Pearson r is always ±1. The metric now
    # refuses rather than reporting a confident number the arc cannot support.
    assert affect_coupling_corr(user_vecs, internal) is None
    assert format_coupling_corr(None) == COUPLING_INSUFFICIENT_DATA


def test_loop_coupling_corr_is_measurable_on_long_arc():
    user_vecs, internal = _run_loop(_LONG_ARC)
    assert len(user_vecs) - 1 >= MIN_COUPLING_SAMPLES
    r = affect_coupling_corr(user_vecs, internal)
    assert r is not None
    assert -1.0 <= r <= 1.0
    assert np.isfinite(r)
    assert isinstance(format_coupling_corr(r), float)
