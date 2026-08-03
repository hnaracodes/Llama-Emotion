"""Track B — coupling tests."""

import numpy as np

from src.affective.coupling import (
    COUPLING_INSUFFICIENT_DATA,
    MIN_COUPLING_SAMPLES,
    affect_coupling_corr,
    couple,
    format_coupling_corr,
)
from src.affective.emotion_lexicon import emotion_to_32d
from src.config import AFFECT_DIM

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
)


def _traj_from_step_sizes(step_sizes: list[float]) -> list[np.ndarray]:
    """Trajectory whose consecutive delta magnitudes are exactly `step_sizes`."""
    direction = np.zeros(AFFECT_DIM, dtype=np.float32)
    direction[0] = 1.0
    points = [np.zeros(AFFECT_DIM, dtype=np.float32)]
    for step in step_sizes:
        points.append(points[-1] + np.float32(step) * direction)
    return points


def test_couple_moves_toward_user():
    internal = emotion_to_32d("neutral")
    user = emotion_to_32d("anxious")
    out = couple(user, internal, coupling=0.5)
    assert np.linalg.norm(out - user) < np.linalg.norm(internal - user)


def test_coupling_corr_returns_none_below_threshold():
    """T9: r over 2 delta pairs is degenerate (always ±1), so refuse to answer."""
    short = [emotion_to_32d(e) for e in ("sad", "anxious", "afraid")]
    assert affect_coupling_corr(short, short) is None
    # Exactly at the boundary: MIN_COUPLING_SAMPLES deltas needs n+1 points.
    boundary = [emotion_to_32d(e) for e in _LONG_ARC[:MIN_COUPLING_SAMPLES]]
    assert affect_coupling_corr(boundary, boundary) is None
    just_enough = [emotion_to_32d(e) for e in _LONG_ARC[: MIN_COUPLING_SAMPLES + 1]]
    assert affect_coupling_corr(just_enough, just_enough) is not None


def test_coupling_corr_none_is_rendered_as_insufficient_data_not_zero():
    """A 0.0 in a report reads as 'measured no coupling' — a different claim."""
    assert format_coupling_corr(None) == COUPLING_INSUFFICIENT_DATA
    assert "n<8" in COUPLING_INSUFFICIENT_DATA
    assert format_coupling_corr(0.123456) == 0.1235


def test_coupling_corr_identical_trajectories_long_enough():
    t = [emotion_to_32d(e) for e in _LONG_ARC]
    r = affect_coupling_corr(t, t)
    assert r is not None
    assert r >= 0.99


def test_coupling_corr_matches_pearson_on_known_deltas():
    """The correlation math itself, on n >= MIN_COUPLING_SAMPLES delta pairs."""
    user_steps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    internal_steps = [0.9, 0.1, 0.4, 0.3, 0.7, 0.2, 0.8, 0.5, 0.6]
    assert len(user_steps) >= MIN_COUPLING_SAMPLES
    user = _traj_from_step_sizes(user_steps)
    internal = _traj_from_step_sizes(internal_steps)
    expected = float(np.corrcoef(np.array(user_steps), np.array(internal_steps))[0, 1])
    r = affect_coupling_corr(user, internal)
    assert r is not None
    assert abs(r - expected) < 1e-5


def test_coupling_corr_sign_tracks_delta_agreement():
    rising = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    falling = list(reversed(rising))
    aligned = affect_coupling_corr(
        _traj_from_step_sizes(rising), _traj_from_step_sizes(rising)
    )
    opposed = affect_coupling_corr(
        _traj_from_step_sizes(rising), _traj_from_step_sizes(falling)
    )
    assert aligned is not None and opposed is not None
    assert aligned > 0.99
    assert opposed < -0.99


def test_coupling_corr_none_when_deltas_have_no_variance():
    """Constant deltas make r undefined; None, not 0.0.

    The trajectories are float32, so 'constant' delta magnitudes still wobble at
    ~1e-7 from accumulated rounding. An absolute variance floor lets Pearson r
    correlate that noise and report it as coupling, so the guard is relative.
    """
    constant = _traj_from_step_sizes([0.3] * 9)
    varied = _traj_from_step_sizes([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    assert affect_coupling_corr(constant, varied) is None
    assert affect_coupling_corr(constant, constant) is None


def test_coupling_corr_uses_common_length_for_mismatched_trajectories():
    long_traj = _traj_from_step_sizes([0.1 * i for i in range(1, 13)])
    short_traj = long_traj[:10]
    r = affect_coupling_corr(long_traj, short_traj)
    assert r is not None
    assert r >= 0.99


def test_couple_monotonic_in_coupling_strength():
    internal = emotion_to_32d("neutral")
    user = emotion_to_32d("anxious")
    dists = [
        float(np.linalg.norm(couple(user, internal, coupling=c) - user))
        for c in (0.1, 0.5, 0.9)
    ]
    assert dists[0] > dists[1] > dists[2]


def test_couple_neutral_user_moves_less_than_anxious():
    internal = emotion_to_32d("grateful")
    neutral_user = emotion_to_32d("neutral")
    anxious_user = emotion_to_32d("anxious")
    out_neutral = couple(neutral_user, internal, coupling=0.4)
    out_anxious = couple(anxious_user, internal, coupling=0.4)
    assert np.linalg.norm(out_neutral - internal) < np.linalg.norm(out_anxious - internal)


def test_couple_none_internal_returns_user():
    user = emotion_to_32d("grateful")
    out = couple(user, None, coupling=0.5)
    assert np.allclose(out, user)
