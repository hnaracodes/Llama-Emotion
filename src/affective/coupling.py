"""Perception → internal affect coupling (Track B).

`affect_coupling_corr` is deliberately allowed to return `None`. Pearson r over
consecutive delta magnitudes is degenerate on short transcripts — a 3-turn arc
gives 2 data points, where any anti-correlated pair is exactly ±1 — so the metric
refuses to answer below `MIN_COUPLING_SAMPLES` (NEXT_STEPS T9). Reports must
render that as `COUPLING_INSUFFICIENT_DATA`, never as 0.0: 0.0 claims "measured,
no coupling", which is a different and false statement.
"""

from __future__ import annotations

import numpy as np

from src.config import AFFECT_DIM


def couple(
    user_vec: np.ndarray,
    internal_state: np.ndarray | None,
    *,
    coupling: float = 0.4,
) -> np.ndarray:
    """
    Drive internal affect toward perceived user affect with inertia from prior state.
    """
    user_vec = np.asarray(user_vec, dtype=np.float32).reshape(-1)
    if user_vec.shape[0] != AFFECT_DIM:
        raise ValueError(f"user_vec dim {user_vec.shape[0]} != {AFFECT_DIM}")
    if internal_state is None:
        return user_vec.copy()
    internal_state = np.asarray(internal_state, dtype=np.float32).reshape(-1)
    return ((1.0 - coupling) * internal_state + coupling * user_vec).astype(np.float32)


MIN_COUPLING_SAMPLES = 8
COUPLING_INSUFFICIENT_DATA = f"insufficient data (n<{MIN_COUPLING_SAMPLES})"

# Relative variance floor, as a fraction of the mean delta magnitude. An absolute
# floor is not enough: affect trajectories are float32, so a series of nominally
# identical delta magnitudes still varies at ~1e-7 from accumulated rounding —
# above a 1e-8 absolute cutoff — and Pearson r then happily reports the
# correlation of two rounding-noise series as coupling. Real affect deltas vary
# by O(10%), four orders of magnitude above this floor.
_MIN_DELTA_VARIATION = 1e-4


def _has_usable_variance(deltas: np.ndarray) -> bool:
    scale = float(np.abs(deltas).mean())
    return float(deltas.std()) > max(1e-8, _MIN_DELTA_VARIATION * scale)


def affect_coupling_corr(
    user_traj: list[np.ndarray], internal_traj: list[np.ndarray]
) -> float | None:
    """
    Pearson r between consecutive delta magnitudes (Track B metric).

    Returns None below MIN_COUPLING_SAMPLES delta pairs — r is degenerate at
    n=2 (always ±1) — and also when either delta series has no meaningful
    variance, where r is undefined or measures only float32 rounding. None means
    "not measurable", which is not the same claim as r=0.0.
    """
    n = min(len(user_traj), len(internal_traj)) - 1
    if n < MIN_COUPLING_SAMPLES:
        return None
    u = np.array(
        [
            np.linalg.norm(np.asarray(user_traj[i]) - np.asarray(user_traj[i - 1]))
            for i in range(1, n + 1)
        ]
    )
    v = np.array(
        [
            np.linalg.norm(
                np.asarray(internal_traj[i]) - np.asarray(internal_traj[i - 1])
            )
            for i in range(1, n + 1)
        ]
    )
    if not _has_usable_variance(u) or not _has_usable_variance(v):
        return None
    return float(np.corrcoef(u, v)[0, 1])


def format_coupling_corr(r: float | None, *, digits: int = 4) -> float | str:
    """Report rendering for `affect_coupling_corr`: marker string when None."""
    if r is None:
        return COUPLING_INSUFFICIENT_DATA
    return round(float(r), digits)
