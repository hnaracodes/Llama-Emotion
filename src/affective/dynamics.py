"""Leaky affect dynamics for multi-turn state (Track A)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.config import AFFECT_DECAY, AFFECT_GAIN, AFFECT_DIM, GATE_MAX_AFFECT_NORM

# The chat loop composes couple(coupling=CHAT_COUPLING) with AffectDynamics,
# producing homogeneous coefficient  decay + gain*(1-coupling).  Must be < 1 or
# the affect state grows every turn until clip_affect_norm saturates it and
# ||v|| stops carrying information.  See NEXT_STEPS.md T1.
CHAT_COUPLING = 0.35
_POLE = AFFECT_DECAY + AFFECT_GAIN * (1.0 - CHAT_COUPLING)
if _POLE >= 1.0:
    raise ValueError(
        f"Unstable affect dynamics: decay={AFFECT_DECAY} + "
        f"gain={AFFECT_GAIN}*(1-{CHAT_COUPLING}) = {_POLE:.4f} >= 1.0"
    )

# A stable pole is not enough. Under sustained same-direction unit input the
# state converges to gain*coupling/(1-pole); if that meets the clip ceiling the
# exposed norm is pinned and T1's symptom returns despite the pole being legal.
# Require 10% headroom.
_SUSTAINED_FIXED_POINT = (AFFECT_GAIN * CHAT_COUPLING) / (1.0 - _POLE)
_SATURATION_HEADROOM = 0.9
if _SUSTAINED_FIXED_POINT >= GATE_MAX_AFFECT_NORM * _SATURATION_HEADROOM:
    raise ValueError(
        f"Affect dynamics saturate under sustained input: fixed point "
        f"{_SUSTAINED_FIXED_POINT:.4f} >= {_SATURATION_HEADROOM:.0%} of "
        f"GATE_MAX_AFFECT_NORM={GATE_MAX_AFFECT_NORM}. Lower AFFECT_DECAY."
    )


@dataclass
class AffectDynamics:
    decay: float = AFFECT_DECAY
    gain: float = AFFECT_GAIN
    state: np.ndarray | None = None
    trajectory: list[list[float]] = field(default_factory=list)

    def reset(self) -> None:
        self.state = None
        self.trajectory.clear()

    def step(self, new_vec: np.ndarray) -> np.ndarray:
        new_vec = np.asarray(new_vec, dtype=np.float32).reshape(-1)
        if new_vec.shape[0] != AFFECT_DIM:
            raise ValueError(f"Expected affect dim {AFFECT_DIM}, got {new_vec.shape[0]}")
        if self.state is None:
            self.state = new_vec.copy()
        else:
            self.state = (
                self.decay * self.state + self.gain * new_vec
            ).astype(np.float32)
        self.trajectory.append(self.state.tolist())
        return self.state.copy()
