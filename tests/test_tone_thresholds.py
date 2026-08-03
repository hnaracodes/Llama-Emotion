"""Pins the trait -> tone mapping so NEXT_STEPS T11 cannot drift the UI silently.

`compute_traits` derives `arousal` from `snn_stats["mean_firing_rate"]`, which
T11 redefined from an 8-step windowed mean to an instantaneous per-step spike
fraction. `dominant_tone` then turns `arousal` into the CLI/web tone colors.
These tests do not assert that any threshold is *correct* — they record what it
does today, so the post-T11 retune is a deliberate edit to this file rather than
an unnoticed change in what users see.
"""

import numpy as np

from src.chat.signatures import compute_traits
from src.chat.tone_markers import dominant_tone

# One representative trait dict per tone bucket. Every branch of
# `dominant_tone` is reachable; if a bucket becomes unreachable after retuning,
# that is a regression in the UI vocabulary, not a harmless threshold change.
TONE_FIXTURES = {
    "alert": {"engagement": 0.6, "arousal": 0.6, "tension": 0.3, "warmth": 0.3, "stability": 0.7, "shift": 0.3},
    "tense": {"engagement": 0.6, "arousal": 0.2, "tension": 0.6, "warmth": 0.3, "stability": 0.7, "shift": 0.1},
    "empathetic": {"engagement": 0.5, "arousal": 0.2, "tension": 0.3, "warmth": 0.6, "stability": 0.7, "shift": 0.1},
    "warm": {"engagement": 0.4, "arousal": 0.2, "tension": 0.3, "warmth": 0.52, "stability": 0.7, "shift": 0.1},
    "calm": {"engagement": 0.2, "arousal": 0.3, "tension": 0.2, "warmth": 0.2, "stability": 0.7, "shift": 0.1},
    "curious": {"engagement": 0.6, "arousal": 0.4, "tension": 0.2, "warmth": 0.2, "stability": 0.4, "shift": 0.3},
    "neutral": {"engagement": 0.2, "arousal": 0.2, "tension": 0.2, "warmth": 0.2, "stability": 0.4, "shift": 0.3},
}


def test_every_tone_bucket_is_reachable():
    for expected, traits in TONE_FIXTURES.items():
        assert dominant_tone(traits) == expected, (
            f"trait fixture for '{expected}' now maps to "
            f"'{dominant_tone(traits)}'; retune deliberately and update this file"
        )


def test_alert_arousal_cut_is_pinned_at_half():
    """`shift >= 0.25 and arousal >= 0.5` is the first branch of dominant_tone."""
    base = {"engagement": 0.6, "tension": 0.2, "warmth": 0.3, "stability": 0.7, "shift": 0.3}
    assert dominant_tone({**base, "arousal": 0.499}) == "curious"
    assert dominant_tone({**base, "arousal": 0.5}) == "alert"


def test_calm_arousal_cut_is_pinned_at_035():
    base = {"engagement": 0.2, "tension": 0.2, "warmth": 0.2, "stability": 0.7, "shift": 0.1}
    assert dominant_tone({**base, "arousal": 0.35}) == "calm"
    assert dominant_tone({**base, "arousal": 0.351}) == "warm"


def _low_warmth_trajectory():
    """Encoder trajectory chosen so `arousal` is the only trait near a cut.

    Warmth is held below the `empathetic`/`warm` cuts because those branches are
    checked before the arousal-sensitive ones and would otherwise mask the
    firing-rate dependency entirely.
    """
    traj = np.zeros((6, 32), dtype=np.float32)
    traj[:, :11] = -0.20
    traj[:, 11:] = 0.15
    traj[1:] += np.linspace(0.0, 0.01, 5, dtype=np.float32)[:, None]
    spikes = np.zeros((6, 32), dtype=np.float32)
    spikes[2, 3] = 1.0
    prev = traj[-1] - 0.06
    return traj, spikes, prev


def test_mean_firing_rate_alone_flips_the_displayed_tone():
    """The T11 blast radius, made mechanical.

    Identical encoder trajectory and spikes; only `mean_firing_rate` differs.
    T11 changed that number's definition, so it can move the tone without any
    change in what the user said or in the vector that steers the model.
    """
    traj, spikes, prev = _low_warmth_trajectory()
    low = compute_traits(traj, spikes, {"mean_firing_rate": 0.49}, prev_vector=prev)
    high = compute_traits(traj, spikes, {"mean_firing_rate": 0.50}, prev_vector=prev)
    assert dominant_tone(low) == "neutral"
    assert dominant_tone(high) == "alert"


def test_arousal_tracks_mean_firing_rate_one_for_one():
    """Pins the transfer function, so a rescaled firing rate is caught here."""
    traj, spikes, prev = _low_warmth_trajectory()
    baseline = compute_traits(traj, spikes, {"mean_firing_rate": 0.0}, prev_vector=prev)
    for fr in (0.2, 0.5, 0.8):
        traits = compute_traits(traj, spikes, {"mean_firing_rate": fr}, prev_vector=prev)
        assert traits["arousal"] == round(baseline["arousal"] + fr, 4)


def test_traits_come_from_the_encoder_trajectory_not_the_steering_vector():
    """T17: the tone colors are a parallel heuristic, not a gate readout.

    `compute_traits` is only ever handed `pipe["affective_vectors"]` (the
    pre-SNN encoder trajectory) plus SNN summary stats. It has no parameter for
    the post-dynamics affect vector that `ChatEngine` feeds to the gate, so no
    change to that vector can reach the displayed tone.
    """
    import inspect

    params = set(inspect.signature(compute_traits).parameters)
    assert params == {"affective_vectors", "spikes", "snn_stats", "prev_vector"}

    traj, spikes, prev = _low_warmth_trajectory()
    unchanged = compute_traits(traj, spikes, {"mean_firing_rate": 0.2}, prev_vector=prev)
    shifted_encoder = compute_traits(
        traj + 0.4, spikes, {"mean_firing_rate": 0.2}, prev_vector=prev
    )
    assert shifted_encoder["warmth"] != unchanged["warmth"]
