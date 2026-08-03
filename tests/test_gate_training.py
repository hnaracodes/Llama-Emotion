"""M1 — gate checkpoint noop and optional fixture training."""

from pathlib import Path

import pytest
import torch

from src.brain.checkpoints import assert_gate_noop, load_gate, save_gate
from src.config import AFFECT_DIM, GATE_VERSION, MODEL_ID
from src.llm.hooks import AffectiveGate
from src.train.gate import (
    _gate_step_loss,
    _holdout_ce_delta,
    _is_new_best_checkpoint,
    _load_frozen_llama,
)


def test_random_gate_is_noop_at_zero():
    gate = AffectiveGate(AFFECT_DIM, 2048, mode="additive")
    assert_gate_noop(gate)


# --- v3.1 hardening / T4: best-checkpoint selection ------------------------


def _holdout(collapse: float, ce_delta: float | None) -> dict:
    """Minimal holdout summary in the shape `_eval_holdout_gate` returns."""
    return {"max_collapse_score": collapse, "holdout_ce_delta": ce_delta}


def test_checkpoint_selection_rejects_collapse():
    """Collapse is a hard gate: no CE delta is good enough to buy past it."""
    collapsing = _holdout(0.3, 99.0)
    assert _is_new_best_checkpoint(collapsing, None) is False
    assert _is_new_best_checkpoint(collapsing, _holdout(0.0, -5.0)) is False
    # Even against a best that itself somehow carried a collapse score.
    assert _is_new_best_checkpoint(collapsing, _holdout(0.5, 0.0)) is False


def test_checkpoint_selection_prefers_higher_ce_delta():
    """Among zero-collapse evals, the higher held-out CE delta wins."""
    assert _is_new_best_checkpoint(_holdout(0.0, 0.20), _holdout(0.0, 0.10)) is True
    assert _is_new_best_checkpoint(_holdout(0.0, 0.05), _holdout(0.0, 0.10)) is False
    assert _is_new_best_checkpoint(_holdout(0.0, 0.10), None) is True


def test_checkpoint_selection_without_ce_signal_prefers_later_step():
    """A later eval tying the current best must still win when CE is absent.

    Regression for the original bug: strict '<' on collapse score froze
    selection on the *first* step to reach the eventual floor, silently
    discarding all further training even though it kept running cleanly. When
    no held-out CE samples are available every eval reports `holdout_ce_delta`
    of None, and selection must fall back to that later-wins behavior rather
    than re-pinning to the first zero-collapse step.
    """
    assert _is_new_best_checkpoint(_holdout(0.0, None), None) is True
    assert _is_new_best_checkpoint(_holdout(0.0, None), _holdout(0.0, None)) is True
    assert _is_new_best_checkpoint(_holdout(0.1, None), _holdout(0.0, None)) is False


def test_best_checkpoint_selection_over_a_training_run():
    """Simulate a holdout history and confirm the best CE delta step wins.

    Collapse drops to the floor at index 2 and ties from there on, which is
    exactly the regime where the pre-T4 rule degenerated into "keep the latest
    checkpoint". The CE delta peaks at index 3 and declines afterwards, so a
    working quality term must select index 3, not the last step.
    """
    evals = [
        _holdout(0.8, -0.20),
        _holdout(0.4, 0.05),
        _holdout(0.0, 0.10),
        _holdout(0.0, 0.42),
        _holdout(0.0, 0.31),
        _holdout(0.0, 0.28),
    ]
    best: dict | None = None
    best_step = -1
    for step, holdout in enumerate(evals):
        if _is_new_best_checkpoint(holdout, best):
            best = holdout
            best_step = step
    assert best is not None
    assert best_step == 3
    assert best["max_collapse_score"] == 0.0
    assert best["holdout_ce_delta"] == 0.42


def test_holdout_ce_delta_reports_none_when_no_samples():
    """No CE samples means "no signal", never a measured zero.

    A 0.0 here would make every eval tie on the tiebreaker, which is exactly
    the degenerate state T4 exists to remove.
    """
    delta, n = _holdout_ce_delta(
        None, None, None, None, None, [], device=torch.device("cpu"), use_snn=True
    )
    assert delta is None
    assert n == 0


def test_holdout_summary_defaults_carry_a_null_ce_delta():
    """The summary shape selection reads must always define the CE key."""
    from src.benchmark.gate_holdout import summarize_holdout_eval

    summary = summarize_holdout_eval([])
    assert summary["holdout_ce_delta"] is None
    assert summary["holdout_ce_samples"] == 0
    assert _is_new_best_checkpoint(summary, None) is True


def test_best_checkpoint_never_selects_a_collapsing_run():
    """If every eval collapses, nothing is ever selected."""
    best: dict | None = None
    for score in (0.6, 0.55, 0.9):
        if _is_new_best_checkpoint(_holdout(score, 1.0), best):
            best = _holdout(score, 1.0)
    assert best is None


# --- v3.1 hardening: neutral bucket must not reward bare ce_on ------------


def test_neutral_loss_does_not_reward_lower_ce_on():
    """Neutral bucket must not directly minimize ce_on (that would reward
    hooks-on for generically helping prediction regardless of affect
    content, defeating the 'hooks are inert on neutral input' invariant).
    """
    ce_on = torch.tensor(0.1)
    ce_off = torch.tensor(2.0)
    loss = _gate_step_loss("neutral", ce_on, ce_off)
    assert float(loss.item()) == 0.0


def test_distress_loss_rewards_lower_ce_on():
    """Distress bucket *should* directly reward hooks-on for lowering ce_on
    (behavior-cloning the listener reply) — this is the intended asymmetry
    with the neutral bucket above.
    """
    ce_on = torch.tensor(0.1)
    ce_off = torch.tensor(2.0)
    loss = _gate_step_loss("distress", ce_on, ce_off)
    assert float(loss.item()) == pytest.approx(0.1, abs=1e-4)


def test_neutral_loss_penalizes_hooks_hurting_prediction():
    ce_on = torch.tensor(1.5)
    ce_off = torch.tensor(1.0)
    loss = _gate_step_loss("neutral", ce_on, ce_off)
    assert float(loss.item()) > 0.0


def test_save_gate_records_v3_metadata(tmp_path):
    gate = AffectiveGate(AFFECT_DIM, 128, mode="additive")
    path = save_gate(
        gate,
        tmp_path / "affect_gate.pt",
        model_id=MODEL_ID,
        hidden_size=128,
        extra={"gate_version": GATE_VERSION},
    )
    ckpt = torch.load(path, weights_only=False)
    assert ckpt["gate_version"] == GATE_VERSION


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Gate training requires CUDA")
def test_train_gate_fixture_creates_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.GATE_CKPT_DIR", tmp_path)
    from train_gate import train_local

    result = train_local(fixture=True, max_samples=2, epochs=1)
    path = Path(result["checkpoint"])
    assert path.is_file()
    assert result["gate_version"] == GATE_VERSION
    assert "best_step" in result
    assert "total_steps" in result
    assert result["best_step"] <= result["total_steps"]
    # T5: the run must record which ablation arm produced this checkpoint.
    assert result["use_snn"] is True
    assert result["gate_arm"] == "snn"
    gate = AffectiveGate(AFFECT_DIM, 2048, mode="additive")
    load_gate(gate, path=path, model_id=MODEL_ID, hidden_size=2048)
    assert_gate_noop(gate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Gate training requires CUDA")
def test_load_frozen_llama_has_no_trainable_params():
    """Backward through the frozen Llama should never leave stray grads on
    its parameters; every Llama param must have requires_grad=False before
    the training loop starts (bug found by business-logic-auditor review —
    non-quantized params like embeddings/layernorms/lm_head default to
    requires_grad=True and were never explicitly frozen).
    """
    model, _ = _load_frozen_llama()
    assert not any(p.requires_grad for p in model.parameters())
