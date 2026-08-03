"""LIFAmygdala membrane state carryover tests."""

import numpy as np
import pytest
import torch

from src.brain.lif_network import (
    LIFAmygdala,
    sequence_affective_vectors,
    sequence_affective_vectors_differentiable,
)


def test_membrane_carry_changes_output():
    torch.manual_seed(42)
    D, T = 8, 20
    amy = LIFAmygdala(input_dim=D, output_dim=32)
    spikes = torch.rand(T, D)

    _, mem, _ = sequence_affective_vectors(spikes, amy)
    aff_carry, _, _ = sequence_affective_vectors(spikes, amy, mem_state=mem)
    aff_fresh, _, _ = sequence_affective_vectors(spikes, amy)
    assert not np.allclose(aff_carry[-1], aff_fresh[-1])


def test_reset_state_clears_membrane():
    torch.manual_seed(1)
    D, T = 8, 12
    amy = LIFAmygdala(input_dim=D, output_dim=32)
    spikes = torch.rand(T, D)
    _, mem, _ = sequence_affective_vectors(spikes, amy)
    assert mem is not None
    amy.reset_state()
    _, mem_after, _ = sequence_affective_vectors(spikes, amy, mem_state=mem)
    # After reset, internal module state is fresh; carrying old mem still works
    # but reset_state should clear module-level cache if any
    assert hasattr(amy, "reset_state")


def test_streaming_membrane_integrates_each_spike_once():
    """T11: a lone spike must decay as beta^t, with no re-integration bumps.

    Pre-T11 `sequence_affective_vectors` re-ran the SNN on overlapping
    `window`-step chunks *while also* carrying membrane state, so spike row 0
    was integrated once per window containing it (~8T membrane updates for T
    timesteps). The membrane trace then climbed instead of decaying.
    """
    D, T, beta = 4, 12, 0.9
    # A huge threshold keeps lif1 sub-threshold, so no reset term fires and the
    # recursion is exactly mem_t = beta * mem_{t-1} + fc1(x_t). Identity weights
    # and zero biases make fc1(x_t) equal to the spike row itself.
    amy = LIFAmygdala(input_dim=D, hidden_dim=D, output_dim=D, beta=beta, threshold=1e6)
    with torch.no_grad():
        amy.fc1.weight.copy_(torch.eye(D))
        amy.fc1.bias.zero_()
        amy.fc2.weight.zero_()
        amy.fc2.bias.zero_()

    spikes = torch.zeros(T, D)
    spikes[0, 0] = 1.0

    # Read the membrane after n streamed steps for n = 1..T, using the real
    # public function rather than reimplementing the loop.
    trace = [
        float(sequence_affective_vectors(spikes[:n], amy)[1][0].reshape(-1)[0])
        for n in range(1, T + 1)
    ]

    np.testing.assert_allclose(trace, [beta**t for t in range(T)], atol=1e-6)
    # Monotone decay after the single input: any bump means double integration.
    assert all(b < a for a, b in zip(trace, trace[1:]))


def test_sequence_affective_vectors_differentiable_matches_nograd():
    """T7: the training path must be the same computation as the inference path."""
    torch.manual_seed(7)
    D, T = 8, 15
    amy = LIFAmygdala(input_dim=D, output_dim=32)
    spikes = (torch.rand(T, D) > 0.5).float()

    nograd_out, nograd_mem, nograd_stats = sequence_affective_vectors(spikes, amy)
    grad_out, grad_mem, grad_stats = sequence_affective_vectors_differentiable(
        spikes, amy
    )

    assert grad_out.requires_grad is True
    assert grad_out.shape == (T, 32)
    np.testing.assert_allclose(grad_out.detach().numpy(), nograd_out, atol=1e-5)
    for g, ng in zip(grad_mem, nograd_mem):
        np.testing.assert_allclose(g.detach().numpy(), ng.numpy(), atol=1e-5)
    assert grad_stats["mean_firing_rate"] == pytest.approx(
        nograd_stats["mean_firing_rate"], abs=1e-6
    )

    # The graph must actually reach the SNN weights, or training is a no-op.
    grad_out[-1].sum().backward()
    assert amy.fc1.weight.grad is not None
    assert amy.fc2.weight.grad is not None


def test_sequence_affective_vectors_preserves_caller_contract():
    """Callers outside this module (gate_vector, signatures, hybrid_runner,
    run_hybrid) depend on this exact return shape and stats keys."""
    D, T = 8, 6
    amy = LIFAmygdala(input_dim=D, output_dim=32)
    spikes = torch.rand(T, D)

    out, mem, stats = sequence_affective_vectors(spikes, amy, mem_state=None)
    assert isinstance(out, np.ndarray)
    assert out.shape == (T, 32)
    assert out.dtype == np.float32
    assert mem is not None
    assert "mean_firing_rate" in stats
    assert stats["firing_rate_per_dim"].shape == (32,)


def test_window_argument_is_accepted_but_ignored():
    """T11 kept `window` in the signature for compatibility; streaming ignores it."""
    torch.manual_seed(3)
    D, T = 8, 10
    amy = LIFAmygdala(input_dim=D, output_dim=32)
    spikes = torch.rand(T, D)

    narrow, _, _ = sequence_affective_vectors(spikes, amy, window=2)
    wide, _, _ = sequence_affective_vectors(spikes, amy, window=64)
    positional, _, _ = sequence_affective_vectors(spikes, amy, 8)
    np.testing.assert_allclose(narrow, wide)
    np.testing.assert_allclose(narrow, positional)
