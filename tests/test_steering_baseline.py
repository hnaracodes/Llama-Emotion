"""NEXT_STEPS T13 — difference-of-means activation steering baseline.

CPU-only. Everything here exercises the real functions from
`src.benchmark.steering_baseline` (and the real `src.llm.hooks` registration
path) against small tensors and a minimal stand-in decoder stack — no mocking of
the functions under test.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.affective.dataset import DialogueSample
from src.benchmark.steering_baseline import (
    COMPARISON_METRICS,
    DIFFERENCE_OF_MEANS_ARM,
    LEARNED_GATE_ARM,
    DifferenceOfMeansArm,
    LearnedGateArm,
    MetricSpec,
    aggregate_arm_rows,
    build_comparison_table,
    build_steering_vectors,
    capture_last_token_activations,
    format_comparison_table,
    injection_layer_indices,
    match_vector_norm,
    mean_difference_vector,
    mean_gate_output_norm,
    select_labelled_contexts,
    steering_gate_from_vector,
    summarize_comparison,
)
from src.config import AFFECT_DIM
from src.llm.hooks import AffectiveGate

HIDDEN = 8
N_LAYERS = 6


class _FakeDecoderLayer(nn.Module):
    """Returns a tuple like LlamaDecoderLayer, with a known additive offset."""

    def __init__(self, hidden: int, offset: float):
        super().__init__()
        self.bias_term = nn.Parameter(torch.full((hidden,), offset))

    def forward(self, hidden_states: torch.Tensor):
        return (hidden_states + self.bias_term,)


class _FakeInner(nn.Module):
    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)


class _FakeCausalLM(nn.Module):
    """Minimal `model.model.layers` stack the hook helpers can walk."""

    def __init__(self, hidden: int = HIDDEN, n_layers: int = N_LAYERS):
        super().__init__()
        self.embed = nn.Embedding(32, hidden)
        self.model = _FakeInner(
            [_FakeDecoderLayer(hidden, 0.1 * (i + 1)) for i in range(n_layers)]
        )

    def forward(self, input_ids=None, attention_mask=None, **_kwargs):
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        return h


class _FakeTokenizer:
    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [len(w) % 32 for w in text.split()] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _hooked_layer_indices(model) -> set[int]:
    return {
        i for i, layer in enumerate(model.model.layers) if layer._forward_hooks
    }


# --------------------------------------------------------------------------
# Injection site
# --------------------------------------------------------------------------


def test_injection_layers_match_register_affective_hooks_default():
    """The baseline must inject where the learned gate injects (last two)."""
    model = _FakeCausalLM()
    assert injection_layer_indices(model) == [N_LAYERS - 2, N_LAYERS - 1]
    assert _hooked_layer_indices(model) == set(), "probe hooks must be removed"


def test_capture_last_token_activations_shape_and_values():
    model = _FakeCausalLM()
    tok = _FakeTokenizer()
    layers = injection_layer_indices(model)

    acts = capture_last_token_activations(
        model, tok, ["a bb ccc", "dddd e"], layer_indices=layers
    )

    assert sorted(acts) == layers
    for layer in layers:
        assert acts[layer].shape == (2, HIDDEN)
        assert acts[layer].dtype == torch.float32
    # Layer L's activation exceeds layer L-1's by that layer's fixed offset.
    delta = acts[layers[1]] - acts[layers[0]]
    expected = model.model.layers[layers[1]].bias_term.detach()
    assert torch.allclose(delta, expected.expand_as(delta), atol=1e-6)
    assert _hooked_layer_indices(model) == set(), "capture hooks must be removed"


# --------------------------------------------------------------------------
# Pure vector math
# --------------------------------------------------------------------------


def test_mean_difference_vector_on_known_inputs():
    distress = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    neutral = torch.tensor([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [4.0, 4.0, 4.0]])
    # mean(distress) = [2, 3, 4]; mean(neutral) = [2, 2, 2]
    out = mean_difference_vector(distress, neutral)
    assert out.shape == (3,)
    assert out.dtype == torch.float32
    assert torch.allclose(out, torch.tensor([0.0, 1.0, 2.0]))


def test_mean_difference_vector_rejects_bad_shapes():
    with pytest.raises(ValueError):
        mean_difference_vector(torch.zeros(4), torch.zeros(2, 4))
    with pytest.raises(ValueError):
        mean_difference_vector(torch.zeros(0, 4), torch.zeros(2, 4))
    with pytest.raises(ValueError):
        mean_difference_vector(torch.zeros(2, 4), torch.zeros(2, 5))


def test_match_vector_norm_hits_target_and_keeps_direction():
    vec = torch.tensor([3.0, 4.0])  # norm 5
    scaled, scale = match_vector_norm(vec, 2.5)
    assert scale == pytest.approx(0.5)
    assert float(torch.linalg.norm(scaled)) == pytest.approx(2.5, abs=1e-6)
    cos = torch.nn.functional.cosine_similarity(
        scaled.unsqueeze(0), vec.unsqueeze(0)
    ).item()
    assert cos == pytest.approx(1.0, abs=1e-6)


def test_match_vector_norm_on_degenerate_input_returns_zero_scale():
    scaled, scale = match_vector_norm(torch.zeros(4), 1.0)
    assert scale == 0.0
    assert torch.allclose(scaled, torch.zeros(4))


def test_build_steering_vectors_shape_dtype_and_reported_scaling():
    distress = {14: torch.tensor([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])}
    neutral = {14: torch.tensor([[0.0, 0.0, 0.0]])}
    target = 0.75

    vectors = build_steering_vectors(distress, neutral, target_norm=target)

    assert list(vectors) == [14]
    sv = vectors[14]
    assert sv.vector.shape == (3,)
    assert sv.vector.dtype == torch.float32
    assert sv.raw_norm == pytest.approx(3.0)  # mean distress [3,0,0] - neutral 0
    assert sv.scale == pytest.approx(target / 3.0)
    assert float(torch.linalg.norm(sv.vector)) == pytest.approx(target, abs=1e-6)
    assert sv.n_distress == 2 and sv.n_neutral == 1
    payload = sv.to_dict()
    assert payload["scaled_norm"] == pytest.approx(target, abs=1e-5)
    assert payload["norm_match_scale"] == pytest.approx(target / 3.0, abs=1e-5)


def test_steering_gate_emits_the_same_vector_for_every_affect_input():
    v = torch.arange(HIDDEN, dtype=torch.float32)
    gate = steering_gate_from_vector(v)
    for _ in range(3):
        out = gate(torch.randn(AFFECT_DIM))
        assert out.shape == (1, HIDDEN)
        assert out.dtype == torch.float32
        assert torch.allclose(out.squeeze(0), v, atol=1e-6)


def test_mean_gate_output_norm_matches_direct_computation():
    gate = AffectiveGate(AFFECT_DIM, HIDDEN, mode="additive")
    vecs = [torch.randn(AFFECT_DIM) for _ in range(4)]
    with torch.no_grad():
        expected = float(
            np.mean([float(torch.linalg.norm(gate(v))) for v in vecs])
        )
    assert mean_gate_output_norm(gate, vecs) == pytest.approx(expected, abs=1e-6)


# --------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------


def _make_arms(model):
    layers = injection_layer_indices(model)
    vectors = build_steering_vectors(
        {layer: torch.ones(3, HIDDEN) * (layer + 1) for layer in layers},
        {layer: torch.zeros(2, HIDDEN) for layer in layers},
        target_norm=0.5,
    )
    learned = LearnedGateArm(AffectiveGate(AFFECT_DIM, HIDDEN, mode="additive"))
    baseline = DifferenceOfMeansArm(vectors)
    return learned, baseline, vectors, layers


def test_both_arms_inject_at_identical_layers():
    """The comparison is only fair if the injection site is identical."""
    model = _FakeCausalLM()
    learned, baseline, _vectors, layers = _make_arms(model)

    learned_handles = learned.register(model, strength=1.0)
    learned_layers = _hooked_layer_indices(model)
    for h in learned_handles:
        h.remove()

    baseline_handles = baseline.register(model, strength=1.0)
    baseline_layers = _hooked_layer_indices(model)
    for h in baseline_handles:
        h.remove()

    assert learned_layers == baseline_layers == set(layers)
    assert _hooked_layer_indices(model) == set()


def test_difference_of_means_arm_shifts_hidden_states_by_the_scaled_vector():
    model = _FakeCausalLM()
    _learned, baseline, vectors, layers = _make_arms(model)
    tok = _FakeTokenizer()
    inputs = tok("a bb ccc")

    with torch.no_grad():
        base = model(**inputs)
        strength = 2.0
        handles = baseline.register(model, strength=strength)
        try:
            steered = model(**inputs)
        finally:
            for h in handles:
                h.remove()

    expected = sum(strength * vectors[layer].vector for layer in layers)
    assert torch.allclose(steered - base, expected.expand_as(base), atol=1e-5)
    assert baseline.modulation_norm() == pytest.approx(0.5, abs=1e-6)


def test_learned_arm_tracks_affect_while_baseline_is_static_by_design():
    model = _FakeCausalLM()
    learned, baseline, _vectors, _layers = _make_arms(model)

    learned.set_affect(torch.zeros(AFFECT_DIM))
    zero_norm = learned.modulation_norm()
    learned.set_affect(torch.ones(AFFECT_DIM) * 3.0)
    assert learned.modulation_norm() != pytest.approx(zero_norm)

    before = baseline.modulation_norm()
    baseline.set_affect(torch.ones(AFFECT_DIM) * 3.0)
    assert baseline.modulation_norm() == pytest.approx(before)
    assert baseline.describe()["responds_to_affect"] is False


# --------------------------------------------------------------------------
# Context selection
# --------------------------------------------------------------------------


def _sample(conv_id: str, emotion: str) -> DialogueSample:
    return DialogueSample(
        conv_id=conv_id,
        emotion=emotion,
        prompt="p",
        utterances=[f"{conv_id} speaker turn", f"{conv_id} listener turn"],
        split="train",
        target_32d=np.zeros(AFFECT_DIM, dtype=np.float32),
    )


def test_select_labelled_contexts_is_seeded_class_pure_and_bounded():
    samples = (
        [_sample(f"d{i}", "anxious") for i in range(10)]
        + [_sample(f"n{i}", "content") for i in range(10)]
        + [_sample("x", "surprised")]
        + [
            DialogueSample(
                conv_id="short",
                emotion="anxious",
                prompt="p",
                utterances=["only one turn"],
                split="train",
                target_32d=np.zeros(AFFECT_DIM, dtype=np.float32),
            )
        ]
    )

    distress, neutral = select_labelled_contexts(samples, n_per_class=4, seed=7)
    again, _ = select_labelled_contexts(samples, n_per_class=4, seed=7)
    other, _ = select_labelled_contexts(samples, n_per_class=4, seed=8)

    assert len(distress) == 4 and len(neutral) == 4
    assert all(s.emotion == "anxious" for s in distress)
    assert all(s.emotion == "content" for s in neutral)
    assert [s.conv_id for s in distress] == [s.conv_id for s in again]
    assert [s.conv_id for s in other] != [s.conv_id for s in distress]
    # The single-utterance sample has no listener context and must be dropped.
    assert "short" not in {s.conv_id for s in distress}


# --------------------------------------------------------------------------
# Comparison table
# --------------------------------------------------------------------------


def test_comparison_table_respects_metric_direction():
    arms = {
        LEARNED_GATE_ARM: {
            "fraction_text_changed": 0.9,
            "mean_logit_kl": 0.30,
            "mean_embedding_cosine_distance": 0.05,
            "empathy_delta": 0.02,
            "sentiment_delta": 0.01,
            "collapse_rate": 0.2,
        },
        DIFFERENCE_OF_MEANS_ARM: {
            "fraction_text_changed": 0.6,
            "mean_logit_kl": 0.41,
            "mean_embedding_cosine_distance": 0.09,
            "empathy_delta": 0.05,
            "sentiment_delta": 0.03,
            "collapse_rate": 0.0,
        },
    }
    rows = {r["metric"]: r for r in build_comparison_table(arms)}

    assert rows["fraction_text_changed"]["best_arm"] == LEARNED_GATE_ARM
    assert rows["mean_logit_kl"]["best_arm"] == DIFFERENCE_OF_MEANS_ARM
    # collapse_rate is lower-is-better and must never be flipped to flatter
    # the learned arm.
    assert rows["collapse_rate"]["higher_is_better"] is False
    assert rows["collapse_rate"]["best_arm"] == DIFFERENCE_OF_MEANS_ARM
    assert rows["fraction_text_changed"]["delta_primary_minus_control"] == pytest.approx(
        0.3
    )

    summary = summarize_comparison(list(rows.values()))
    assert summary["primary_wins"] == 1
    assert summary["control_wins"] == 5
    assert summary["primary_beats_control"] is False


def test_comparison_table_reports_ties_and_missing_metrics_as_undecided():
    arms = {
        LEARNED_GATE_ARM: {"empathy_delta": 0.1},
        DIFFERENCE_OF_MEANS_ARM: {"empathy_delta": 0.1, "collapse_rate": 0.0},
    }
    metrics = (
        MetricSpec("empathy_delta", True),
        MetricSpec("collapse_rate", False),
    )
    rows = build_comparison_table(arms, metrics=metrics)

    assert rows[0]["best_arm"] is None  # exact tie
    assert rows[0]["delta_primary_minus_control"] == pytest.approx(0.0)
    assert rows[1]["values"][LEARNED_GATE_ARM] is None
    assert rows[1]["best_arm"] is None
    assert rows[1]["delta_primary_minus_control"] is None

    summary = summarize_comparison(rows)
    assert summary["undecided"] == 2
    assert summary["primary_beats_control"] is False


def test_benchmark_aggregation_feeds_every_comparison_metric():
    """The per-arm aggregation the Modal benchmark uses must emit exactly the
    keys the comparison table reads, or the published table renders 'n/a'."""
    rows = [
        {
            "text_changed": True,
            "logit_kl_off_to_on": 0.4,
            "embedding_cosine_distance": 0.2,
            "empathy_delta": 0.1,
            "sentiment_delta": -0.2,
            "collapse_detected": False,
        },
        {
            "text_changed": False,
            "logit_kl_off_to_on": 0.2,
            "embedding_cosine_distance": 0.0,
            "empathy_delta": 0.3,
            "sentiment_delta": 0.0,
            "collapse_detected": True,
        },
    ]
    agg = aggregate_arm_rows(rows)

    assert agg["items"] == 2
    assert agg["fraction_text_changed"] == pytest.approx(0.5)
    assert agg["mean_logit_kl"] == pytest.approx(0.3)
    assert agg["empathy_delta"] == pytest.approx(0.2)
    assert agg["collapse_rate"] == pytest.approx(0.5)
    for spec in COMPARISON_METRICS:
        assert spec.key in agg

    table = build_comparison_table(
        {LEARNED_GATE_ARM: agg, DIFFERENCE_OF_MEANS_ARM: aggregate_arm_rows(rows[:1])}
    )
    assert all(r["values"][LEARNED_GATE_ARM] is not None for r in table)
    assert all(r["values"][DIFFERENCE_OF_MEANS_ARM] is not None for r in table)
    collapse_row = next(r for r in table if r["metric"] == "collapse_rate")
    assert collapse_row["best_arm"] == DIFFERENCE_OF_MEANS_ARM


def test_benchmark_aggregation_handles_empty_section():
    agg = aggregate_arm_rows([])
    assert agg["items"] == 0
    assert agg["collapse_rate"] == 0.0
    assert agg["fraction_text_changed"] == 0.0


def test_format_comparison_table_renders_every_metric_and_arm():
    arms = {
        LEARNED_GATE_ARM: {spec.key: 0.5 for spec in COMPARISON_METRICS},
        DIFFERENCE_OF_MEANS_ARM: {spec.key: 0.25 for spec in COMPARISON_METRICS},
    }
    text = format_comparison_table(build_comparison_table(arms))
    assert LEARNED_GATE_ARM in text and DIFFERENCE_OF_MEANS_ARM in text
    for spec in COMPARISON_METRICS:
        assert spec.key in text
