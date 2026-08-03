"""Difference-of-means activation steering baseline (NEXT_STEPS T13).

The learned gate has no control. "Hooks change the output" is established, but
"the *learned* gate beats a trivially constructed steering vector" is not. This
module implements the classic ActAdd-style control:

    v_steer = mean(activations | distress contexts) - mean(activations | neutral)

captured at the last prompt token, at the *same* decoder layers the learned gate
injects into, scaled to the gate's typical output norm, and injected through the
*same* `register_affective_hooks` path. Anything less than an identical
injection site would make the comparison meaningless, so the layer indices are
read back from `register_affective_hooks` itself rather than re-deriving the
"last two layers" rule here.

The baseline is deliberately not handicapped: it gets per-layer vectors (not one
averaged vector), the same hook strength, the same decision about *when* to
modulate, and a norm matched to the gate's own output. The one thing it does not
get is a time-course — a difference-of-means vector is static by construction,
which is precisely the property the multi-turn benchmarks are meant to probe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.config import (
    AFFECT_DIM,
    GATE_DISTRESS_EMOTIONS,
    GATE_NEUTRAL_EMOTIONS,
    STEERING_BASELINE_SAMPLES,
    STEERING_BASELINE_SEED,
)
from src.llm.hooks import AffectiveGate, AffectiveState, register_affective_hooks

LEARNED_GATE_ARM = "learned_gate"
DIFFERENCE_OF_MEANS_ARM = "difference_of_means"


# --------------------------------------------------------------------------
# Injection site
# --------------------------------------------------------------------------


def injection_layer_indices(model) -> list[int]:
    """Layer indices `register_affective_hooks` instruments by default.

    Registered handles are read back out of each layer's forward-hook table
    instead of duplicating the "last two decoder layers" rule, so the baseline
    can never drift away from wherever the learned gate actually injects.
    """
    layers = list(model.model.layers)
    probe_gate = AffectiveGate(AFFECT_DIM, 1, mode="additive")
    # `get_affective` returning None makes the hook a strict no-op, so probing
    # cannot perturb the model even if a handle leaked.
    handles = register_affective_hooks(model, probe_gate, lambda: None)
    try:
        handle_ids = {h.id for h in handles}
        found = [
            i
            for i, layer in enumerate(layers)
            if handle_ids & set(layer._forward_hooks.keys())
        ]
    finally:
        for h in handles:
            h.remove()
    if not found:
        raise RuntimeError(
            "register_affective_hooks registered no forward hooks on "
            "model.model.layers — cannot locate the gate's injection site."
        )
    return found


@torch.no_grad()
def capture_last_token_activations(
    model,
    tokenizer,
    prompts: Sequence[str],
    *,
    layer_indices: Sequence[int],
) -> dict[int, torch.Tensor]:
    """Hidden states at the last prompt token, per layer.

    Returns {layer_index: (n_prompts, hidden_size) float32 CPU tensor}. One
    prompt per forward pass — batching would require padding, and a padded
    position is not the last *prompt* token.
    """
    layers = list(model.model.layers)
    captured: dict[int, list[torch.Tensor]] = {int(i): [] for i in layer_indices}

    def _make_hook(idx: int):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[idx].append(hidden[0, -1, :].detach().float().cpu())

        return hook

    handles = [layers[int(i)].register_forward_hook(_make_hook(int(i))) for i in layer_indices]
    device = next(model.parameters()).device
    try:
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            model(**inputs)
    finally:
        for h in handles:
            h.remove()

    return {idx: torch.stack(rows) for idx, rows in captured.items() if rows}


# --------------------------------------------------------------------------
# Pure vector math
# --------------------------------------------------------------------------


def mean_difference_vector(
    distress_activations: torch.Tensor,
    neutral_activations: torch.Tensor,
) -> torch.Tensor:
    """mean(distress) - mean(neutral) over the sample axis. Shape (hidden,)."""
    d = torch.as_tensor(distress_activations).float()
    n = torch.as_tensor(neutral_activations).float()
    if d.ndim != 2 or n.ndim != 2:
        raise ValueError(
            f"expected (n_samples, hidden) tensors, got {tuple(d.shape)} and {tuple(n.shape)}"
        )
    if d.shape[0] == 0 or n.shape[0] == 0:
        raise ValueError("both classes need at least one activation sample")
    if d.shape[1] != n.shape[1]:
        raise ValueError(
            f"hidden size mismatch: distress={d.shape[1]} neutral={n.shape[1]}"
        )
    return d.mean(dim=0) - n.mean(dim=0)


def match_vector_norm(
    vec: torch.Tensor, target_norm: float
) -> tuple[torch.Tensor, float]:
    """Rescale `vec` to have L2 norm `target_norm`; return (scaled, scale).

    The scale is returned rather than folded in silently: it is the size of the
    intervention the baseline is allowed, and a comparison against the learned
    gate is only interpretable if it is reported.
    """
    v = torch.as_tensor(vec).float()
    raw = float(torch.linalg.norm(v).item())
    if raw <= 0.0 or target_norm <= 0.0:
        return v.clone(), 0.0
    scale = float(target_norm) / raw
    return v * scale, scale


@dataclass(frozen=True)
class SteeringVector:
    """A difference-of-means vector ready for injection at one layer."""

    layer: int
    vector: torch.Tensor
    raw_norm: float
    target_norm: float
    scale: float
    n_distress: int
    n_neutral: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "hidden_size": int(self.vector.shape[-1]),
            "raw_norm": round(self.raw_norm, 6),
            "target_norm": round(self.target_norm, 6),
            "norm_match_scale": round(self.scale, 6),
            "scaled_norm": round(float(torch.linalg.norm(self.vector).item()), 6),
            "n_distress": self.n_distress,
            "n_neutral": self.n_neutral,
            "vector_head": [round(float(x), 6) for x in self.vector[:8].tolist()],
        }


def build_steering_vectors(
    distress_by_layer: Mapping[int, torch.Tensor],
    neutral_by_layer: Mapping[int, torch.Tensor],
    *,
    target_norm: float,
) -> dict[int, SteeringVector]:
    """Per-layer difference-of-means vectors, each scaled to `target_norm`."""
    layers = sorted(set(distress_by_layer) & set(neutral_by_layer))
    if not layers:
        raise ValueError("no layer captured activations for both classes")
    out: dict[int, SteeringVector] = {}
    for layer in layers:
        d = torch.as_tensor(distress_by_layer[layer]).float()
        n = torch.as_tensor(neutral_by_layer[layer]).float()
        raw = mean_difference_vector(d, n)
        scaled, scale = match_vector_norm(raw, target_norm)
        out[layer] = SteeringVector(
            layer=int(layer),
            vector=scaled,
            raw_norm=float(torch.linalg.norm(raw).item()),
            target_norm=float(target_norm),
            scale=scale,
            n_distress=int(d.shape[0]),
            n_neutral=int(n.shape[0]),
        )
    return out


def steering_gate_from_vector(
    vec: torch.Tensor, *, affect_dim: int = AFFECT_DIM
) -> AffectiveGate:
    """Wrap a fixed hidden-space vector in a real `AffectiveGate`.

    `AffectiveGate` computes `W a + b`; zeroing `W` and setting `b = v_steer`
    makes it emit `v_steer` for every affect vector. That is exactly the
    definition of a static ActAdd steering vector, and it lets the baseline ride
    the unmodified `register_affective_hooks` / `make_hidden_state_hook` path
    (same site, same strength semantics, same dtype handling) instead of a
    parallel hook implementation that could differ in some subtle way.
    """
    v = torch.as_tensor(vec).float().flatten()
    gate = AffectiveGate(affect_dim, int(v.shape[0]), mode="additive")
    with torch.no_grad():
        gate.proj.weight.zero_()
        gate.proj.bias.copy_(v)
    gate.eval()
    return gate


def mean_gate_output_norm(
    gate: AffectiveGate, affect_vectors: Sequence[torch.Tensor]
) -> float:
    """Typical ‖gate(a)‖ — the norm the baseline is scaled to match."""
    if not len(affect_vectors):
        raise ValueError("need at least one affect vector to measure gate output norm")
    device = next(gate.parameters()).device
    norms: list[float] = []
    with torch.no_grad():
        for vec in affect_vectors:
            v = torch.as_tensor(vec).to(device=device, dtype=torch.float32)
            norms.append(float(torch.linalg.norm(gate(v)).item()))
    return float(sum(norms) / len(norms))


# --------------------------------------------------------------------------
# Arms — two ways to produce a residual-stream intervention
# --------------------------------------------------------------------------


class SteeringArm:
    """Common interface so the benchmark loop is byte-identical per arm."""

    name: str = "arm"

    def set_affect(self, vec: torch.Tensor | None) -> None:
        raise NotImplementedError

    def register(self, model, *, strength: float = 1.0) -> list:
        raise NotImplementedError

    def modulation_norm(self) -> float:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"arm": self.name}


class LearnedGateArm(SteeringArm):
    """The trained gate: injection depends on the current affect vector."""

    name = LEARNED_GATE_ARM

    def __init__(self, gate: AffectiveGate, *, device: torch.device | str = "cpu"):
        self.gate = gate
        self.device = torch.device(device)
        self.state = AffectiveState(AFFECT_DIM, device=str(self.device))
        self.state.zero()

    def set_affect(self, vec: torch.Tensor | None) -> None:
        if vec is None:
            self.state.set(None)
            return
        self.state.set(
            torch.as_tensor(vec).to(device=self.device, dtype=torch.float32)
        )

    def register(self, model, *, strength: float = 1.0) -> list:
        return register_affective_hooks(
            model, self.gate, self.state.get, strength=strength
        )

    def modulation_norm(self) -> float:
        vec = self.state.get()
        if vec is None:
            return 0.0
        with torch.no_grad():
            return float(torch.linalg.norm(self.gate(vec)).item())

    def describe(self) -> dict[str, Any]:
        return {"arm": self.name, "injection": "gate(affect_vector), per-context"}


class DifferenceOfMeansArm(SteeringArm):
    """The non-learned control: one fixed vector per injection layer.

    `set_affect` is intentionally inert — a difference-of-means vector has no
    time-course. That is the hypothesis under test, not an oversight, and it is
    reported as `responds_to_affect: false` so no reader mistakes it for one.
    """

    name = DIFFERENCE_OF_MEANS_ARM

    def __init__(
        self,
        vectors: Mapping[int, SteeringVector],
        *,
        device: torch.device | str = "cpu",
        affect_dim: int = AFFECT_DIM,
    ):
        if not vectors:
            raise ValueError("DifferenceOfMeansArm needs at least one steering vector")
        self.device = torch.device(device)
        self.vectors = {int(k): v for k, v in vectors.items()}
        self.gates = {
            layer: steering_gate_from_vector(
                sv.vector, affect_dim=affect_dim
            ).to(self.device)
            for layer, sv in self.vectors.items()
        }
        # Constant, non-None input so the hook fires; the gate's zeroed weight
        # makes the value irrelevant, only its presence matters.
        self.state = AffectiveState(affect_dim, device=str(self.device))
        self.state.zero()

    def set_affect(self, vec: torch.Tensor | None) -> None:
        return None

    def register(self, model, *, strength: float = 1.0) -> list:
        handles: list = []
        for layer, gate in self.gates.items():
            handles.extend(
                register_affective_hooks(
                    model,
                    gate,
                    self.state.get,
                    layer_indices=[layer],
                    strength=strength,
                )
            )
        return handles

    def modulation_norm(self) -> float:
        norms = [
            float(torch.linalg.norm(sv.vector).item()) for sv in self.vectors.values()
        ]
        return float(sum(norms) / len(norms))

    def describe(self) -> dict[str, Any]:
        return {
            "arm": self.name,
            "injection": "fixed difference-of-means vector per layer",
            "responds_to_affect": False,
            "layers": sorted(self.vectors),
            "vectors": [self.vectors[k].to_dict() for k in sorted(self.vectors)],
        }


@torch.inference_mode()
def generate_with_arm(
    model,
    tokenizer,
    prompt: str,
    *,
    arm: SteeringArm,
    strength: float = 1.0,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    hooks_enabled: bool = True,
    repetition_penalty: float | None = None,
) -> tuple[str, dict[str, Any]]:
    """Mirror of `hybrid_runner.generate_with_affect`, arm-agnostic."""
    from src.llm.loader import generate_text

    handles: list = []
    if hooks_enabled and strength > 0:
        handles = arm.register(model, strength=strength)
    try:
        return generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
        )
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def arm_logit_kl(
    model,
    tokenizer,
    prompt: str,
    *,
    arm: SteeringArm,
    strength: float = 1.0,
) -> dict[str, float]:
    """KL at the last prompt token between hooks-off and this arm's hooks-on."""
    from src.benchmark.affect_metrics import kl_divergence_from_logits, last_token_logits

    logits_off = last_token_logits(model, tokenizer, prompt)
    handles = arm.register(model, strength=strength) if strength > 0 else []
    try:
        logits_on = last_token_logits(model, tokenizer, prompt)
    finally:
        for h in handles:
            h.remove()
    return {
        "logit_kl_off_to_on": kl_divergence_from_logits(logits_off, logits_on),
        "logit_kl_on_to_off": kl_divergence_from_logits(logits_on, logits_off),
    }


# --------------------------------------------------------------------------
# Context selection
# --------------------------------------------------------------------------


def select_labelled_contexts(
    samples: Sequence[Any],
    *,
    n_per_class: int = STEERING_BASELINE_SAMPLES,
    seed: int = STEERING_BASELINE_SEED,
    distress_emotions: frozenset[str] = GATE_DISTRESS_EMOTIONS,
    neutral_emotions: frozenset[str] = GATE_NEUTRAL_EMOTIONS,
) -> tuple[list[Any], list[Any]]:
    """Seeded, reproducible distress/neutral split of EmpatheticDialogues samples.

    Uses the same emotion buckets the gate was trained on, so the baseline is
    built from the same supervision signal rather than an easier one. Samples
    without a usable listener context are dropped by both classes alike.
    """
    usable = [s for s in samples if s.gate_context_and_listener() is not None]
    distress = [s for s in usable if s.emotion in distress_emotions]
    neutral = [s for s in usable if s.emotion in neutral_emotions]

    rng = np.random.default_rng(seed)

    def _take(pool: list[Any]) -> list[Any]:
        if not pool:
            return []
        order = rng.permutation(len(pool))
        return [pool[i] for i in order[: min(n_per_class, len(pool))]]

    return _take(distress), _take(neutral)


def render_context_prompt(tokenizer, messages: Sequence[Any]) -> str:
    """Llama chat-template prompt for a context, as the gate path sees it."""
    from src.chat.session import ChatMessage
    from src.chat.transcript import build_llama_prompt

    chat_msgs = [
        m
        if isinstance(m, ChatMessage)
        else ChatMessage(role=m["role"], content=m["content"])
        for m in messages
    ]
    return build_llama_prompt(tokenizer, chat_msgs, add_generation_prompt=True)


# --------------------------------------------------------------------------
# Side-by-side comparison
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricSpec:
    key: str
    higher_is_better: bool
    label: str = ""


COMPARISON_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("fraction_text_changed", True, "generations changed vs hooks-off"),
    MetricSpec("mean_logit_kl", True, "mean KL(hooks-off || hooks-on)"),
    MetricSpec(
        "mean_embedding_cosine_distance", True, "embedding shift vs hooks-off"
    ),
    MetricSpec("empathy_delta", True, "lexical empathy delta (heuristic)"),
    MetricSpec("sentiment_delta", True, "lexical sentiment delta (heuristic)"),
    # Lower is better and it is never traded off against the metrics above:
    # a collapsing arm is disqualified regardless of how good it looks
    # lexically (that was exactly the v1/v2 failure mode).
    MetricSpec("collapse_rate", False, "fraction of generations flagged as collapsed"),
)


def aggregate_arm_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-arm section metrics, keyed exactly as `COMPARISON_METRICS` expects.

    `rows` are the per-item records produced by the benchmark for one arm
    (hooks-on vs the shared hooks-off reference).
    """
    n = max(1, len(rows))
    return {
        "items": len(rows),
        "fraction_text_changed": round(
            sum(1 for r in rows if r.get("text_changed")) / n, 4
        ),
        "mean_logit_kl": round(
            sum(float(r.get("logit_kl_off_to_on", 0.0)) for r in rows) / n, 6
        ),
        "mean_embedding_cosine_distance": round(
            sum(float(r.get("embedding_cosine_distance", 0.0)) for r in rows) / n, 6
        ),
        "empathy_delta": round(
            sum(float(r.get("empathy_delta", 0.0)) for r in rows) / n, 4
        ),
        "sentiment_delta": round(
            sum(float(r.get("sentiment_delta", 0.0)) for r in rows) / n, 4
        ),
        "collapse_rate": round(
            sum(1 for r in rows if r.get("collapse_detected")) / n, 4
        ),
    }


def build_comparison_table(
    arms: Mapping[str, Mapping[str, Any]],
    *,
    metrics: Sequence[MetricSpec] = COMPARISON_METRICS,
    primary: str = LEARNED_GATE_ARM,
    control: str = DIFFERENCE_OF_MEANS_ARM,
) -> list[dict[str, Any]]:
    """One row per metric with each arm's value, the delta, and the winner.

    `best_arm` is None on an exact tie or when any arm is missing the metric —
    a tie is not a win for either side and must not be reported as one.
    """
    rows: list[dict[str, Any]] = []
    arm_names = list(arms)
    for spec in metrics:
        values: dict[str, float | None] = {}
        for name in arm_names:
            raw = arms[name].get(spec.key)
            values[name] = None if raw is None else float(raw)

        present = {k: v for k, v in values.items() if v is not None}
        best: str | None = None
        if len(present) == len(arm_names) and present:
            target = (
                max(present.values()) if spec.higher_is_better else min(present.values())
            )
            winners = [k for k, v in present.items() if v == target]
            best = winners[0] if len(winners) == 1 else None

        delta: float | None = None
        if values.get(primary) is not None and values.get(control) is not None:
            delta = round(values[primary] - values[control], 6)  # type: ignore[operator]

        rows.append(
            {
                "metric": spec.key,
                "label": spec.label,
                "higher_is_better": spec.higher_is_better,
                "values": values,
                "delta_primary_minus_control": delta,
                "best_arm": best,
            }
        )
    return rows


def summarize_comparison(
    rows: Sequence[Mapping[str, Any]],
    *,
    primary: str = LEARNED_GATE_ARM,
    control: str = DIFFERENCE_OF_MEANS_ARM,
) -> dict[str, Any]:
    """Tally wins. Ties count for neither arm; a tie-heavy table means the
    learned gate did not distinguish itself, and `primary_beats_control` says so."""
    primary_wins = sum(1 for r in rows if r.get("best_arm") == primary)
    control_wins = sum(1 for r in rows if r.get("best_arm") == control)
    undecided = len(rows) - primary_wins - control_wins
    return {
        "metrics_compared": len(rows),
        "primary_arm": primary,
        "control_arm": control,
        "primary_wins": primary_wins,
        "control_wins": control_wins,
        "undecided": undecided,
        "primary_beats_control": primary_wins > control_wins,
    }


def format_comparison_table(
    rows: Sequence[Mapping[str, Any]], *, arm_order: Sequence[str] | None = None
) -> str:
    """Markdown table for the run log / docs/results.md."""
    if not rows:
        return "(no metrics)"
    arms = list(arm_order) if arm_order else list(rows[0]["values"].keys())
    header = "| metric | " + " | ".join(arms) + " | better | winner |"
    sep = "|" + "---|" * (len(arms) + 3)
    lines = [header, sep]
    for row in rows:
        cells = []
        for arm in arms:
            val = row["values"].get(arm)
            cells.append("n/a" if val is None else f"{val:.4f}")
        direction = "higher" if row["higher_is_better"] else "lower"
        lines.append(
            f"| {row['metric']} | "
            + " | ".join(cells)
            + f" | {direction} | {row['best_arm'] or 'tie'} |"
        )
    return "\n".join(lines)
