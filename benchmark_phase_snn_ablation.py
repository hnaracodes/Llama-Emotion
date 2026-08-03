"""
SNN ablation (NEXT_STEPS.md T5): does the spiking amygdala earn its place?

Trains two gates from identical seeds, schedules, and data — one on the
encoder -> delta-modulation -> SNN path (`use_snn=True`), one fed the encoder's
32-d output directly (`use_snn=False`) — then runs both through the Phase 4
extended prompt ablation, the chat A/B transcripts, and the holdout scenario
set, reporting them side by side.

Usage:
  modal run benchmark_phase_snn_ablation.py::snn_ablation
  modal run benchmark_phase_snn_ablation.py::snn_ablation --no-train   # reuse checkpoints
  modal run benchmark_phase_snn_ablation.py::snn_ablation --max-samples 100 --epochs 1

Both arms must be trained in the same invocation (or from the same `--seed`) for
the comparison to be an ablation rather than two unrelated runs.

Interpretation is the reader's job. This script reports the numbers and the
direction each metric improves in; it does not declare a winner.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Sequence

from src.common import affective_image, app, gpu_kwargs, model_volume
from src.config import (
    BENCHMARK_MAX_NEW_TOKENS,
    GATE_GPU_TIMEOUT_SEC,
    GATE_HOLDOUT_CE_SEED,
    GATE_TRAIN_EPOCHS,
    GATE_TRAIN_MAX_SAMPLES,
    MODEL_ID,
)

ARM_SNN = "snn"
ARM_ENCODER_DIRECT = "encoder_direct"
ABLATION_ARMS: tuple[str, str] = (ARM_SNN, ARM_ENCODER_DIRECT)

# Both arms seed numpy/torch/random with this before `train_gate_loop` so the
# sample schedule, per-epoch shuffles, and gate initialization match. The only
# intended difference between the arms is the affect-vector path.
ABLATION_TRAIN_SEED = 20250801

# (key, description, higher_is_better). `higher_is_better` is a property of the
# metric, not a prediction about which arm wins.
COMPARISON_METRICS: tuple[tuple[str, str, bool], ...] = (
    (
        "holdout_ce_delta",
        "Mean listener CE(hooks off) - CE(hooks on) on fixed validation samples "
        "disjoint from the set that drove checkpoint selection",
        True,
    ),
    (
        "fraction_text_changed",
        "Share of eval rows where hooks-on text differs from hooks-off",
        True,
    ),
    (
        "mean_logit_kl",
        "Mean KL at last prompt token, hooks-off vs hooks-on",
        True,
    ),
    (
        "mean_empathy_delta",
        "Mean lexical empathy delta, hooks-on minus hooks-off (heuristic)",
        True,
    ),
    (
        "collapse_rate",
        "Share of hooks-on generations flagged as empathy-repetition collapse",
        False,
    ),
)


# --- pure helpers (unit-tested in tests/test_snn_ablation.py) --------------


def arm_uses_snn(arm: str) -> bool:
    if arm not in ABLATION_ARMS:
        raise ValueError(f"Unknown ablation arm {arm!r}; expected one of {ABLATION_ARMS}")
    return arm == ARM_SNN


def arm_out_dirname(arm: str) -> str:
    """Sub-directory under the gate checkpoint dir holding this arm's gate."""
    return f"ablation_{arm}"


def split_ce_sample_sets(valid_samples: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """Split the validation split into (selection set, report set).

    The selection set is exactly the one gate training optimized checkpoint
    choice against (T4), so its CE delta is biased upward by that selection and
    is reported only for continuity. The report set is drawn from what remains
    and is guaranteed disjoint from it, so the ablation's headline CE number is
    measured on samples that influenced neither training nor checkpoint choice.
    """
    from src.benchmark.gate_holdout import select_holdout_ce_samples

    selection = select_holdout_ce_samples(valid_samples)
    selection_ids = {s.conv_id for s in selection}
    report = select_holdout_ce_samples(
        [s for s in valid_samples if s.conv_id not in selection_ids],
        seed=GATE_HOLDOUT_CE_SEED + 1,
    )
    return selection, report


def _mean(values: Sequence[float]) -> float | None:
    vals = list(values)
    if not vals:
        return None
    return sum(vals) / len(vals)


def summarize_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate hooks-off vs hooks-on comparison rows into arm-level metrics.

    Every value is None when there is nothing to aggregate — an empty eval
    block reports "not measured", never a measured zero.
    """
    rows = list(rows)
    n = len(rows)
    kls = [float(r["logit_kl"]) for r in rows if r.get("logit_kl") is not None]
    empathy = [
        float(r["empathy_delta"]) for r in rows if r.get("empathy_delta") is not None
    ]
    changed = sum(1 for r in rows if r.get("text_changed"))
    collapsed = sum(1 for r in rows if r.get("collapse_detected"))
    mean_empathy = _mean(empathy)
    mean_kl = _mean(kls)
    return {
        "rows": n,
        "text_changed_count": changed,
        "fraction_text_changed": round(changed / n, 4) if n else None,
        "collapse_count": collapsed,
        "collapse_rate": round(collapsed / n, 4) if n else None,
        "mean_empathy_delta": round(mean_empathy, 4) if mean_empathy is not None else None,
        "mean_logit_kl": round(mean_kl, 6) if mean_kl is not None else None,
    }


def summarize_arm(
    *,
    arm: str,
    blocks: dict[str, list[dict[str, Any]]],
    holdout_ce_delta: float | None,
    holdout_ce_samples: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Per-block and pooled metrics for one ablation arm."""
    by_block = {name: summarize_rows(rows) for name, rows in blocks.items()}
    pooled = [row for rows in blocks.values() for row in rows]
    return {
        "arm": arm,
        "use_snn": arm_uses_snn(arm),
        "holdout_ce_delta": (
            round(float(holdout_ce_delta), 6) if holdout_ce_delta is not None else None
        ),
        "holdout_ce_samples": int(holdout_ce_samples),
        "by_block": by_block,
        "overall": summarize_rows(pooled),
        **(extra or {}),
    }


def _metric_value(summary: dict[str, Any], key: str) -> float | None:
    if key in summary:
        value = summary[key]
    else:
        value = summary.get("overall", {}).get(key)
    return None if value is None else float(value)


def build_comparison_table(arm_summaries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Side-by-side rows, one per comparison metric.

    `delta_snn_minus_encoder_direct` is a plain difference, left None when
    either arm is missing the metric. No arm is labelled better here: the
    direction that counts as better varies per metric and is carried in
    `higher_is_better` for the reader to apply.
    """
    table: list[dict[str, Any]] = []
    for key, description, higher_is_better in COMPARISON_METRICS:
        row: dict[str, Any] = {
            "metric": key,
            "description": description,
            "higher_is_better": higher_is_better,
        }
        for arm in ABLATION_ARMS:
            summary = arm_summaries.get(arm)
            row[arm] = _metric_value(summary, key) if summary else None
        snn_val, direct_val = row[ARM_SNN], row[ARM_ENCODER_DIRECT]
        row["delta_snn_minus_encoder_direct"] = (
            round(snn_val - direct_val, 6)
            if snn_val is not None and direct_val is not None
            else None
        )
        table.append(row)
    return table


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def render_comparison_markdown(table: list[dict[str, Any]]) -> str:
    """Render the comparison table as markdown for pasting into docs/results.md."""
    lines = [
        f"| Metric | {ARM_SNN} | {ARM_ENCODER_DIRECT} | delta (snn - direct) | better |",
        "|---|---|---|---|---|",
    ]
    for row in table:
        lines.append(
            "| {metric} | {snn} | {direct} | {delta} | {better} |".format(
                metric=row["metric"],
                snn=_fmt(row.get(ARM_SNN)),
                direct=_fmt(row.get(ARM_ENCODER_DIRECT)),
                delta=_fmt(row.get("delta_snn_minus_encoder_direct")),
                better="higher" if row["higher_is_better"] else "lower",
            )
        )
    return "\n".join(lines)


# --- Modal jobs -----------------------------------------------------------


@app.function(
    image=affective_image,
    **{**gpu_kwargs(), "timeout": GATE_GPU_TIMEOUT_SEC},
)
def train_ablation_arm(
    arm: str,
    max_samples: int = GATE_TRAIN_MAX_SAMPLES,
    epochs: int = GATE_TRAIN_EPOCHS,
    seed: int = ABLATION_TRAIN_SEED,
) -> dict:
    """Train one arm's gate. Identical seed/schedule/data across both arms."""
    import random

    import numpy as np
    import torch

    from src.data.ensure import ensure_empatheticdialogues
    from src.runtime_paths import empatheticdialogues_dir, gate_ckpt_dir
    from src.train.gate import train_gate_loop

    use_snn = arm_uses_snn(arm)
    data_dir = ensure_empatheticdialogues(empatheticdialogues_dir())

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    out_dir = gate_ckpt_dir() / arm_out_dirname(arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = train_gate_loop(
        data_dir=data_dir,
        out_dir=out_dir,
        max_samples=max_samples,
        epochs=epochs,
        use_snn=use_snn,
    )
    result["ablation_arm"] = arm
    result["ablation_seed"] = seed
    model_volume.commit()
    return result


@app.function(
    image=affective_image,
    **{**gpu_kwargs(), "timeout": GATE_GPU_TIMEOUT_SEC},
)
def evaluate_ablation_arm(
    arm: str,
    max_new_tokens: int = BENCHMARK_MAX_NEW_TOKENS,
    max_scenarios: int = 0,
) -> dict:
    """Run one arm's gate through Phase 4 ablation + chat A/B + holdout scenarios."""
    import numpy as np
    import torch

    from src.benchmark.affect_metrics import compare_generations
    from src.benchmark.gate_holdout import detect_empathy_collapse
    from src.benchmark.hybrid_runner import generate_with_affect, prompt_logit_kl_with_affect
    from src.benchmark.scenarios import load_holdout_scenarios
    from src.brain.checkpoints import load_amygdala, load_encoder, load_gate
    from src.chat.session import ChatMessage
    from src.chat.transcript import build_llama_prompt
    from src.config import (
        AFFECT_DIM,
        CHAT_AB_TRANSCRIPTS,
        CHAT_AB_USER_QUESTION,
        GATE_CKPT_NAME,
        PHASE4_ABLATION_PROMPTS,
    )
    from src.data.ensure import ensure_empatheticdialogues
    from src.affective.dataset import EmpatheticDialoguesDataset
    from src.llm.hooks import AffectiveGate
    from src.llm.loader import load_quantized_llama
    from src.runtime_paths import benchmarks_dir, empatheticdialogues_dir, gate_ckpt_dir
    from src.train.gate import _holdout_ce_delta
    from src.train.gate_vector import build_gate_affect_vector

    use_snn = arm_uses_snn(arm)

    model, tokenizer = load_quantized_llama()
    device = next(model.parameters()).device
    hidden = model.config.hidden_size

    gate = AffectiveGate(AFFECT_DIM, hidden, mode="additive").to(device)
    gate_path = gate_ckpt_dir() / arm_out_dirname(arm) / GATE_CKPT_NAME
    gate_meta = load_gate(
        gate,
        path=gate_path,
        model_id=MODEL_ID,
        hidden_size=hidden,
        device=str(device),
    )
    gate.eval()

    encoder, enc_meta = load_encoder(device="cpu")
    amygdala, amy_meta = load_amygdala(input_dim=AFFECT_DIM, device=str(device))

    def affect_for(messages: list[dict[str, str]]) -> torch.Tensor:
        vec, _, _ = build_gate_affect_vector(
            messages,
            encoder=encoder,
            amygdala=amygdala,
            device=device,
            use_snn=use_snn,
        )
        return vec

    def ab_row(prompt: str, affect: torch.Tensor, *, with_kl: bool) -> dict:
        """One hooks-off vs hooks-on comparison at a fixed prompt."""
        off_text, off_stats = generate_with_affect(
            model,
            tokenizer,
            prompt,
            affect_vector=affect,
            gate=gate,
            strength=1.0,
            hooks_enabled=False,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        on_text, on_stats = generate_with_affect(
            model,
            tokenizer,
            prompt,
            affect_vector=affect,
            gate=gate,
            strength=1.0,
            hooks_enabled=True,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        # Collapse detection and text comparison run on the newly generated
        # continuation only; the shared prompt would otherwise dominate both.
        off_new = off_stats.get("new_text", off_text)
        on_new = on_stats.get("new_text", on_text)
        cmp = compare_generations(off_new, on_new, model=model, tokenizer=tokenizer)
        row: dict[str, Any] = {
            "hooks_off_preview": off_new[:400],
            "hooks_on_preview": on_new[:400],
            "collapse_detected": detect_empathy_collapse(on_new),
            "affect_vector_norm": round(float(torch.linalg.norm(affect).item()), 4),
            **cmp,
        }
        if with_kl:
            kl = prompt_logit_kl_with_affect(
                model,
                tokenizer,
                prompt,
                vec_a=affect,
                vec_b=affect,
                gate=gate,
                strength=1.0,
                hooks_off_a=True,
            )
            row["logit_kl"] = kl["logit_kl_a_to_b"]
        return row

    # Block 1 — Phase 4 extended prompt ablation (single-turn prompts).
    ref_msgs = [{"role": "user", "content": "I feel anxious and need support."}]
    aff_high = affect_for(ref_msgs)
    phase4_rows = [
        {"prompt_id": item["id"], **ab_row(item["prompt"], aff_high, with_kl=True)}
        for item in PHASE4_ABLATION_PROMPTS
    ]

    # Block 2 — chat A/B transcripts, affect derived from each transcript.
    chat_rows = []
    for scenario_id, turns in CHAT_AB_TRANSCRIPTS.items():
        msgs = [{"role": t["role"], "content": t["content"]} for t in turns]
        history = [ChatMessage(role=m["role"], content=m["content"]) for m in msgs]
        history.append(ChatMessage(role="user", content=CHAT_AB_USER_QUESTION))
        prompt = build_llama_prompt(tokenizer, history, add_generation_prompt=True)
        chat_rows.append(
            {
                "scenario_id": scenario_id,
                **ab_row(prompt, affect_for(msgs), with_kl=True),
            }
        )

    # Block 3 — the holdout scenario set (data/scenarios/*.json).
    scenarios = load_holdout_scenarios()
    if max_scenarios > 0:
        scenarios = scenarios[:max_scenarios]
    scenario_rows = []
    for sc in scenarios:
        msgs = sc.transcript_messages()
        history = [ChatMessage(role=m["role"], content=m["content"]) for m in msgs]
        history.append(ChatMessage(role="user", content=sc.eval_question))
        prompt = build_llama_prompt(tokenizer, history, add_generation_prompt=True)
        scenario_rows.append(
            {
                "scenario_id": sc.id,
                "category": sc.category,
                "turns": sc.turn_count,
                **ab_row(prompt, affect_for(msgs), with_kl=False),
            }
        )

    # Block 4 — held-out listener CE delta, scored through this arm's path.
    #
    # Two sets, because they answer different questions. The *selection* set is
    # the one T4 checkpoint selection optimized against during training, so its
    # CE delta is biased upward by that selection and is reported only for
    # continuity with `train_gate.json`. The *report* set is disjoint from it and
    # is what the comparison table uses.
    data_dir = ensure_empatheticdialogues(empatheticdialogues_dir())
    valid_samples = EmpatheticDialoguesDataset("valid", data_dir=data_dir).samples
    selection_samples, report_samples = split_ce_sample_sets(valid_samples)

    def ce_delta_over(samples):
        return _holdout_ce_delta(
            model,
            tokenizer,
            gate,
            amygdala,
            encoder,
            samples,
            device=device,
            use_snn=use_snn,
        )

    ce_delta, ce_n = ce_delta_over(report_samples)
    selection_ce_delta, selection_ce_n = ce_delta_over(selection_samples)

    with torch.no_grad():
        gate_output_norm = float(gate(aff_high).norm().item())

    summary = summarize_arm(
        arm=arm,
        blocks={
            "phase4_ablation": phase4_rows,
            "chat_ab": chat_rows,
            "scenario_holdout": scenario_rows,
        },
        holdout_ce_delta=ce_delta,
        holdout_ce_samples=ce_n,
        extra={
            "gate_source": gate_meta.source,
            "gate_checkpoint": str(gate_path),
            "encoder_source": enc_meta.source,
            "amygdala_source": amy_meta.source,
            "gate_output_norm": round(gate_output_norm, 6),
            "affect_vector_norm_ref": round(float(np.linalg.norm(aff_high.cpu().numpy())), 4),
            "max_new_tokens": max_new_tokens,
            "holdout_ce_delta_selection_set": (
                round(float(selection_ce_delta), 6)
                if selection_ce_delta is not None
                else None
            ),
            "holdout_ce_selection_samples": selection_ce_n,
        },
    )
    result = {
        "model_id": MODEL_ID,
        "phase": "snn_ablation_arm",
        "arm": arm,
        "metric_type": "heuristic",
        "summary": summary,
        "phase4_ablation": phase4_rows,
        "chat_ab": chat_rows,
        "scenario_holdout": scenario_rows,
    }

    out_path = benchmarks_dir() / f"phase_snn_ablation_{arm}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    model_volume.commit()
    return result


# Named explicitly (like train_gate.py) rather than defaulting to "main":
# every root script shares the one `src.common.app`, so two modules registering
# an unnamed entrypoint cannot be imported into the same process. Tests import
# this module for its helper functions alongside other entrypoint modules.
@app.local_entrypoint(name="snn_ablation")
def main(
    train: bool = True,
    max_samples: int = GATE_TRAIN_MAX_SAMPLES,
    epochs: int = GATE_TRAIN_EPOCHS,
    max_new_tokens: int = BENCHMARK_MAX_NEW_TOKENS,
    max_scenarios: int = 0,
    seed: int = ABLATION_TRAIN_SEED,
):
    from src.runtime_paths import benchmarks_dir

    training: dict[str, Any] = {}
    if train:
        for arm in ABLATION_ARMS:
            print(f"[snn-ablation] training arm={arm} seed={seed}", flush=True)
            training[arm] = train_ablation_arm.remote(arm, max_samples, epochs, seed)

    arm_results: dict[str, Any] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in ABLATION_ARMS:
        print(f"[snn-ablation] evaluating arm={arm}", flush=True)
        res = evaluate_ablation_arm.remote(arm, max_new_tokens, max_scenarios)
        arm_results[arm] = res
        arm_summaries[arm] = res["summary"]

    table = build_comparison_table(arm_summaries)
    report = {
        "model_id": MODEL_ID,
        "phase": "snn_ablation",
        "metric_type": "heuristic",
        "interpretation": (
            "Side-by-side only. empathy_delta is a lexical heuristic, not "
            "ground-truth empathy. holdout_ce_delta is the quality metric with "
            "the least heuristic content: it is measured against real human "
            "listener replies on validation samples used neither in training "
            "nor in checkpoint selection."
        ),
        "arms": ABLATION_ARMS,
        "ablation_seed": seed,
        "trained_this_run": bool(train),
        "training": training,
        "comparison": table,
        "arm_summaries": arm_summaries,
    }

    out_path = benchmarks_dir() / "phase_snn_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(render_comparison_markdown(table))
    print(f"\n[snn-ablation] report written to {out_path}")
    print(json.dumps({"comparison": table}, indent=2))
