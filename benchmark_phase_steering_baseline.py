"""
Steering baseline benchmark (NEXT_STEPS T13): trained gate vs difference-of-means
activation steering (ActAdd-style), run side by side through Phase 4 extended,
chat A/B, and the 29 holdout scenarios.

The control vector is built from ~100 distress- and ~100 neutral-labelled
EmpatheticDialogues contexts, captured at the last prompt token at the *same*
decoder layers `register_affective_hooks` instruments, scaled to the trained
gate's typical output norm, and injected through the same hook path. See
`src/benchmark/steering_baseline.py` for the reusable, unit-tested logic.

Both arms are compared against a single shared hooks-off generation per prompt
(greedy decoding, so it is deterministic and reused rather than re-run per arm).
All text metrics run on the newly generated continuation only, never on the
prompt + scripted transcript.

Usage:
  modal run benchmark_phase_steering_baseline.py
  modal run benchmark_phase_steering_baseline.py --samples 50 --max-scenarios 8
"""

from __future__ import annotations

import json

from src.common import affective_image, app, gpu_kwargs, model_volume
from src.config import (
    BENCHMARK_MAX_NEW_TOKENS,
    CHAT_AB_TRANSCRIPTS,
    CHAT_AB_USER_QUESTION,
    GATE_GPU_TIMEOUT_SEC,
    MODEL_ID,
    PHASE4_ABLATION_PROMPTS,
    STEERING_BASELINE_SAMPLES,
    STEERING_BASELINE_SEED,
)

# Two arms x (5 ablation prompts + 3 chat A/B scenarios + 29 holdout scenarios)
# plus ~200 activation-capture forwards is far past the 600s GPU_TIMEOUT_SEC that
# single-shot benchmarks use; reuse the long training timeout.
_steering_gpu_kwargs = {**gpu_kwargs(), "timeout": GATE_GPU_TIMEOUT_SEC}


@app.function(image=affective_image, **_steering_gpu_kwargs)
def benchmark_phase_steering_baseline(
    samples: int = STEERING_BASELINE_SAMPLES,
    seed: int = STEERING_BASELINE_SEED,
    max_new_tokens: int = BENCHMARK_MAX_NEW_TOKENS,
    max_scenarios: int = 0,
    strength: float = 1.0,
) -> dict:
    import numpy as np
    import torch

    from src.affective.affect_norm import clip_affect_norm
    from src.affective.dataset import EmpatheticDialoguesDataset
    from src.affective.pipeline import run_encoder_pipeline
    from src.benchmark.affect_metrics import compare_generations
    from src.benchmark.gate_holdout import collapse_score, detect_empathy_collapse
    from src.benchmark.hybrid_runner import build_affect_vectors, make_gate
    from src.benchmark.phenotype import build_phenotype
    from src.benchmark.scenarios import load_holdout_scenarios
    from src.benchmark.steering_baseline import (
        DIFFERENCE_OF_MEANS_ARM,
        LEARNED_GATE_ARM,
        DifferenceOfMeansArm,
        LearnedGateArm,
        aggregate_arm_rows,
        arm_logit_kl,
        build_comparison_table,
        build_steering_vectors,
        capture_last_token_activations,
        format_comparison_table,
        generate_with_arm,
        injection_layer_indices,
        mean_gate_output_norm,
        render_context_prompt,
        select_labelled_contexts,
        summarize_comparison,
    )
    from src.brain.checkpoints import load_amygdala, load_encoder
    from src.chat.session import ChatMessage
    from src.chat.signatures import extract_signature_from_pipeline
    from src.chat.transcript import build_llama_prompt
    from src.config import AFFECT_DIM, DEFAULT_REPETITION_PENALTY
    from src.llm.loader import load_quantized_llama
    from src.runtime_paths import benchmarks_dir, empatheticdialogues_dir
    from src.train.gate_vector import build_gate_affect_vector

    model, tokenizer = load_quantized_llama()
    device = next(model.parameters()).device
    gate, gate_meta = make_gate(model)
    encoder, enc_meta = load_encoder(device="cpu")
    amygdala, amy_meta = load_amygdala(input_dim=AFFECT_DIM, device=str(device))

    # ---------------- build the difference-of-means control ----------------
    train_ds = EmpatheticDialoguesDataset("train", data_dir=empatheticdialogues_dir())
    distress_samples, neutral_samples = select_labelled_contexts(
        train_ds.samples, n_per_class=samples, seed=seed
    )
    if not distress_samples or not neutral_samples:
        raise RuntimeError(
            "EmpatheticDialogues yielded no distress/neutral contexts "
            f"(distress={len(distress_samples)}, neutral={len(neutral_samples)}) — "
            "cannot build a difference-of-means steering vector."
        )

    def _contexts(samples_list) -> list[list[dict[str, str]]]:
        out = []
        for s in samples_list:
            pair = s.gate_context_and_listener()
            if pair is not None:
                out.append(pair[0])
        return out

    distress_contexts = _contexts(distress_samples)
    neutral_contexts = _contexts(neutral_samples)
    layer_indices = injection_layer_indices(model)

    distress_acts = capture_last_token_activations(
        model,
        tokenizer,
        [render_context_prompt(tokenizer, c) for c in distress_contexts],
        layer_indices=layer_indices,
    )
    neutral_acts = capture_last_token_activations(
        model,
        tokenizer,
        [render_context_prompt(tokenizer, c) for c in neutral_contexts],
        layer_indices=layer_indices,
    )

    # Norm target: what the trained gate typically emits on these same
    # contexts. Reported explicitly so the size of each intervention is
    # auditable rather than an implicit advantage for either arm.
    gate_affect_vectors = []
    for ctx in distress_contexts + neutral_contexts:
        vec, _, _ = build_gate_affect_vector(
            ctx, encoder=encoder, amygdala=amygdala, device=device
        )
        gate_affect_vectors.append(vec)
    target_norm = mean_gate_output_norm(gate, gate_affect_vectors)

    steering_vectors = build_steering_vectors(
        distress_acts, neutral_acts, target_norm=target_norm
    )

    learned_arm = LearnedGateArm(gate, device=device)
    baseline_arm = DifferenceOfMeansArm(steering_vectors, device=device)
    arms = {LEARNED_GATE_ARM: learned_arm, DIFFERENCE_OF_MEANS_ARM: baseline_arm}

    # ---------------- shared per-item runner ----------------
    def _run_item(item_id: str, prompt: str, affect_vector, extra: dict) -> dict:
        """One hooks-off reference generation, then one generation per arm.

        Greedy decoding (temperature=0.0) makes the hooks-off run deterministic,
        so both arms are compared against exactly the same reference text.
        """
        off_text, off_stats = generate_with_arm(
            model,
            tokenizer,
            prompt,
            arm=learned_arm,
            strength=strength,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            hooks_enabled=False,
            repetition_penalty=DEFAULT_REPETITION_PENALTY,
        )
        off_new = off_stats.get("new_text", off_text)
        row: dict = {
            "id": item_id,
            "hooks_off_text": off_new,
            "hooks_off_preview": off_new[-400:],
            "hooks_off_collapse": detect_empathy_collapse(off_new),
            **extra,
        }
        for name, arm in arms.items():
            arm.set_affect(affect_vector)
            on_text, on_stats = generate_with_arm(
                model,
                tokenizer,
                prompt,
                arm=arm,
                strength=strength,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                hooks_enabled=True,
                repetition_penalty=DEFAULT_REPETITION_PENALTY,
            )
            on_new = on_stats.get("new_text", on_text)
            cmp = compare_generations(off_new, on_new, model=model, tokenizer=tokenizer)
            kl = arm_logit_kl(model, tokenizer, prompt, arm=arm, strength=strength)
            row[name] = {
                "preview": on_new[-400:],
                "generated_text": on_new,
                "modulation_norm": round(arm.modulation_norm(), 6),
                "collapse_detected": detect_empathy_collapse(on_new),
                "collapse_score": round(collapse_score(on_new), 4),
                **cmp,
                **kl,
            }
        return row

    def _section(rows: list[dict]) -> dict:
        per_arm = {
            name: aggregate_arm_rows([r[name] for r in rows if name in r])
            for name in arms
        }
        table = build_comparison_table(per_arm)
        return {
            "rows": rows,
            "metrics": per_arm,
            "comparison": table,
            "summary": summarize_comparison(table),
            "table_markdown": format_comparison_table(
                table, arm_order=[LEARNED_GATE_ARM, DIFFERENCE_OF_MEANS_ARM]
            ),
        }

    # ---------------- Phase 4 extended prompt ablation ----------------
    vectors_meta = build_affect_vectors(device)
    phase4_rows = [
        _run_item(
            entry["id"],
            entry["prompt"],
            vectors_meta["aff_high"],
            {"prompt": entry["prompt"], "section": "phase4_extended"},
        )
        for entry in PHASE4_ABLATION_PROMPTS
    ]

    # ---------------- chat A/B ----------------
    def _affect_from_transcript(msgs: list[dict[str, str]]):
        pipe, source = run_encoder_pipeline(msgs, encoder=encoder)
        fmri_ts = np.zeros((pipe["T"], 1), dtype=np.float32)
        sig = extract_signature_from_pipeline(
            fmri_ts, pipe, amygdala=amygdala, device=device
        )
        # Clip exactly as ChatEngine and `generate_with_affect` do, so the
        # learned arm sees the same affect magnitude it sees everywhere else.
        vec = clip_affect_norm(np.asarray(sig["vector"], dtype=np.float32))
        return torch.from_numpy(vec).to(device=device, dtype=torch.float32), source

    chat_ab_rows = []
    for scenario_id, turns in CHAT_AB_TRANSCRIPTS.items():
        msgs = [{"role": t["role"], "content": t["content"]} for t in turns]
        affect, source = _affect_from_transcript(msgs)
        history = [ChatMessage(role=m["role"], content=m["content"]) for m in msgs]
        history.append(ChatMessage(role="user", content=CHAT_AB_USER_QUESTION))
        prompt = build_llama_prompt(tokenizer, history, add_generation_prompt=True)
        chat_ab_rows.append(
            _run_item(
                scenario_id,
                prompt,
                affect,
                {
                    "section": "chat_ab",
                    "affect_source": source,
                    "affect_vector_norm": round(float(torch.linalg.norm(affect)), 4),
                },
            )
        )

    # ---------------- 29 holdout scenarios ----------------
    scenarios = load_holdout_scenarios()
    if max_scenarios > 0:
        scenarios = scenarios[:max_scenarios]
    scenario_rows = []
    for sc in scenarios:
        msgs = sc.transcript_messages()
        affect, source = _affect_from_transcript(msgs)
        history = [ChatMessage(role=m["role"], content=m["content"]) for m in msgs]
        history.append(ChatMessage(role="user", content=sc.eval_question))
        prompt = build_llama_prompt(tokenizer, history, add_generation_prompt=True)
        scenario_rows.append(
            _run_item(
                sc.id,
                prompt,
                affect,
                {
                    "section": "scenarios",
                    "category": sc.category,
                    "tags": list(sc.tags),
                    "turns": sc.turn_count,
                    "affect_source": source,
                    "affect_vector_norm": round(float(torch.linalg.norm(affect)), 4),
                },
            )
        )

    sections = {
        "phase4_extended": _section(phase4_rows),
        "chat_ab": _section(chat_ab_rows),
        "scenarios": _section(scenario_rows),
    }

    all_rows = phase4_rows + chat_ab_rows + scenario_rows
    overall_metrics = {
        name: aggregate_arm_rows([r[name] for r in all_rows if name in r])
        for name in arms
    }
    overall_table = build_comparison_table(overall_metrics)

    phenotypes = {
        name: build_phenotype(
            [
                {
                    "conditions": {
                        "neutral": {"generated_text": r["hooks_off_text"]},
                        "high_affect": {"generated_text": r[name]["generated_text"]},
                    }
                }
                for r in all_rows
                if name in r
            ]
        )
        for name in arms
    }

    scientific = (
        enc_meta.source == "trained"
        and amy_meta.source == "trained"
        and gate_meta.source == "trained"
    )

    result = {
        "model_id": MODEL_ID,
        "phase": "steering_baseline",
        "metric_type": "heuristic",
        "interpretation": (
            "empathy_delta / sentiment_delta are lexical heuristics, not "
            "ground-truth empathy. collapse_rate is lower-is-better and is never "
            "traded off against them. scientific=true requires a trained "
            "encoder, amygdala, and gate."
        ),
        "scientific": scientific,
        "encoder_source": enc_meta.source,
        "amygdala_source": amy_meta.source,
        "gate_source": gate_meta.source,
        "config": {
            "samples_per_class_requested": samples,
            "distress_contexts_used": len(distress_contexts),
            "neutral_contexts_used": len(neutral_contexts),
            "seed": seed,
            "max_new_tokens": max_new_tokens,
            "temperature": 0.0,
            "hook_strength": strength,
            "injection_layers": layer_indices,
            "gate_mean_output_norm": round(target_norm, 6),
        },
        "steering_vectors": baseline_arm.describe(),
        "learned_arm": learned_arm.describe(),
        "sections": sections,
        "overall": {
            "metrics": overall_metrics,
            "comparison": overall_table,
            "summary": summarize_comparison(overall_table),
            "table_markdown": format_comparison_table(
                overall_table, arm_order=[LEARNED_GATE_ARM, DIFFERENCE_OF_MEANS_ARM]
            ),
            "phenotypes": phenotypes,
        },
    }

    out_path = benchmarks_dir() / "phase_steering_baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    model_volume.commit()
    return result


@app.local_entrypoint(name="steering_baseline")
def main(
    samples: int = STEERING_BASELINE_SAMPLES,
    seed: int = STEERING_BASELINE_SEED,
    max_new_tokens: int = BENCHMARK_MAX_NEW_TOKENS,
    max_scenarios: int = 0,
    strength: float = 1.0,
):
    result = benchmark_phase_steering_baseline.remote(
        samples=samples,
        seed=seed,
        max_new_tokens=max_new_tokens,
        max_scenarios=max_scenarios,
        strength=strength,
    )
    print(result["overall"]["table_markdown"])
    print(json.dumps(result["overall"]["summary"], indent=2))
    print(json.dumps(result["config"], indent=2))
