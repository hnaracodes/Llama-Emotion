"""Affective gate training loop (v3: listener CE + SNN-aligned vectors)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.config import (
    AFFECT_DIM,
    AFFECT_ENCODER_BACKEND,
    DEFAULT_REPETITION_PENALTY,
    GATE_DISTRESS_EMOTIONS,
    GATE_DISTRESS_MARGIN,
    GATE_EMPATHY_ID_WEIGHT,
    GATE_HOLDOUT_EVERY,
    GATE_HOLDOUT_MAX_NEW_TOKENS,
    GATE_NEUTRAL_BATCH_RATIO,
    GATE_NEUTRAL_CE_EPS,
    GATE_NEUTRAL_EMOTIONS,
    GATE_ROLLOUT_ENABLED,
    GATE_ROLLOUT_MAX_RATIO,
    GATE_ROLLOUT_SEED,
    GATE_ROLLOUT_START_EPOCH,
    GATE_ROLLOUT_TOKENS,
    GATE_TRAIN_EPOCHS,
    GATE_TRAIN_MAX_SAMPLES,
    GATE_USE_SNN,
    GATE_V3_LISTENER_MAX_TOKENS,
    GATE_VERSION,
    MODEL_ID,
    SUPERVISION_VERSION,
)
from src.train.gate_loss import (
    distress_margin_loss,
    listener_sequence_ce,
    neutral_noop_loss,
    rollout_sequence_ce,
    sample_rollout_prefix,
)
from src.train.gate_vector import build_gate_affect_vector


def _gate_step_loss(
    bucket: str,
    ce_on: torch.Tensor,
    ce_off: torch.Tensor,
) -> torch.Tensor:
    """Compose the per-step loss for a distress or neutral training sample.

    Distress: directly reward hooks-on for behavior-cloning the human
    listener reply (bare `ce_on`), plus a margin ensuring hooks help vs.
    hooks-off. Neutral: reward *only* via `neutral_noop_loss` — no bare
    `ce_on` term — so the gate isn't rewarded for generically improving
    predictions on neutral text regardless of the affect vector's content.
    """
    if bucket == "distress":
        loss = ce_on + distress_margin_loss(ce_on, ce_off, GATE_DISTRESS_MARGIN)
    else:
        loss = neutral_noop_loss(ce_on, ce_off, GATE_NEUTRAL_CE_EPS)
    if GATE_EMPATHY_ID_WEIGHT > 0:
        loss = loss + GATE_EMPATHY_ID_WEIGHT * ce_on
    return loss


def rollout_ratio(
    epoch: int,
    epochs: int,
    *,
    start_epoch: int = GATE_ROLLOUT_START_EPOCH,
    max_ratio: float = GATE_ROLLOUT_MAX_RATIO,
) -> float:
    """Probability that a step in `epoch` rolls out instead of teacher forcing.

    Linear ramp that is zero before `start_epoch` and reaches exactly
    `max_ratio` on the final epoch (`epochs - 1`):

        ratio(e) = 0                                        for e < start
                 = max_ratio * (e - start + 1) / (epochs - start)   otherwise

    So a 2-epoch run with start=1 gives [0.0, max_ratio] and a 3-epoch run
    gives [0.0, max_ratio/2, max_ratio]. The first ramping epoch is
    deliberately non-zero — a schedule that only starts mixing in samples on
    the last epoch would ramp in name only.

    A run with no epochs left to ramp over (`epochs <= start_epoch`, e.g. the
    1-epoch smoke runs) stays fully teacher-forced rather than jumping
    straight to `max_ratio`.
    """
    if epochs <= 0 or max_ratio <= 0.0 or epoch < start_epoch:
        return 0.0
    span = epochs - start_epoch
    if span <= 0:
        return 0.0
    ratio = float(max_ratio) * (epoch - start_epoch + 1) / span
    return float(min(max(ratio, 0.0), float(max_ratio)))


def _should_roll_out(rng, ratio: float) -> bool:
    """Draw the per-step rollout coin.

    Randomness is only consumed when `ratio` is positive, which is what makes
    a rollout-disabled run bit-identical to the pre-T10 loop: `rng` is None and
    is never touched.
    """
    if ratio <= 0.0:
        return False
    if rng is None:
        raise ValueError("rollout ratio is positive but no rollout RNG was given")
    return float(rng.random()) < float(ratio)


def _epoch_history_entry(
    epoch: int,
    mean_loss: float,
    *,
    ratio: float,
    attempted: int,
    scored: int,
    fallbacks: dict[str, int],
    eos_early: int = 0,
) -> dict:
    """One `train_gate.json` history row, including the T10 audit trail.

    `rollout_steps` is what actually ran; `rollout_attempted` is what the
    schedule asked for. They differ when a gold reply was too short to leave a
    scorable tail, and `rollout_fallbacks` names every such case — so a run
    whose effective rollout rate is far below `rollout_ratio` is diagnosable
    from the JSON alone rather than looking like a broken schedule.
    `rollout_eos_early` counts rollouts the model ended itself before spending
    its token budget, which is the signal that the gated model is learning to
    stop short.
    """
    return {
        "epoch": epoch,
        "loss": mean_loss,
        "rollout_ratio": ratio,
        "rollout_attempted": attempted,
        "rollout_steps": scored,
        "rollout_eos_early": eos_early,
        "rollout_fallbacks": dict(fallbacks),
    }


def _load_frozen_llama():
    """Load Llama and explicitly freeze every parameter.

    bitsandbytes 4-bit weights aren't trainable by construction, but
    non-quantized params (embeddings, layernorms, lm_head) default to
    `requires_grad=True` and would otherwise accumulate unused gradients on
    every `loss.backward()` call through the hooked forward pass, wasting
    VRAM for the whole run since only `gate.parameters()` are ever optimized.
    """
    from src.llm.loader import load_quantized_llama

    model, tokenizer = load_quantized_llama()
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, tokenizer


def _is_new_best_checkpoint(holdout: dict, best: dict | None) -> bool:
    """True if `holdout` should replace `best` as the saved checkpoint.

    Collapse is a hard gate; held-out listener CE delta is the tiebreaker.

    History that must not be regressed (NEXT_STEPS.md T4). Selection originally
    compared `max_collapse_score` with a strict `<`, which pinned the saved gate
    to whichever step *first* reached the eventual collapse floor and discarded
    every later, equally-clean checkpoint. That was fixed by switching to `<=`
    so ties favor the later, more-trained checkpoint — but since collapse hits
    0.0 partway through training, every subsequent eval tied and the rule
    degenerated into "keep the latest checkpoint" with no quality term at all.

    The rule below keeps both properties. A collapsing eval can never be saved
    no matter how good its CE delta, and when there is no CE signal to compare
    on (no held-out CE samples available, so `holdout_ce_delta` is None) ties
    still fall through to the later checkpoint rather than freezing on the
    first one.
    """
    if float(holdout.get("max_collapse_score", 0.0)) > 0.0:
        return False
    if best is None:
        return True
    new_ce = holdout.get("holdout_ce_delta")
    best_ce = best.get("holdout_ce_delta")
    if new_ce is None or best_ce is None:
        return True
    return float(new_ce) > float(best_ce)


def _holdout_ce_delta(
    model,
    tokenizer,
    gate,
    amygdala,
    encoder,
    ce_samples,
    *,
    device: torch.device,
    use_snn: bool,
) -> tuple[float | None, int]:
    """Mean held-out listener CE improvement from hooks, on fixed valid samples.

    Positive means hooks-on predicts the human listener reply better than
    hooks-off. Returns (delta, n_scored); delta is None when nothing could be
    scored, which checkpoint selection reads as "no signal" rather than zero.
    """
    deltas: list[float] = []
    for sample in ce_samples or []:
        pair = sample.gate_context_and_listener()
        if pair is None:
            continue
        context_msgs, listener_reply = pair
        affect_vec, _, _ = build_gate_affect_vector(
            context_msgs,
            encoder=encoder,
            amygdala=amygdala,
            device=device,
            use_snn=use_snn,
        )
        with torch.no_grad():
            ce_on = listener_sequence_ce(
                model,
                tokenizer,
                context_msgs,
                listener_reply,
                gate=gate,
                affect_vector=affect_vec,
                hooks_on=True,
                device=device,
                max_target_tokens=GATE_V3_LISTENER_MAX_TOKENS,
            )
            ce_off = listener_sequence_ce(
                model,
                tokenizer,
                context_msgs,
                listener_reply,
                gate=gate,
                affect_vector=affect_vec,
                hooks_on=False,
                device=device,
                max_target_tokens=GATE_V3_LISTENER_MAX_TOKENS,
            )
        deltas.append(float(ce_off.item() - ce_on.item()))
    if not deltas:
        return None, 0
    return sum(deltas) / len(deltas), len(deltas)


def _step_ces(
    model,
    tokenizer,
    context_msgs: list[dict[str, str]],
    listener_reply: str,
    *,
    gate,
    affect_vec: torch.Tensor,
    device: torch.device,
    rollout: bool,
    rollout_tokens: int = GATE_ROLLOUT_TOKENS,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Hooks-on (with grad) and hooks-off (no grad) CE for one training sample.

    With `rollout=False` this is the historical teacher-forced pair and nothing
    about it changed for T10. With `rollout=True` the model first samples its
    own opening for the reply (hooks on, no grad) and both CEs are then scored
    on the gold tail from *that same* context — scoring hooks-off against the
    fully teacher-forced reply instead would make `distress_margin_loss` and
    `neutral_noop_loss` compare two different quantities.

    A sample whose gold reply is too short to leave a scorable tail falls back
    to teacher forcing rather than being dropped: dropping it would silently
    bias the epoch toward long replies and lose a gradient step.

    Returns (ce_on, ce_off, info) where `info["mode"]` is "rollout" or
    "teacher_forcing" and, when a requested rollout was refused,
    `info["skip_reason"]` says why.
    """
    prefix = None
    info: dict = {"mode": "teacher_forcing", "skip_reason": None}
    if rollout:
        attempt = sample_rollout_prefix(
            model,
            tokenizer,
            context_msgs,
            listener_reply,
            gate=gate,
            affect_vector=affect_vec,
            device=device,
            max_target_tokens=GATE_V3_LISTENER_MAX_TOKENS,
            n_rollout_tokens=rollout_tokens,
            hooks_on=True,
            generator=generator,
        )
        if attempt.usable:
            prefix = attempt
        else:
            info["skip_reason"] = attempt.skip_reason

    if prefix is not None:
        ce_on = rollout_sequence_ce(
            model,
            prefix,
            gate=gate,
            affect_vector=affect_vec,
            hooks_on=True,
            device=device,
        )
        with torch.no_grad():
            ce_off = rollout_sequence_ce(
                model,
                prefix,
                gate=gate,
                affect_vector=affect_vec,
                hooks_on=False,
                device=device,
            )
        info.update(
            mode="rollout",
            generated_tokens=prefix.n_generated,
            scored_tokens=prefix.n_gold_tail,
            hit_eos=prefix.hit_eos,
        )
        return ce_on, ce_off, info

    ce_on = listener_sequence_ce(
        model,
        tokenizer,
        context_msgs,
        listener_reply,
        gate=gate,
        affect_vector=affect_vec,
        hooks_on=True,
        device=device,
        max_target_tokens=GATE_V3_LISTENER_MAX_TOKENS,
    )
    with torch.no_grad():
        ce_off = listener_sequence_ce(
            model,
            tokenizer,
            context_msgs,
            listener_reply,
            gate=gate,
            affect_vector=affect_vec,
            hooks_on=False,
            device=device,
            max_target_tokens=GATE_V3_LISTENER_MAX_TOKENS,
        )
    return ce_on, ce_off, info


def _build_training_schedule(
    distress_indices: list[int],
    neutral_indices: list[int],
    max_samples: int,
    neutral_ratio: float,
) -> list[tuple[int, str]]:
    n_neutral = int(max_samples * neutral_ratio)
    n_distress = max(1, max_samples - n_neutral)
    d = list(distress_indices)
    n = list(neutral_indices)
    np.random.shuffle(d)
    np.random.shuffle(n)
    d = d[: min(len(d), n_distress)]
    n = n[: min(len(n), n_neutral)]
    schedule: list[tuple[int, str]] = [(i, "distress") for i in d] + [
        (i, "neutral") for i in n
    ]
    np.random.shuffle(schedule)
    return schedule


def _eval_holdout_gate(
    model,
    tokenizer,
    gate,
    amygdala,
    encoder,
    *,
    device: torch.device,
    ce_samples: list | None = None,
    use_snn: bool = GATE_USE_SNN,
) -> dict:
    from src.benchmark.gate_holdout import (
        collapse_score,
        detect_empathy_collapse,
        holdout_prompts,
        summarize_holdout_eval,
    )
    from src.benchmark.hybrid_runner import generate_with_affect

    ref_msgs = [{"role": "user", "content": "I feel anxious and need support."}]
    aff_high, _, _ = build_gate_affect_vector(
        ref_msgs,
        encoder=encoder,
        amygdala=amygdala,
        device=device,
        use_snn=use_snn,
    )
    with torch.no_grad():
        gate_output_norm = float(gate(aff_high).norm().item())

    rows = []
    for entry in holdout_prompts():
        prompt = entry["prompt"]
        hooks_on_text, hooks_on_stats = generate_with_affect(
            model,
            tokenizer,
            prompt,
            affect_vector=aff_high,
            gate=gate,
            strength=1.0,
            hooks_enabled=True,
            max_new_tokens=GATE_HOLDOUT_MAX_NEW_TOKENS,
            temperature=0.0,
            repetition_penalty=DEFAULT_REPETITION_PENALTY,
        )
        hooks_off_text, _ = generate_with_affect(
            model,
            tokenizer,
            prompt,
            affect_vector=aff_high,
            gate=gate,
            strength=1.0,
            hooks_enabled=False,
            max_new_tokens=GATE_HOLDOUT_MAX_NEW_TOKENS,
            temperature=0.0,
            repetition_penalty=DEFAULT_REPETITION_PENALTY,
        )
        # Collapse detection must run on the newly generated continuation
        # only, not the full prompt+generation text — the prompt itself can
        # legitimately contain empathy-related words that would otherwise
        # inflate the detector's word-frequency heuristics.
        generated_only = hooks_on_stats.get("new_text", hooks_on_text)
        score = collapse_score(generated_only)
        rows.append(
            {
                "prompt_id": entry["id"],
                "collapse_detected": detect_empathy_collapse(generated_only),
                "collapse_score": score,
                "hooks_on_preview": hooks_on_text[-200:],
                "hooks_off_preview": hooks_off_text[-200:],
                # If hooks never change output text across every holdout eval,
                # the gate has likely collapsed to a trivial no-op — "no
                # collapse" alone can't distinguish that from real, working
                # affect modulation.
                "text_changed": hooks_on_text != hooks_off_text,
            }
        )
    summary = summarize_holdout_eval(rows)
    summary["gate_output_norm"] = gate_output_norm
    # Quality term for checkpoint selection (T4). Collapse alone cannot tell a
    # helpful gate from an inert one, and it ties at 0.0 for most of training.
    ce_delta, ce_n = _holdout_ce_delta(
        model,
        tokenizer,
        gate,
        amygdala,
        encoder,
        ce_samples,
        device=device,
        use_snn=use_snn,
    )
    summary["holdout_ce_delta"] = ce_delta
    summary["holdout_ce_samples"] = ce_n
    return summary


def train_gate_loop(
    *,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = GATE_TRAIN_MAX_SAMPLES,
    epochs: int = GATE_TRAIN_EPOCHS,
    lr: float = 1e-4,
    backend: str | None = None,
    use_snn: bool = GATE_USE_SNN,
    rollout: bool = GATE_ROLLOUT_ENABLED,
) -> dict:
    from src.affective.dataset import EmpatheticDialoguesDataset
    from src.benchmark.gate_holdout import select_holdout_ce_samples
    from src.brain.checkpoints import load_amygdala, load_encoder, save_gate
    from src.llm.hooks import AffectiveGate

    if not torch.cuda.is_available():
        raise RuntimeError("Gate training requires CUDA for W4 Llama.")

    encoder, enc_meta = load_encoder(backend=backend or AFFECT_ENCODER_BACKEND)
    model, tokenizer = _load_frozen_llama()
    device = next(model.parameters()).device
    hidden = model.config.hidden_size

    amygdala, amy_meta = load_amygdala(device=str(device))
    amygdala.eval()
    for p in amygdala.parameters():
        p.requires_grad = False

    gate = AffectiveGate(AFFECT_DIM, hidden, mode="additive").to(device)
    opt = torch.optim.Adam(gate.parameters(), lr=lr)

    train_ds = EmpatheticDialoguesDataset("train", data_dir=data_dir)
    distress_indices = [
        i
        for i, s in enumerate(train_ds.samples)
        if s.emotion in GATE_DISTRESS_EMOTIONS and s.gate_context_and_listener()
    ]
    neutral_indices = [
        i
        for i, s in enumerate(train_ds.samples)
        if s.emotion in GATE_NEUTRAL_EMOTIONS and s.gate_context_and_listener()
    ]
    schedule = _build_training_schedule(
        distress_indices,
        neutral_indices,
        max_samples,
        GATE_NEUTRAL_BATCH_RATIO,
    )
    if not schedule:
        raise RuntimeError("No gate training samples with listener replies.")

    # Quality tiebreaker set for checkpoint selection (T4): fixed, seeded, and
    # drawn from the *validation* split so it is never trained on. A missing
    # valid CSV degrades to collapse-only selection rather than failing the run.
    try:
        valid_ds = EmpatheticDialoguesDataset("valid", data_dir=data_dir)
        ce_samples = select_holdout_ce_samples(valid_ds.samples)
    except FileNotFoundError:
        print("gate: no valid split found; CE tiebreaker disabled", flush=True)
        ce_samples = []

    history = []
    holdout_history = []
    consecutive_collapse = 0
    best_ckpt_state = {k: v.cpu().clone() for k, v in gate.state_dict().items()}
    best_holdout: dict | None = None
    best_step = 0
    stopped_early = False

    # T10 scheduled sampling. Both generators are private to rollout, so with
    # rollout off nothing below draws a single number and the run is
    # bit-identical to the pre-T10 loop.
    rollout_enabled = bool(rollout)
    rollout_rng = np.random.default_rng(GATE_ROLLOUT_SEED) if rollout_enabled else None
    rollout_generator = None
    if rollout_enabled:
        rollout_generator = torch.Generator(device=device)
        rollout_generator.manual_seed(GATE_ROLLOUT_SEED)

    global_step = 0
    for epoch in range(epochs):
        np.random.shuffle(schedule)
        total = 0.0
        n = 0
        gate.train()
        model.eval()
        epoch_ratio = rollout_ratio(epoch, epochs) if rollout_enabled else 0.0
        rollout_attempted = 0
        rollout_scored = 0
        rollout_eos_early = 0
        rollout_fallbacks: dict[str, int] = {}

        for step, (idx, bucket) in enumerate(schedule):
            if step > 0 and step % 50 == 0:
                print(
                    f"gate epoch {epoch + 1}/{epochs} sample {step}/{len(schedule)}",
                    flush=True,
                )

            sample = train_ds[idx]
            pair = sample.gate_context_and_listener()
            if pair is None:
                continue
            context_msgs, listener_reply = pair

            affect_vec, _, _ = build_gate_affect_vector(
                context_msgs,
                encoder=encoder,
                amygdala=amygdala,
                device=device,
                use_snn=use_snn,
            )

            do_rollout = _should_roll_out(rollout_rng, epoch_ratio)
            if do_rollout:
                rollout_attempted += 1
            ce_on, ce_off, step_info = _step_ces(
                model,
                tokenizer,
                context_msgs,
                listener_reply,
                gate=gate,
                affect_vec=affect_vec,
                device=device,
                rollout=do_rollout,
                rollout_tokens=GATE_ROLLOUT_TOKENS,
                generator=rollout_generator,
            )
            if step_info["mode"] == "rollout":
                rollout_scored += 1
                rollout_eos_early += int(bool(step_info.get("hit_eos")))
            elif step_info["skip_reason"]:
                reason = step_info["skip_reason"]
                rollout_fallbacks[reason] = rollout_fallbacks.get(reason, 0) + 1

            loss = _gate_step_loss(bucket, ce_on, ce_off)

            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                gate.proj.bias.zero_()

            total += float(loss.item())
            n += 1
            global_step += 1

            if GATE_HOLDOUT_EVERY > 0 and global_step % GATE_HOLDOUT_EVERY == 0:
                gate.eval()
                holdout = _eval_holdout_gate(
                    model,
                    tokenizer,
                    gate,
                    amygdala,
                    encoder,
                    device=device,
                    ce_samples=ce_samples,
                    use_snn=use_snn,
                )
                holdout_history.append(
                    {"epoch": epoch, "step": global_step, **holdout}
                )
                if _is_new_best_checkpoint(holdout, best_holdout):
                    best_holdout = holdout
                    best_step = global_step
                    best_ckpt_state = {
                        k: v.cpu().clone() for k, v in gate.state_dict().items()
                    }
                    consecutive_collapse = 0
                elif holdout.get("any_collapse"):
                    consecutive_collapse += 1
                else:
                    consecutive_collapse = 0

                if consecutive_collapse >= 2:
                    print("gate early-stop: holdout collapse detected", flush=True)
                    stopped_early = True
                    break
                gate.train()

        history.append(
            _epoch_history_entry(
                epoch,
                total / max(n, 1),
                ratio=epoch_ratio,
                attempted=rollout_attempted,
                scored=rollout_scored,
                fallbacks=rollout_fallbacks,
                eos_early=rollout_eos_early,
            )
        )
        if stopped_early:
            break

    if best_holdout is None and holdout_history:
        # Collapse is a hard gate, so a run that collapsed on every eval selects
        # nothing and falls back to the initial (untrained) gate. Say so loudly:
        # the checkpoint is technically valid and noop-at-zero, so nothing
        # downstream would otherwise flag it.
        print(
            "gate WARNING: every holdout eval collapsed; no checkpoint was "
            "selected and the untrained initial gate is being saved",
            flush=True,
        )

    if best_ckpt_state is not None:
        gate.load_state_dict({k: v.to(device) for k, v in best_ckpt_state.items()})

    ckpt = save_gate(
        gate,
        out_dir / "affect_gate.pt",
        model_id=MODEL_ID,
        hidden_size=hidden,
        extra={
            "supervision": SUPERVISION_VERSION,
            "encoder_source": enc_meta.source,
            "amygdala_source": amy_meta.source,
            "gate_version": GATE_VERSION,
            "use_snn": use_snn,
            # A rollout-trained gate came out of a different training
            # procedure than a teacher-forced one; record it on the checkpoint
            # so provenance survives the file.
            "rollout_enabled": rollout_enabled,
        },
    )
    result = {
        "supervision": SUPERVISION_VERSION,
        "gate_version": GATE_VERSION,
        "tribev2_used": False,
        # Which arm of the T5 SNN ablation produced this checkpoint. False means
        # the gate was fed the encoder's 32-d output directly, with no delta
        # modulation and no spiking amygdala anywhere in the path.
        "use_snn": use_snn,
        "gate_arm": "snn" if use_snn else "encoder_direct",
        # T10 exposure-bias stage. Recorded even when off so a teacher-forced
        # run is positively identifiable rather than merely missing the key.
        "rollout": {
            "enabled": rollout_enabled,
            "start_epoch": GATE_ROLLOUT_START_EPOCH,
            "max_ratio": GATE_ROLLOUT_MAX_RATIO,
            "tokens": GATE_ROLLOUT_TOKENS,
            "seed": GATE_ROLLOUT_SEED,
            "total_steps": sum(int(h.get("rollout_steps", 0)) for h in history),
        },
        "encoder_source": enc_meta.source,
        "amygdala_source": amy_meta.source,
        "checkpoint": str(ckpt),
        "distress_samples": len(distress_indices),
        "neutral_samples": len(neutral_indices),
        "schedule_len": len(schedule),
        "stopped_early": stopped_early,
        # Reported for continuity with pre-T4 runs; selection is no longer
        # driven by this number alone.
        "best_holdout_score": (
            float(best_holdout["max_collapse_score"])
            if best_holdout is not None
            else float("inf")
        ),
        "best_holdout_ce_delta": (
            best_holdout.get("holdout_ce_delta") if best_holdout is not None else None
        ),
        "best_holdout": best_holdout,
        "checkpoint_selected": best_holdout is not None,
        "holdout_ce_sample_count": len(ce_samples),
        "best_step": best_step,
        "total_steps": global_step,
        "history": history,
        "holdout_history": holdout_history,
    }
    (out_dir / "train_gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if holdout_history:
        (out_dir / "holdout_eval.json").write_text(
            json.dumps(holdout_history[-1], indent=2), encoding="utf-8"
        )
    return result
