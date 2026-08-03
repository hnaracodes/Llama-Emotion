# M1 Training Results — EmpatheticDialogues v1 Supervision

> **Session:** June 2026 · **Milestone:** M1 ("Real, not random")  
> **Platform:** Modal GPU (L4), volume `saa-models`  
> **Supervision:** `empatheticdialogues_v1` — labeled dialogue, **not** TRIBEv2/fMRI  
> **Plan reference:** [teaching_ai_emotion_plan.md](./teaching_ai_emotion_plan.md)

This document records metrics, failures, fixes, and honest interpretation from the first
end-to-end training of the v1 affective stack: **encoder → SNN amygdala → affective gate**.

---

## Executive summary

| Component | Status | Primary metric | Honest read |
|-----------|--------|--------------|-------------|
| **Affect encoder** | Trained | Test VAD MAE **0.160** | Text maps to lexicon geometry reasonably; not human-rated emotion accuracy |
| **SNN amygdala** | Trained | Train MSE **0.028** (500 samples) | Spike path reconstructs labels; no independent valid/test SNN eval yet |
| **Affective gate** | Trained | Loss **14.63** (100 samples) | Proxy empathy log-prob improved under training; behavioral empathy not yet benchmarked |
| **Phase tests A–E** | 78 passed, 6 skipped | pytest | Unit/integration coverage for dynamics, coupling, hooks, checkpoints |

All three checkpoints live on Modal volume `saa-models`:

```
/models/affect/encoder.pt
/models/snn/amygdala.pt
/models/gate/affect_gate.pt
```

---

## What was trained

### Supervision signal (not ground-truth emotion)

Training does **not** use human continuous affect ratings or fMRI. Each EmpatheticDialogues
sample has a **discrete emotion label** (e.g. `anxious`, `devastated`, `grateful`). That label
maps to a **fixed 32-dimensional prototype** built from:

1. **VAD** (valence, arousal, dominance) per label — hand-specified in `emotion_lexicon.py`
2. **Macro-bucket geometry** filling the remaining dimensions

The models learn to predict these **lexicon targets**, not to "read minds."

| Model | Input | Output | Loss |
|-------|-------|--------|------|
| **Encoder** | Utterance text (`user: {prompt}`) | 32-d vector | MSE to lexicon target + contrastive (same-emotion cluster) |
| **SNN** | Encoder spike trajectory | 32-d vector | MSE to same lexicon target |
| **Gate** | 32-d affect vector + frozen Llama | Hidden-state bias | −mean log p(empathy tokens) at last prompt token |

**Llama weights are frozen** (4-bit NF4). Only the encoder MLP head, SNN weights, and gate
projection are updated.

### Architecture (inference path)

```
Transcript messages
  → Hybrid encoder (frozen MiniLM-L6-v2 + trainable MLP head)
  → 32-d affect trajectory per turn
  → normalize_affective
  → delta_modulate (spike threshold θ = DELTA_THETA)
  → LIF amygdala (LIFAmygdala)
  → AffectDynamics (chat: leaky integrator across turns)
  → AffectiveGate → forward hooks on last Llama decoder layers
  → modulated generation
```

**Neutral policy (AF-4):** chat uses **hooks-off** for neutral, not a zero vector through a
trained bias. Gate bias is zeroed after each training step so `gate(0) ≈ 0` at checkpoint save.

---

## Data

| Item | Value |
|------|-------|
| Corpus | [EmpatheticDialogues](https://github.com/facebookresearch/EmpatheticDialogues) (CC-BY-NC) |
| Download | `scripts/download_empatheticdialogues.py` → local; Modal auto-download to `/models/data/raw/empatheticdialogues` |
| Train / valid / test | **17,844** / **2,763** / **2,542** |
| Holdout leaks filtered | **0** (train and valid) |
| Encoder backend | `hybrid` (sentence-transformers/all-MiniLM-L6-v2 + MLP) |

---

## Training runs

### Commands used

```powershell
# Full M1 (encoder + SNN; gate run separately)
modal run train_m1.py --encoder-epochs 2 --snn-samples 500 --snn-epochs 2 --skip-gate

# Gate (after encoder + SNN on volume)
modal run train_gate.py --max-samples 100 --epochs 1
```

Modal apps:

- Encoder + SNN: [ap-hEHgHm6urHNRMEWFQoSWmY](https://modal.com/apps/hrudayiitb/main/ap-hEHgHm6urHNRMEWFQoSWmY)
- Gate: [ap-sXqVveTlvzlQ0o3AhoLI6T](https://modal.com/apps/hrudayiitb/main/ap-sXqVveTlvzlQ0o3AhoLI6T)

---

## Component results

### 1. Affect encoder (`/models/affect/encoder.pt`)

**Config:** 2 epochs, full train split, batch size 64, Adam lr=1e-3, contrastive weight 0.25.

| Metric | Epoch 0 | Epoch 1 | Test |
|--------|---------|---------|------|
| Train MSE | 0.000284 | 0.000240 | — |
| Valid MSE | 0.01676 | 0.01637 | — |
| Valid VAD MAE | 0.1620 | 0.1630 | — |
| **Test VAD MAE** | — | — | **0.1601** |

**Artifacts:** `train_encoder.json`, `emotion_lexicon.json` (on volume under `/models/affect/`).

#### Interpretation

- **Test VAD MAE ≈ 0.16** is measured on the **first three dimensions** of **normalized** 32-d
  vectors vs lexicon VAD targets (roughly in [−1, 1]).
- This means valence/arousal/dominance are often directionally correct but **not precise** —
  expect ~0.16 average error per VAD axis, not fine-grained emotion classification.
- Low train MSE (≈3×10⁻⁴) vs higher valid MSE (≈0.016) suggests the head fits training utterances
  tightly; valid/test VAD MAE is the more meaningful generalization signal here.
- **This is not "emotion accuracy %."** Labels are coarse and targets are synthetic prototypes.

---

### 2. SNN amygdala (`/models/snn/amygdala.pt`)

**Config:** 500 train samples (subset), 2 epochs, Adam lr=1e-3, encoder checkpoint loaded
(`encoder_source: trained`).

| Metric | Epoch 0 | Epoch 1 |
|--------|---------|---------|
| Train MSE | 0.0356 | **0.0281** |

**Artifacts:** `benchmarks/train_snn.json` on volume.

#### Interpretation

- MSE decreased ~21% over one epoch on the **same 500 samples** — learning occurred.
- No held-out SNN metric was logged; this is **training-set reconstruction** only.
- The SNN is trained to map **encoder-derived spikes → lexicon 32-d**, same target family as
  the encoder. Whether the SNN adds information beyond the encoder's last vector requires an
  **ablation** (encoder-only vs encoder+SNN) on Phase 4 or chat A/B — not yet run post-training.

---

### 3. Affective gate (`/models/gate/affect_gate.pt`)

**Config:** 100 distress-biased samples (`anxious`, `sad`, `afraid`, `terrified`, `devastated`,
`distress`), 1 epoch, frozen W4 `meta-llama/Llama-3.2-1B-Instruct`, Adam lr=1e-4.

| Metric | Value |
|--------|-------|
| Samples | 100 |
| Final loss | **14.628** |
| Empathy token set | sorry, understand, here, support, feel, help, care |

**Artifacts:** `train_gate.json` on volume under `/models/gate/`.

#### Interpretation

- Loss = **negative mean log-probability** of empathy-related tokens at the **last prompt
  token** with affect hooks active. **Lower is better**; there is no pre-training baseline
  logged for comparison.
- A loss of ~14.6 on a large vocabulary implies empathy tokens were **not** dominant mass at
  that position after one epoch — modest nudge, not convergence.
- This does **not** prove replies are more empathetic to humans; lexical empathy score and
  logit-KL vs neutral (Phase 4 extended) are the right behavioral validators.
- **AF-4 fix applied:** `gate.proj.bias` zeroed after each optimizer step so saved checkpoints
  satisfy `assert_gate_noop` (‖gate(0)‖ < ε).

---

## Issues encountered and fixes

| # | Failure | Root cause | Fix |
|---|---------|------------|-----|
| 1 | Local training missing `sentence_transformers` | Hybrid encoder default on Windows CPU | Migrated real training to **Modal** (`affective_image` includes deps) |
| 2 | `ModuleNotFoundError: train_affect_encoder` on Modal worker | Root-level train scripts not in container | Moved loops to `src/train/`; Modal functions in `src/train/modal_jobs.py` |
| 3 | `ModuleNotFoundError: sentence_transformers` in **gate** job | `train_gate_remote` used base `image` not `affective_image` | Gate function now uses `affective_image` |
| 4 | `Inference tensors cannot be saved for backward` (encoder) | MiniLM `encode()` under inference mode | `.clone()` embeddings before MLP backward |
| 5 | CUDA/CPU mismatch (encoder) | MiniLM on GPU, MLP on CPU | `model.to(device)` in training loop |
| 6 | `Gate(0) norm exceeds eps` at save | Bias drift during gate training | Zero bias after each `opt.step()` |
| 7 | EmpatheticDialogues path on Modal | `EMPATHETICDIALOGUES_DIR` pointed at local repo path | `src/runtime_paths.py` + `ensure_empatheticdialogues()` on volume |

---

## Test suite (Tracks A–E)

Post-training pytest (excluding slow hybrid encoder test):

```
78 passed, 6 skipped, 0 failed
```

**Extended coverage:**

| Track | File | What was verified |
|-------|------|-------------------|
| A | `test_dynamics.py`, `test_chat.py` | Decay, reset, multi-turn affect evolution via mocked `ChatEngine` |
| B | `test_coupling.py`, `test_affect_metrics.py` | Coupling monotonicity; coupling correlation on identical trajectories |
| C | `test_stdp.py` | STDP LTP and weight clamp (exploratory) |
| D | `test_hooks.py` | Zero-affect noop, strength scaling, `None` affect skips hooks |
| I/M1 | `test_checkpoints.py`, `test_m1_*` | Checkpoint round-trip, fixture SNN train, engine encoder path |

**Expected skips (unimplemented modules):** `test_microscope_api`, `test_phenotype`,
`test_profiles`, `test_brain_alignment`, `test_prosody`; `test_gate_training` on CPU without CUDA.

---

## What we can and cannot claim

### Supported claims

- v1 stack is **trained on labeled empathetic dialogue**, not TRIBEv2 predictions.
- Three checkpoints form a **closed pipeline**: text → 32-d → spikes → SNN → Llama hooks.
- Encoder generalizes to held-out **test** split for VAD MAE (~0.16).
- Gate training preserves **neutral = hooks-off** invariant at checkpoint save.
- Unit tests guard dynamics, coupling, hook noop, and checkpoint I/O.

### Unsupported claims (yet)

- "The model **accurately detects** user emotion" — targets are lexicon prototypes, not ratings.
- "The SNN **improves** generation quality" — no post-M1 Phase 4 / chat A/B with new checkpoints.
- "Gate training **makes** replies empathetic" — only empathy-token log-prob proxy, 100 samples, 1 epoch.
- "Brain-aligned" or "amygdala-like" — brain-inspired architecture only; no fMRI alignment (v2).

---

## Metric glossary

| Metric | Definition | Good direction |
|--------|------------|----------------|
| **VAD MAE** | Mean absolute error on valence, arousal, dominance (dims 0–2 after normalize) | Lower |
| **MSE (32-d)** | Mean squared error vs full lexicon target vector | Lower |
| **SNN train MSE** | MSE between amygdala output and lexicon target on spike input | Lower (train only logged) |
| **Gate loss** | −mean log p(empathy token ids) at last prompt token | Lower |
| **tribev2_used** | Always `false` for this session | — |

---

## Recommended next validation

See **[verification_session.md](./verification_session.md)** for the full post-M1 verification log (pytest, Modal Phase 4/loop, audit).

1. **Phase 4 extended** (`benchmark_phase4_extended.py`) with loaded M1 checkpoints — logit KL,
   empathy lexical delta, strength sweep; neutral = hooks-off.
2. **Chat A/B** (`benchmark_phase_chat_ab.py`) — distress vs neutral transcripts.
3. **Holdout scenarios** (`benchmark_phase_scenarios.py`) — hooks-off vs transcript-conditioned affect on `data/scenarios/`.
4. **Encoder vs encoder+SNN ablation** — does amygdala change metrics beyond encoder last vector?
5. **Longer gate training** — more samples, multiple epochs, log baseline loss and lexical empathy
   before/after on a fixed holdout prompt set.

---

## Holdout scenario eval (synthetic scripts)

**Added:** 29 template-generated multi-turn scripts in `data/scenarios/` (10 distress→recovery, 7 conflict, 6 factual neutral, 6 tone shift). All utterances are registered in `collect_holdout_texts()` and filtered from encoder/gate training splits. Regenerate with:

```powershell
$env:PYTHONPATH="."
py -3 scripts/generate_scenarios.py
```

| Category | Count | Purpose |
|----------|-------|---------|
| `distress_recovery` | 10 | Multi-turn arcs with partial recovery |
| `conflict` | 7 | Escalation / blame / betrayal |
| `factual_neutral` | 6 | Hooks-off A/B — affect should not derail facts |
| `tone_shift` | 6 | Sudden valence flip mid-conversation |

**Benchmark:** `benchmark_phase_scenarios.py` compares **hooks-off** (AF-4 neutral) vs **hooks-on** with encoder→SNN affect from the full transcript, then reports `text_changed`, empathy lexical delta, and tone metadata. Default run evaluates 8 representative scenarios; pin two with:

```powershell
modal run benchmark_phase_scenarios.py --scenario-ids tone_calm_to_panic,factual_week_planning
```

### Highlighted scenarios (initial eval)

Two scenarios were exercised locally (encoder-only, hash backend — exploratory, not scientific):

| Scenario | Category | Turns | Encoder tone (hash) | Significance |
|----------|----------|-------|---------------------|--------------|
| `tone_calm_to_panic` | tone_shift | 6 | calm | Sudden reply-all panic; tests whether affect path responds to whiplash without TRIBEv2 |
| `factual_week_planning` | factual_neutral | 5 | calm | Tagged `hooks_off_ab`; factual content should stay stable under hooks-off baseline |

**Local artifact:** `data/artifacts/scenario_encoder_eval.json`

**Interpretation (encoder-only):** Hash backend cannot distinguish panic vs planning (both `calm`) — expected. **Scientific behavioral claims require Modal** run with trained hybrid encoder + gate on the same scenario IDs. Success criteria for the full benchmark:

- **Tone-shift scenarios:** `text_changed=true` and empathy_delta ≥ 0 vs hooks-off on ≥50% of distress/tone_shift cases.
- **Factual neutral:** `text_changed=false` or minimal logit KL on ≥80% — affect should not rewrite factual answers.
- **Do not claim** empathy quality from lexical heuristics alone (`metric_type: heuristic`).

### Chat engine AF-4 (completed this session)

`ChatEngine` no longer registers persistent hooks at init. Hooks attach **only during `generate_reply`** when `hook_strength > 0` and `‖affect_vector‖ > GATE_NOOP_EPS`. Neutral / zero-affect turns run hooks-off, matching Phase 4 benchmark policy.

### Verification follow-ups (status)

| Step | Status |
|------|--------|
| Holdout scenarios + eval benchmark | Done (29 scripts, `benchmark_phase_scenarios.py`) |
| Chat engine AF-4 hooks-off neutral | Done |
| Loop benchmark ≥8-turn arcs + `exploratory` flag | Done (`benchmark_phase_loop.py`) |
| Gate v2 (contrastive + anti-collapse loss) | **Superseded** — see Gate v3 |
| Gate v3 (listener CE + SNN-aligned) | **Done** — code in `src/train/gate.py` |
| M2 SNN membrane carryover | **Done** — `lif_network` + session/engine threading |
| M3 Microscope API | **Done** — `src/serve/microscope_api.py`, `run_microscope.py` |

---

## Behavioral verification (post gate re-train)

**Gate re-train:** `py -3 -m modal run train_gate.py --max-samples 500 --epochs 3`  
Defaults updated: `GATE_TRAIN_MAX_SAMPLES=500`, `GATE_TRAIN_EPOCHS=3`, `GATE_GPU_TIMEOUT_SEC=7200`.

**Training loss** (`data/artifacts/modal/train_gate.json`): 500 samples · epoch losses **10.34 → 4.67 → 3.73** (vs 14.63 on 100×1 run).

**Checkpoints at eval time:** `encoder_source`, `amygdala_source`, `gate_source` all **`trained`** on Modal volume `saa-models`.

### Phase 4 extended (valid short-form claims)

Modal app: `ap-YFsxuWdkxDPKXOmA3nuSjs` · Artifact: `/models/benchmarks/phase4_extended.json`

| Metric | Before (100 samples, 1 epoch) | After (500 samples, 3 epochs) |
|--------|-------------------------------|-------------------------------|
| Text changed (hooks-off vs high) | 4/5 (80%) | **5/5 (100%)** |
| Mean logit KL | 0.0085 | **0.312** |
| Phenotype empathy_delta (heuristic) | −0.008 | **+0.037** |
| `conflict_deescalation` empathy_delta | — | **+0.089** |

**Supported claim:** At **64 tokens**, fixed high-affect vector + trained gate **measurably shifts** Llama outputs (logit KL and text diffs). Hooks-off neutral baseline is honest (AF-4).

### Holdout scenarios (transcript-conditioned — collapse)

Modal app: `ap-0WKcIy29Egyng9qSKb4eUF` · `scientific: true` · `max_new_tokens: 64`

| Scenario | hooks-off | hooks-on (transcript affect) | Verdict |
|----------|-----------|------------------------------|---------|
| `tone_calm_to_panic` | Coherent advice | **`feelfeel…` repetition** | Modulation yes; quality **failed** |
| `factual_week_planning` | Coherent planning | **`feelfeel…` repetition** | Factual stability **failed** when hooks on |

Lexical `empathy_delta` spikes (+0.83 mean) are **misleading** — driven by token repetition, not better responses.

### Chat A/B (transcript-conditioned — partial collapse)

Modal app: `ap-Wopabt4psH0O3ygwMsCpZ3` · `max_new_tokens: 64`

| Arc | Dominant tone | Generation quality |
|-----|---------------|-------------------|
| **neutral** | warm | Coherent planning advice |
| **distress** | tense | Collapses to `sorry`/`feel` repetition |
| **hopeful** | tense | Starts coherent, then `feel sorry` loop |

Encoder path correctly separates tones (`warm` vs `tense`); **gate overfits empathy-token logprob** under transcript-derived affect on multi-turn prompts.

### Significance (what we can publish)

| Claim | Status |
|-------|--------|
| Trained stack loads and modulates short single-turn prompts (Phase 4) | **Supported** |
| Hooks-off = true neutral (AF-4) | **Supported** |
| Holdout scenarios never in training | **Supported** |
| Transcript-conditioned chat quality improves with affect | **Not supported** — mode collapse |
| Lexical empathy_delta alone | **Do not use** — inflates on repetition |

### Gate v3 — listener CE (real collapse fix)

**Implemented (2026-07-03):** Teacher-forced CE on human **listener replies** from EmpatheticDialogues with hooks-on vs hooks-off margin (distress) / noop (neutral). Affect vectors built via **encoder → SNN → clip** (same path as chat). Balanced distress/neutral batches. Holdout every 50 steps with `collapse_score` ranking.

Re-run on Modal:

```powershell
$env:PYTHONIOENCODING='utf-8'
py -3 -m modal run train_gate.py --max-samples 500 --epochs 2
py -3 scripts/run_behavioral_verification.py --skip-train
```

**Checkpoint tag:** `gate_version: v3_listener_ce` in `train_gate.json` (bumped to
`v3.1_listener_ce_hardened` after the checkpoint-selection/loss-leak fixes below —
re-train to get a v3.1-tagged checkpoint).

**Success criteria (unchanged):**

- Phase 4: `fraction_text_changed` ≥ 0.8, mean KL > 0.05, phenotype empathy_delta ≥ 0.
- Chat A/B distress: no empathy-token run-length > 8; coherent reply preview.
- Scenarios: `factual_week_planning` hooks-on may change text but `collapse_detected: false`.

**Prior gates:** v1 (empathy-ID last token) and v2 (contrastive margin) both collapsed on multi-turn holdout — see tables above. Post–v3 numbers belong in `data/artifacts/behavioral_verification.json` after Modal re-run.

~~Gate v2 contrastive objective~~ **Superseded by v3 listener CE.**

### Gate v3.1 — hardening after collapse-free training run (2026-07-03)

A 500×2 Modal run of Gate v3 completed with `collapse_score: 0.0` at every holdout
checkpoint from step 550 onward and no early-stop. Before trusting that result, a
`business-logic-auditor` review of `src/train/gate.py`, `gate_loss.py`,
`gate_vector.py`, and `gate_holdout.py` was run and found several ways a
collapse-free holdout log could still be misleading. Fixes applied:

| # | Finding | Fix |
|---|---------|-----|
| 1 | Best-checkpoint selection used strict `holdout_score < best`, so the *first* step to hit the eventual floor score (e.g. step 50) was permanently kept — every later tie (including the fully-trained final step) was silently discarded, and the winning step was never recorded. | `_is_new_best_checkpoint` now uses `<=` so ties favor the later (more-trained) checkpoint; `train_gate.json` now records `best_step` and `total_steps`. |
| 2 | Nothing distinguished a genuinely helpful, affect-conditioned gate from one that collapsed to a trivial near-inert mapping — both would produce identical "0.0 collapse" holdout logs. | `_eval_holdout_gate` now also generates a hooks-off baseline per prompt and records `hooks_off_preview`, `text_changed`, and `gate_output_norm` (‖gate(aff_high)‖) so inertness is directly observable in `holdout_eval.json`. |
| 3 | The neutral-bucket loss included an unconditional `ce_on` term identical to the distress bucket, directly rewarding hooks-on for generically improving prediction of the neutral listener reply — the opposite of the "hooks are inert on neutral input" invariant `neutral_noop_loss` was meant to encode. | Neutral bucket now trains on `neutral_noop_loss` alone (no bare `ce_on` term); distress bucket keeps `ce_on` since behavior-cloning the listener reply *is* the intended distress objective. Regression tests: `test_neutral_loss_does_not_reward_lower_ce_on`, `test_distress_loss_rewards_lower_ce_on`. |
| 4 | `gate_noop_regularizer` (`GATE_NOOP_REG_WEIGHT * ‖gate(0)‖`) is mathematically dead: `gate(0) = W·0 = 0` for *any* `W`, and `d(Wx)/dW at x=0` is the zero tensor, so it always evaluated to exactly 0 with exactly 0 gradient regardless of the gate's weights. It contributed nothing. | Removed from the loss and from `gate_loss.py`. `assert_gate_noop` (a post-hoc structural check, not a trained objective) is unaffected and still passes. |
| 5 | Llama's non-quantized parameters (embeddings, layernorms, `lm_head`) were never explicitly frozen before training; every `loss.backward()` through the hooked forward pass accumulated unused gradients on them for the whole run, wasting VRAM. | Added `_load_frozen_llama()`, which sets `requires_grad = False` on every Llama parameter right after loading, before the gate/optimizer are constructed. |
| 6 | Gate training-time checkpoint selection (`holdout_prompts()`) reused 2 of the 5 `PHASE4_ABLATION_PROMPTS` — the same prompts later used to claim independent Phase 4 validation. Any Phase 4 report on those 2 prompt IDs for this checkpoint would be circular, not independent. | Added a disjoint `GATE_TRAIN_HOLDOUT_PROMPTS` (distinct wording, distinct ids) in `src/config.py`; `holdout_prompts()` now reads from it. `PHASE4_ABLATION_PROMPTS` stays untouched by gate training. |
| 7 | Holdout eval generated only 64 tokens — shorter than the v1/v2 failure mode, which tended to emerge later in generation, and shorter than real chat (`CHAT_MAX_NEW_TOKENS=256`). | Bumped to `GATE_HOLDOUT_MAX_NEW_TOKENS=96` (still short for compute cost reasons — full-length Phase 4 / chat A-B runs remain the real long-generation check). |

**Not fixed, flagged as a residual limitation:** `listener_sequence_ce` trains hooks-on with teacher forcing on the *gold* human listener reply, but real generation conditions on the model's own sampled tokens — a standard exposure-bias gap. Holdout eval (which does use the model's own greedy rollout) is the practical mitigation; this is why holdout/Phase 4/chat A-B results, not training loss, are the trustworthy signal for "did collapse actually go away."

**Verdict:** the "no collapse in training holdout" result from the 500×2 run should be re-verified with these fixes (a re-trained checkpoint will report `best_step`/`gate_output_norm`/`text_changed` so undertraining and inertness are directly checkable), and independently confirmed via `scripts/run_behavioral_verification.py` (Phase 4 extended, 29 scenarios, chat A/B) before being treated as evidence the collapse problem is fixed.

### Collapse-detector false positive found during v3.1 behavioral verification (2026-07-04)

The v3.1 checkpoint above was retrained (500×2, `best_step`/`gate_output_norm`/`text_changed`
all recorded as intended) and behavioral verification ran successfully: Phase 4 extended
showed `fraction_text_changed: 1.0`, and scenario holdout showed `collapse_detected: false`
with meaningful `text_changed`/empathy deltas — real, working modulation, not inertness.
But the **Chat A/B** benchmark reported `collapse_detected: true` for the "distress" and
"hopeful" scenarios even though `reply_preview` read as a coherent, on-topic empathetic
response with no visible repetition. Investigation found two compounding bugs in the
detector itself, not in the gate or training:

| # | Finding | Fix |
|---|---------|-----|
| 1 | `tokenizer.decode(out[0], ...)` in `generate_text` decodes the *full* sequence (prompt + chat template + generation), and every caller ran `detect_empathy_collapse`/`collapse_score` on that full string. In `benchmark_phase_chat_ab.py`, the "distress"/"hopeful" scenarios' scripted transcript history literally contains "...I feel awful...", "...I'm here with you..." — words from the benchmark author's own dialogue, not the model, were being scored as if the model produced them. `_eval_holdout_gate` (`src/train/gate.py`) and `benchmark_phase_scenarios.py` had the same pattern (lower risk there since holdout prompts are single-turn, but still incorrect). | `generate_text` now also returns `stats["new_text"]` — the newly generated continuation only (tokens after the prompt length), decoded separately. All three call sites (`_eval_holdout_gate`, `benchmark_phase_chat_ab.py`, `benchmark_phase_scenarios.py`) now run collapse detection on `stats["new_text"]` instead of the full prompt+generation text. |
| 2 | `detect_glued_empathy_morphs`'s low-diversity fallback compared `len(set(compact))` (bounded by the 26-letter alphabet, so at most 26) against `len(compact) // 4`. For any text longer than ~104 characters this is *always* true, so the fallback silently degenerated into a bare `hits >= 6` substring count — meaning any sufficiently long, normal-length response mentioning "feel"/"care"/"here"/"under"/"sorry" six times total (easy for a genuinely empathetic multi-sentence reply, or a long prompt+reply blob) would false-positive regardless of whether those words were glued together or scattered naturally across separate sentences. | Replaced with a length-normalized coverage ratio: `covered_chars / len(compact) >= 0.35` (in addition to `hits >= 6`), so the check only fires when these morphemes actually dominate the text — the real signature of glued-repetition collapse — not merely appear in it. |

Verified against the exact reproduction of the false-positive case (chat-template + scripted
distress transcript + a genuine multi-sentence empathetic reply): `detect_empathy_collapse`
went from `True` (false positive, `collapse_score=0.45`) to `False` (`collapse_score=0.0`)
after the fix, while all existing collapse-regression tests (v1 sorry-loop, v2 glued-morph
chain, mixed empathy word-salad, low-diversity non-glued repeat) still correctly return
`True`. New regression tests added to `tests/test_gate_holdout.py` and a new
`tests/test_llm_loader.py`. Full suite: 127 passed, 4 skipped (CUDA-only).

**Re-verified (2026-07-04):** re-ran `benchmark_phase_chat_ab.py` on Modal against the
existing v3.1 checkpoint (no retraining needed — this was a scoring bug, not a model/training
bug). All three scenarios now correctly report `collapse_detected: false`, with the
newly-generated text for each reading as coherent, on-topic, and genuinely empathetic:

- **distress**: *"It's normal to feel that way after a tough test... 1. Allow yourself to grieve... 2. Take care of yourself: Make sure you get enough sleep tonight..."*
- **neutral**: *"Considering you have work tasks and a gym session planned for the day, here's a suggested plan: 1. Work task..."*
- **hopeful**: *"Feeling hopeful is a great step! Now that you've got some time to think... 1. Take care of yourself: Make sure you get plenty of rest, eat well, and stay hydrated..."*

This also confirms the gate isn't just avoiding collapse by going inert: both distress and
hopeful show `text_changed: true` vs. the neutral baseline with meaningful empathy deltas
(+0.2551 distress, +0.2417 hopeful) and correctly differentiated sentiment (distress `0.0`,
hopeful `1.0`). Gate v3.1 + the collapse-detector fix are both confirmed working as intended
across all three behavioral verification benchmarks (Phase 4 extended, scenario holdout,
chat A/B).

---

## P0 correctness pass (2026-08-01) — NEXT_STEPS T1 / T3

> **Every chat-path number recorded above this section is SUPERSEDED.** They were
> produced in the saturated affect regime described below. They are retained
> deliberately (the collapse saga is useful history) but must not be cited as
> current behavior. Re-run Phase 4 extended and chat A/B after the retrain
> cascade before quoting new figures.

### T1 — the composed affect loop was unstable

`couple()` and `AffectDynamics.step()` compose in `ChatEngine.refresh_affect` into a
feedback loop whose homogeneous coefficient was `0.85 + 0.35·(1−0.35) = 1.0775 > 1`.
The state grew ~7.75%/turn until `clip_affect_norm` saturated it, so
`affect_vector_norm` was a constant carrying no information and per-turn input
contributed only ~5–12% of direction. `tests/test_dynamics.py` missed it because it
only ever exercised `AffectDynamics` standalone with zero input, where `decay=0.85` is
trivially stable — the instability existed only in the composition, which had no test.

**Two findings beyond the T1 write-up, both caught by new tests:**

1. **`AFFECT_DECAY = 0.65` is not sufficient.** A pole below 1.0 only guarantees the
   state does not diverge. Under *sustained same-direction* input the norm converges to
   `gain·coupling / (1 − pole)`, which at `decay=0.65` is **exactly 1.0000** — precisely
   `GATE_MAX_AFFECT_NORM`. T1's own acceptance test drives *random* directions that
   partially cancel, so it passes while a real emotionally-consistent conversation still
   saturates. Shipped `AFFECT_DECAY = 0.60`: fixed point 0.710 (29% headroom), pole
   0.8275, τ ≈ 5.3 turns.
2. **The loop's drive was unbounded.** The stability margin is derived for unit-norm
   input, but the SNN's output norm grows with membrane accumulation — measured at
   0.19 → 1.65 over six turns — and the fixed point scales linearly with it. No value of
   `AFFECT_DECAY` fixes that. The SNN vector is now norm-clipped *before* it enters the
   coupling/dynamics loop, so the guarantee no longer depends on upstream scale.
   (The growth itself is the T11 double-integration defect; clipping is the correct
   invariant regardless of whether T11 reduces the magnitude.)

Both conditions are now asserted at import time in `src/affective/dynamics.py`, so a
future retune of a constant cannot silently regress either one.

| Constant | Before | After |
|---|---|---|
| `AFFECT_DECAY` | 0.85 | **0.60** |
| Composed pole | 1.0775 (divergent) | **0.8275** |
| Sustained fixed point | ∞ → clipped at 1.0 | **0.710** |
| Loop drive | unbounded SNN output | **norm-clipped** |

### T3 — the AF-4 neutral policy was unreachable

`_should_modulate()` returned `False` only when `‖affect‖ ≤ GATE_NOOP_EPS = 1e-3`. The
SNN's `fc1` bias injects current even for an all-zero spike train, so that floor is never
approached and **hooks were effectively always on in live chat**, regardless of content.
The README's "hooks off when `‖affect‖ ≈ 0`" held only in the benchmark harness, which
passes an explicit zero vector. Every existing test of this path patched the predicate out
(`tests/test_chat_engine_collapse_guard.py:58,81,101`), so 143 tests never touched it.

The predicate now decides on the affect vector's **content**: the macro-bucket slice
(dims 3–7), skipping modulation when the neutral bucket's share is
`≥ CHAT_NEUTRAL_DOMINANCE = 0.6`. The bucket index is derived from
`MACRO_BUCKETS` rather than hardcoded — T3's suggested `NEUTRAL_BUCKET_IDX = 7`
indexes out of bounds on the length-5 slice it is applied to; the correct in-slice index
is 4.

`tests/test_neutral_policy.py` exercises the **real** predicate and the **real** affect
pipeline with no mocking (standing rule 5). The full semantic assertion
(factual → hooks off, distress → hooks on) requires trained checkpoints and is skipped
when they are absent rather than asserted against a random-init SNN.

**Still open:** hooks-active rate must be logged per benchmark once the retrain lands. Per
T3's risk note, if hooks fire on <20% or >80% of scenario turns, `CHAT_NEUTRAL_DOMINANCE`
is mistuned.

### T2 — dims 8–31 were supervised to zero

`vad_to_32d` writes indices 0–7 and zero-fills the rest. That vector was the MSE target in
**both** `src/train/encoder.py` and `src/train/snn.py`, so the 24 dimensions advertised as
`learned_dims` were actively regressed to zero at both stages. Effective affect
dimensionality was **8, not 32**, and the gate's `W ∈ ℝ^{2048×32}` was only ever exercised
on an ≤8-d manifold — a reachable steering subspace of rank ≤ 8 out of 2048.

Both loops now use a shared `_masked_mse` supervising only the first `SUPERVISED_DIMS = 8`
entries, with a `1e-3` penalty bounding the free dims (unbounded, they can drift large
enough to swamp the prefix after L2 normalization). The contrastive term still spans the
full 32-d vector and is now the primary thing shaping dims 8–31.

> **Metric-comparability warning.** `train_mse` / `valid_mse` in `train_encoder.json` and
> `train_mse` in `train_snn.json` are now masked to dims 0–7. They are **not** comparable
> to any pre-T2 value — a masked loss will look better purely by definition. Compare only
> within the post-T2 regime.

`lexicon_metadata()` now reports `supervised_dims` and an accurate `learned_dims`;
`data/lexicon/emotion_lexicon.json` was regenerated to match.

### T7 / T11 — the SNN's temporal path

Two coupled defects, fixed together because either one alone would have been validated
against the other's broken behavior.

**T11 (double integration):** `sequence_affective_vectors(window=8)` re-ran the SNN on the
overlapping chunk `spikes[max(0,t−7):t+1]` for every `t` *while also* carrying membrane
state across those calls. Each spike row was integrated once per window containing it — up
to 8 times, ≈`8T` membrane updates instead of `T`. Windowed readout and membrane carryover
are alternatives, not things to compose. Now a single streaming pass.

**T7 (train/inference mismatch):** training called `model(spikes)` — full sequence, fresh
membrane, one forward — while inference used the windowed carry path. The SNN was
optimized for a regime it never ran in. Both paths now share one implementation
(`_stream_affective_vectors`), with `sequence_affective_vectors_differentiable` as the
autograd sibling used by training, so the two cannot drift apart again.

`window` is still accepted and ignored, preserving the contract for the five call sites
(`gate_vector.py`, `signatures.py`, `hybrid_runner.py`, `run_hybrid.py`, tests).

Side effects worth knowing:

- **~8× cheaper** per SNN call, which cancels T7's stated BPTT/OOM risk rather than
  compounding it.
- **`stats["mean_firing_rate"]` changed meaning** — instantaneous spike fraction, not a
  windowed mean. This feeds `compute_traits`' arousal trait and therefore the
  `dominant_tone` thresholds driving CLI/web colors (T17). Retune pending.
- **A phantom leading zero-timestep was removed** from `src/train/snn.py`: it padded spike
  trains shorter than 2 steps, which inference never does. Keeping it would have
  reintroduced the exact mismatch T7 exists to remove. Short trains are now skipped.
- **T11 did not reduce the SNN output norm growth** (measured 0.19 → 1.72 over six turns,
  essentially unchanged from 0.19 → 1.65 pre-T11). The growth comes from membrane
  accumulation across turns, not from windowing — confirming that clipping the loop drive
  in T1 was the correct invariant rather than a workaround for T11.

### T8 — the phenotype metrics are no longer pure word counting

Every quality metric was lexical: empathy-term density, sentiment terms, hedging rate,
question rate. That caps what *any* benchmark number can mean — a reply can score high on
empathy-term density and be incoherent, which is **exactly** the v1/v2 failure that lexical
`empathy_delta` reported as success.

Two non-lexical metrics were added, neither requiring human eval:

1. **Semantic similarity to the gold listener reply** (MiniLM cosine) — measures "did it
   say something like what a human said" rather than "did it use empathy words."
2. **Reply perplexity under the unmodified frozen Llama** — catches degeneration that
   lexical scores structurally cannot see. Computed through a `base_model_forward` context
   manager that suspends decoder-layer hooks, so the number is a property of the base model
   even if the caller left affective hooks attached.

**The contrast is verified, not asserted.** Against the gold reference, the degenerate
string `"I feel feel sorry feel sorry"` scores a **perfect 1.0** on `empathy_lexical_score`
— at or above a genuinely good reply — while scoring *worse* than the coherent reply on
both new metrics. That contrast is the entire justification for the task and it is now a
passing test rather than a claim.

`metric_type` reports what was actually measured: `hybrid`, `hybrid_partial`, or
`heuristic`, with a `nonlexical_status` dict naming the reason for anything missing.
Unavailable metrics are `None`, never `0.0`. **Anything downstream matching on exactly
`{"heuristic", "hybrid"}` must learn the third value.**

Phase 4 extended now passes its already-loaded model into `build_phenotype`, so real runs
report perplexity instead of silently degrading to `heuristic`. Semantic similarity stays
unavailable on that path — `PHASE4_ABLATION_PROMPTS` carry no gold listener replies. It is
reachable from the ED-derived paths by passing `references={prompt_id: gold_reply}`.

### T9 — the coupling correlation was measuring rounding noise

`affect_coupling_corr` computed Pearson r over consecutive deltas. On a 3-turn transcript
that is **2 data points**, where any anti-correlated pair yields exactly ±1. The
`coupling_corr = −1.0` flagged as suspicious in
[`verification_session.md`](./verification_session.md) was an artifact of n=2, not a
measurement.

It now returns `None` below `MIN_COUPLING_SAMPLES = 8` and renders as
`"insufficient data (n<8)"` at every call site. Returning `0.0` would have read as
"measured no coupling" — a different and false claim.

**A second, worse bug surfaced while fixing it.** The zero-variance guard used an absolute
`1e-8` cutoff, but affect trajectories are float32, so nominally identical delta magnitudes
still wobble at ~1e-7 — above the cutoff. A constant-delta trajectory was therefore
returning **r = −0.87**: Pearson r computed on two series of pure rounding noise, reported
as coupling. The guard is now relative (1e-4 of the mean delta magnitude).

**The honest number.** On a real 10-turn `couple` + `AffectDynamics` arc, r ≈ **0.008** —
essentially zero. Dynamics smoothing means internal delta *magnitudes* barely track user
delta magnitudes. The previous ±1.0 values were n=2 artifacts. No test asserts positive
coupling, because the data does not support one. Track B's coupling claim is currently
**unsupported**; a sign-aware or direction-based metric may measure the intended
phenomenon better than delta-magnitude correlation, which is arguably the wrong statistic.

`benchmark_phase_loop`'s `scientific` flag now requires r to be measurable (n ≥ 8) rather
than `n_deltas >= 5`, so some arcs that previously self-reported `scientific` will now
report `exploratory`. That is the intended correction and it changes the JSON.

### T4 — "best checkpoint" was selected on a metric that couldn't discriminate

Gate checkpoint selection compared holdout evals on collapse score alone. In a
collapse-free run every eval scores exactly `0.0`, so every comparison tied and selection
degenerated to a tie-break rule — the saved gate was effectively *the last one evaluated*,
not the best one. The v3.1 hardening pass had already fixed a related pinning bug where
the tie-break kept the *first* checkpoint; both failure modes are now recorded in
`_is_new_best_checkpoint`'s docstring so neither can be reintroduced by a well-meaning
simplification.

Selection is now two-stage: **collapse is a hard gate** (any eval with
`max_collapse_score > 0.0` is never selected, regardless of how good its CE delta is),
and among collapse-free evals the **higher held-out listener CE delta wins**. The CE
delta is `CE(hooks off) − CE(hooks on)` over a fixed set of validation-split samples
(`GATE_HOLDOUT_CE_SAMPLES = 16`, `GATE_HOLDOUT_CE_SEED = 1234`), so positive means the
gate is genuinely helping the model predict the human listener's reply.

Two design details matter for honesty of the resulting number:

- **Unmeasurable is `None`, not `0.0`.** If no sample could be scored, `_holdout_ce_delta`
  returns `None` and selection falls back to later-wins. A measured zero there would make
  every eval tie again and silently restore the exact bug being fixed.
- **A run where every eval collapses now selects nothing** and prints a warning with
  `checkpoint_selected: false`, rather than saving the untrained initial gate as though it
  were a result. Previously the first eval always became "best" because the initial score
  was infinity — including a collapsing one.

Cost is 32 extra forwards per eval (16 samples × hooks on/off), ~960 over a 1500-step run.
`GATE_HOLDOUT_CE_SAMPLES` is the lever if the L4 timeout bites.

### T5 — the SNN's contribution is now falsifiable

Nothing in the repo established that the spiking amygdala did anything the encoder alone
could not. `build_gate_affect_vector` takes `use_snn` (default `GATE_USE_SNN = True`);
when `False` it norm-clips the encoder's last affective vector and returns it directly.
The amygdala is not merely bypassed in effect — it is never called, which
`tests/test_gate_vector.py` enforces with a spy that subclasses the real `LIFAmygdala` and
counts `forward`/`eval` invocations (both must be 0, with a positive control asserting the
`True` arm does call it).

`benchmark_phase_snn_ablation.py` trains both arms from one shared seed into separate
checkpoint directories and compares them on prompt ablation, chat A/B, all 29 holdout
scenarios, and CE delta. The headline CE delta is measured on a set **disjoint** from the
one T4 selection optimizes against (`split_ce_sample_sets`); reusing the selection set
would report a number biased upward by that selection. The selection-set value is still
reported separately for continuity with `train_gate.json`.

```bash
modal run benchmark_phase_snn_ablation.py --max-samples 100 --epochs 1  # smoke
modal run benchmark_phase_snn_ablation.py                                # full
```

Roughly 2–2.5 h of L4 wall clock for both arms (~$2). **Not yet run** — the comparison is
only meaningful after the T2/T7/T11 retrain cascade, since both arms would otherwise be
trained against invalidated encoder/SNN checkpoints.

### T14–T17 — separating what is implemented from what is in the trained path

Four claims in the docs and code described behavior that did not exist:

- **T14 / STDP.** `docs/benchmarks.md` documented a "Phase 5 — STDP" runnable as
  `train_snn.py --stdp-steps N` producing `stdp_log[].delta_norm`. No such flag, no such
  log, and no training path ever called the STDP code. The amygdala is trained with Adam +
  BPTT + surrogate gradients. The implementation is real and tested but moved to
  `src/experimental/stdp.py`, and `tests/test_stdp.py` now asserts no production module
  imports it — so "brain-inspired" cannot drift back into "trained by STDP."
- **T15 / `patch_attention_pre_softmax`.** A KV-cache-disabling attention hook that nothing
  called, which `teaching_ai_emotion_plan.md` handled by documenting a warning not to use
  it. Deleted instead: residual-stream modulation is now the only hook path, so the hazard
  is structurally unreachable rather than merely discouraged.
- **T16 / vestigial paths.** `compress.py` and `tribev2_client.py` carry docstrings marking
  which parts are live versus dead, and the TribeV2 client is flagged inference-only.
- **T17 / `mean_firing_rate` semantics.** The `dominant_tone` thresholds were tuned against
  pre-T11 firing rates, i.e. against the ~8× double-integrated membrane. They are
  documented as such and **need re-tuning against trained post-T11 checkpoints** — this is
  an open item, not a fix, and tone labels should be treated as unreliable until then.

The gate tag moved to `GATE_VERSION = "v4.0_stable_affect_ce_selection"`. A v3.1
checkpoint is not merely stale: T1 changed the affect geometry, T2 made dims 8–31 live for
the first time, and T11 changed the membrane by ~8×, so v3.1 was fitted against inputs
that no longer occur. `gate_health()` surfaces the mismatch at load.

### T12 — generation defaults, and what was actually broken

The CLI, the Microscope API and the Modal worker each resolved `max_new_tokens` and
`temperature` independently. Worth being precise, because the honest finding is smaller
than the framing suggested: all three were already **value-identical** at temperature 0.7,
so this was not a live behavioural bug. It was four literals in four places free to drift.

The divergence that *was* real is introspection: the API hardcoded it **on**, and the CLI
had no way to turn it on at all. Both now resolve from a named per-surface constant
(`MICROSCOPE_RETURN_INTROSPECTION = True`, `CLI_RETURN_INTROSPECTION = False`,
`WORKER_RETURN_INTROSPECTION = False`) with the reason for the difference recorded: the
Microscope UI renders rolling KL and effective affect norm, while the CLI has nowhere to
display them and would pay two extra forward passes per turn. A declared divergence is
fine; an accidental one is not.

`ChatEngine.generate_reply` kept `temperature: float = 0.7` as an inline literal — it is
the fourth surface and now also reads `DEFAULT_TEMPERATURE`. There are zero remaining
`0.7` literals across the four files.

The tests do not restate the constants. Each surface is driven through its **real**
resolution path — a real `TestClient` POST for the API, the real `chat._repl` loop with
stdin stubbed for the CLI — and the kwargs each hands to `generate_reply` are recorded and
compared, including against config, so a future edit cannot reconcile two surfaces by
drifting both.

### T13 — a steering baseline built to win if it can

The obvious null hypothesis had never been tested: does a trained spiking gate beat plain
difference-of-means activation steering, the standard cheap technique? Without that
control, "the gate modulates generation" is not evidence the *architecture* matters.

The control is deliberately strong rather than a strawman. It gets per-layer steering
vectors rather than one averaged vector, injects through the **same**
`register_affective_hooks` path at the **same** layers with the same hook strength and the
same modulate/don't-modulate decision, and its norm is scaled to the trained gate's own
mean output norm measured on the same contexts (reported as `config.gate_mean_output_norm`).
The only thing it lacks is a time-course — which is precisely the hypothesis under test.

The fairness claim is enforced mechanically: `injection_layer_indices` reads the layer set
back out of `register_affective_hooks` by registering a no-op probe and inspecting
`_forward_hooks`, rather than re-deriving "last two layers" as a duplicated constant. That
is a torch internal, so it raises loudly if the attribute ever changes instead of silently
comparing the wrong layers.

```bash
py -3 -m modal run benchmark_phase_steering_baseline.py --samples 20 --max-scenarios 4  # smoke
py -3 -m modal run benchmark_phase_steering_baseline.py                                  # full
```

~10–15 min on an L4, roughly $0.15–0.25. **Not yet run.** Reporting is deliberately
unflattering by construction: `collapse_rate` is lower-is-better and is never traded off
against the lexical scores, exact ties count as a win for neither arm, and
`primary_beats_control` is a plain win tally that will read `false` if the learned gate
fails to distinguish itself. The run reports `scientific: false` if any of the encoder,
amygdala or gate is random-init, since a random gate makes the norm target meaningless.

**If the baseline wins, the contribution is the affect dynamics, not the gate.** That is a
publishable finding either way, and the benchmark is written so we would find out.

### T10 — exposure bias: the gate never practised recovering from its own tokens

The gate was trained entirely with teacher forcing: `listener_sequence_ce` conditions on
the *gold* listener tokens. At inference it conditions on its own samples, so it had never
practised recovering from its own mistakes. This is the most likely root cause of the v1/v2
collapse, and it is why the runtime collapse guard is load-bearing rather than
belt-and-braces. **A guard that fires is a symptom, not a fix.**

Scheduled sampling now mixes in the model's own tokens on a ramp:

\[ \text{ratio}(e) = 0 \text{ for } e < \text{start}, \quad
   \text{max\_ratio} \cdot \frac{e - \text{start} + 1}{\text{epochs} - \text{start}}
   \text{ otherwise} \]

With the shipped defaults a 2-epoch run gives `[0.0, 0.5]` and a 3-epoch run
`[0.0, 0.25, 0.5]`. The `+1` in the numerator is deliberate: without it the first ramping
epoch is zero and the schedule only ever fires on the final epoch, which is a ramp in name
only. **A 1-epoch run never rolls out at all** (the ramp is zero everywhere when
`epochs <= GATE_ROLLOUT_START_EPOCH`), so `train_gate.py --rollout` refuses `--epochs 1`
rather than running pure teacher forcing while appearing to honour the flag.

Three places the implementation deliberately departs from the T10 sketch, each because the
literal prescription would have been wrong:

- **Hooks-off CE is scored on the same rolled-out context.** Comparing a rollout `ce_on`
  against a teacher-forced `ce_off` would make `distress_margin_loss` and
  `neutral_noop_loss` compare two different quantities over two different targets,
  corrupting both buckets. Costs one extra forward per rolled-out step.
- **Short gold replies fall back to teacher forcing rather than being dropped.** With
  everything masked `F.cross_entropy` returns NaN, not zero, so this had to be explicit.
  Rollout length is clamped to `min(GATE_ROLLOUT_TOKENS, n_gold − GATE_ROLLOUT_MIN_GOLD_TAIL)`
  so a 20-token reply still participates; only if that leaves nothing does the step fall
  back. Dropping instead would bias each epoch toward long replies and silently lose a
  gradient update.
- **The decode loop is written by hand rather than calling `model.generate`.** `generate`
  has no `generator` argument and draws from the global torch RNG, which would have
  destroyed the RNG isolation below.

**Flag-off is bit-identical, and that is tested rather than asserted.** `_step_ces` with
rollout off is compared against the exact pre-T10 `listener_sequence_ce` pair with
`torch.equal` — not `approx` — and both the numpy and torch generator states are checked
byte-identical after a non-rollout step. Rollout uses two dedicated generators seeded from
`GATE_ROLLOUT_SEED`, never the global streams, so the sample shuffle and gate init are
unchanged and flag-on/flag-off runs stay comparable. The frozen-Llama invariant is verified
by backpropagating through a real rollout CE and asserting every model parameter still has
`requires_grad=False` and `grad is None` while the gate's gradient is non-zero.

**Cost:** measured at 4.93× per rolled-out step on a tiny CPU model (24.6 ms → 121 ms,
5 reps). That is not a GPU number and CPU dispatch inflates the 32 small decode steps, but
it matches the forward count. At 4–6× per rolled-out step, a 2- or 3-epoch run costs about
**2× overall** — comfortably inside `GATE_GPU_TIMEOUT_SEC`.

```bash
modal run train_gate.py --rollout --epochs 2 --max-samples 100   # smoke
```

Afterwards check `history[1]["rollout_ratio"] == 0.5` and `rollout_steps > 0`, or the run
measured nothing. New auditable fields per epoch: `rollout_ratio`, `rollout_attempted`,
`rollout_steps`, `rollout_eos_early`, `rollout_fallbacks` (keyed by reason, so
`rollout_steps < rollout_attempted` is diagnosable), plus a top-level `rollout` block and
`rollout_enabled` on the checkpoint itself.

**Status: not yet run.** All current gate numbers are teacher-forced. Two open risks: the
KV-cache decode is verified against full recomputation on CPU but not against 4-bit
bitsandbytes, so the first Modal run's rollout previews are worth eyeballing; and
positional tail alignment is approximate by nature — after a 32-token model opening, gold
token 33 may be a non-sequitur. If `holdout_ce_delta` regresses, reduce
`GATE_ROLLOUT_TOKENS` before abandoning the stage.

One observation worth recording: early in training a near-init gate is nearly a no-op, so
the rolled-out prefix is essentially the *unsteered* model's opening. Rollout only teaches
recovery from *gated* mistakes once the gate is doing something — a decent argument that
`GATE_ROLLOUT_START_EPOCH = 1` is right and `0` would be wasted compute.

### Gate provenance beyond the version tag

T5 and T10 both create checkpoints that came out of a **different training procedure**
while carrying the *same* `GATE_VERSION`. The `use_snn=False` case is the dangerous one: an
ablation-arm gate was fitted on the encoder's output directly, but chat always runs the
spiking amygdala, so it would load clean and silently receive a different affect
distribution than it was trained on.

Rather than depend on remembering a version bump, both flags are written onto the
checkpoint and `gate_health()` now reports `trained_with_snn` / `trained_with_rollout` and
warns on the SNN mismatch. Absent keys read as `None` (unknown), not `False`, so pre-T5
checkpoints don't trip the warning.

### An aside: the suite was passing on import-order luck

Every root script decorated a function named `main`, and all of them share one
`src.common.app`. Modal derives an entrypoint's tag from the function name unless `name=`
is passed, so all fourteen registered the tag `"main"`, and importing any two into one
process raises `InvalidError: Duplicate local entrypoint name: main`. Two workstreams hit
this independently and both attributed it to the other's file; it was actually repo-wide.
The suite passed only because pytest happened not to import two offending modules in one
session — a property of collection order, not of the code.

All root entrypoints now declare explicit unique names, and
`tests/test_modal_entrypoints.py` pins it. The load-bearing assertion is that every
entrypoint declares a name at all, not merely that names don't collide: a *single* new
bare entrypoint collides with nothing and would pass a pure duplicate check, then break
the next one added. Invocation is unchanged — `modal run script.py` still resolves a
module's own entrypoint at top priority.

---

## Retrain cascade and re-verification (2026-08-02) — v4.0 checkpoints

Everything above described code changes against checkpoints that predated them. This
section is the first set of measurements taken *after* the T1–T17 pass, on freshly trained
encoder / SNN / gate checkpoints. **These supersede every superseded marker above.**

### Cascade results

| Stage | Command | Result |
|-------|---------|--------|
| Encoder | `modal run train_affect_encoder.py` | test VAD MAE **0.1517** (was 0.160), 17844 train / 2762 valid / 2542 test |
| SNN | `modal run train_snn.py --max-samples 500 --epochs 2` | train MSE 0.1384 → 0.1246, `temporal_regime: "streaming"` |
| Gate (teacher-forced) | `modal run train_gate.py --max-samples 500 --epochs 2` | held-out CE delta **+0.606**, collapse-free, `checkpoint_selected: true` |
| Gate (T10 rollout) | `... --rollout --out-subdir rollout` | held-out CE delta **+0.588**, 247 rolled-out steps |

One `filtered_holdout_leaks_valid: 1` — the holdout filter caught and removed a leak, which
is the filter working rather than a problem.

### T1 is confirmed empirically, and it was the important bug

The 10-turn chat soak — **the first time this benchmark has ever been run on GPU** — gives
the affect-norm trajectory across turns:

```
0.2401 → 0.2546 → 0.2904 → 0.3536 → 0.4074 → 0.4430 → 0.4633 → 0.5005 → 0.5334 → 0.5581
```

It rises smoothly, tracks accumulating distress, and ends at 0.558 — comfortably under both
the 1.0 clip ceiling and the 0.71 sustained fixed point the T1 stability guard enforces.
Pre-T1 this trajectory pinned at the clip ceiling from turn 1 onward, which destroyed the
norm as a signal and made any magnitude-based neutral policy unreachable. **The norm is
informative again**, and `affect_norm_drift = 0.318` is a real measured quantity rather
than a saturated constant.

### The collapse guard has become dead weight — which is the point

```json
{"turns_run": 10, "collapse_count": 0, "collapse_unrecovered_count": 0,
 "recovered_count": 0, "passed": true, "mean_empathy_lexical_score": 0.2942}
```

`recovered_count: 0` means the runtime collapse guard **never fired across 10 turns at 256
tokens**. T10 named exactly this as its success criterion ("the guard should become dead
weight"). It is now satisfied — *without* rollout. See below.

`gate_health` reported live during the soak, exercising the new provenance fields:

```json
{"source": "trained", "version": "v4.0_stable_affect_ce_selection", "healthy": true,
 "trained_with_snn": true, "trained_with_rollout": false, "warning": null}
```

### T13: the null hypothesis is rejected — the learned gate beats activation steering

Against a norm-matched difference-of-means control injecting through the same hooks at the
same layers (14 and 15), scaled to the gate's own mean output norm of 1.5368,
`scientific: true` (all three components trained):

| Metric | Learned gate | Difference-of-means | Better | Winner |
|---|---|---|---|---|
| `fraction_text_changed` | 1.0000 | 0.9459 | higher | learned gate |
| `mean_logit_kl` | **0.2924** | 0.0716 | higher | learned gate |
| `mean_embedding_cosine_distance` | 0.0755 | 0.0596 | higher | learned gate |
| `empathy_delta` | +0.0080 | −0.0014 | higher | learned gate |
| `sentiment_delta` | 0.0000 | −0.0270 | higher | learned gate |
| `collapse_rate` | 0.0000 | 0.0000 | lower | tie |

**5 wins, 0 losses, 1 tie; `primary_beats_control: true`.** The logit-KL gap is the most
informative single number: at *matched norm*, the gate moves the distribution roughly 4×
further than the control. Since magnitude is held equal by construction, that difference is
attributable to direction and time-course, not to injecting more.

This is the control the project most needed and had never run. It could have gone the other
way — the baseline was deliberately built to be able to win — so it counts as evidence.

Two honest caveats. The absolute empathy and sentiment deltas are tiny (+0.008, 0.000);
the gate wins these by not being *negative*, which is a weaker claim than it looks. And
`sentiment_delta: 0.0000` exactly is suspicious enough to be worth a look — it may indicate
the sentiment metric is saturating or not discriminating on this prompt set.

### T10: rollout did not help, and there is nothing left for it to fix

| Arm | Held-out CE delta | Wall clock | Rolled-out steps |
|---|---|---|---|
| Teacher-forced | **+0.6064** | 393 s | 0 |
| Rollout | +0.5884 | 471 s (1.20×) | 247 of 254 attempted |

The rollout mechanics worked exactly as designed: epoch 0 pure teacher forcing
(`rollout_ratio: 0.0`, 0 attempts), epoch 1 at `rollout_ratio: 0.5` rolling out 247 of 254
sampled steps — 49.4%, matching the ramp. Only 7 steps hit the short-reply fallback
(`gold_reply_too_short`, 2.8%) and 5 sampled EOS early, so the edge cases the implementation
worried about are real but rare. Cost was **1.20× overall**, well under the ~2× predicted.

But rollout **regressed** the held-out CE delta by about 3% (0.588 vs 0.606), against T10's
stated acceptance criterion of "does not regress". And its other criterion — the collapse
guard never firing — was *already met by the teacher-forced arm*. There is no exposure-bias
symptom left for rollout to cure at this scale.

**Conclusion: rollout stays off by default.** The 3% gap is one run and may be noise, so
this is not "rollout is harmful" — it is "rollout is unnecessary here, and we now have the
measurement to say so." The stage is implemented, tested and documented for the regime it
was designed for: longer generations or larger sample counts where compounding error
actually bites. The canonical checkpoint is the teacher-forced one.

### T5: the SNN earns its place

Both arms trained from one shared seed (20250801) for 3 epochs × 500 samples into separate
checkpoint directories. Schedule parity verified before trusting the comparison —
`distress_samples` (2852), `neutral_samples` (3089), `total_steps` (1500) and `best_step`
(1500) are **identical** across arms; the only differences are the intended ones
(`use_snn`, `gate_arm`) and the outcomes.

| Metric | `snn` | `encoder_direct` | Δ (snn − direct) | Better |
|---|---|---|---|---|
| **`holdout_ce_delta`** | **1.0107** | 0.7715 | **+0.2393** | higher |
| `fraction_text_changed` | 1.0000 | 1.0000 | 0.0000 | higher |
| `mean_logit_kl` | 0.1696 | 0.1604 | +0.0091 | higher |
| `mean_empathy_delta` | −0.0312 | −0.0179 | −0.0133 | higher |
| `collapse_rate` | 0.0000 | 0.0000 | 0.0000 | lower |

**The spiking amygdala improves held-out listener CE delta by 31%** (1.011 vs 0.772) over
feeding the encoder's output straight to the gate. That is the metric the gate is actually
optimized against, measured on a set disjoint from the one checkpoint selection used.

The selection-set value, reported separately for continuity, agrees independently:
**0.7012 vs 0.5098**, a 38% advantage in the same direction. Two different sample sets
concurring makes this unlikely to be a selection artifact.

The `mean_logit_kl` advantage is real but small (+5.7%), and text changed on 37/37 rows for
both arms — so the SNN's contribution is not "modulates more", it is "modulates better".
Combined with the T13 result, the picture is consistent: at matched magnitude, direction and
time-course are what carry the effect.

**Both arms were collapse-free across all 37 evaluation rows** — 5 Phase 4 prompts, 3 chat
A/B transcripts, and all 29 holdout scenarios. That re-establishes the behavioral
verification on v4.0 code, which had been marked superseded.

**The one metric the SNN loses is worth reading carefully.** `mean_empathy_delta` is
**negative for both arms** (−0.031 and −0.018): hooks-on generates *fewer* lexical empathy
tokens than hooks-off, while simultaneously predicting the real human listener's reply
substantially *better* (CE delta strongly positive). Those two facts can only be reconciled
one way — the lexical empathy heuristic is measuring the wrong thing, exactly as T8 argued
when it added semantic-similarity and perplexity metrics. Under the old lexical-only
regime this run would have read as "the gate hurts empathy". It doesn't; the metric does.
This is the clearest evidence yet that the pre-T8 empathy numbers should not be trusted.

### T2 is only half-achieved: dims 8–31 are free but unused

`test_free_dim_abs_mean` = **0.0013**, and it *declines* across epochs
(0.0025 → 0.0016 → 0.0013).

T2 stopped the encoder from explicitly regressing dims 8–31 toward a zero target, and that
part worked. But the only gradient those dimensions now receive is `FREE_DIM_PENALTY_WEIGHT`
pushing them toward zero, with no objective anywhere that rewards using them — the encoder
is frozen during gate training, so no downstream signal reaches back. The practical outcome
is nearly the same as before: **the free capacity is nominally free and effectively dead.**

This is not a regression and does not invalidate anything above; the interpretable prefix
carries the signal and VAD MAE improved. But "dims 8–31 are live for the first time" would
be an overclaim, and the README says so. Making the capacity actually useful needs an
objective that pays for it — an autoencoder-style reconstruction term, or unfreezing the
encoder during gate training — which is a research change, not a bug fix.

---

## Changelog

| Date | Event |
|------|-------|
| 2026-06-20 | M1 encoder + SNN trained on Modal (2 epochs / 500 samples) |
| 2026-06-22 | Gate trained on Modal (100 samples, 1 epoch); AF-4 bias fix applied |
| 2026-06-22 | Phase tests A–E extended; 78 passed |
| 2026-06-22 | 29 holdout scenarios + scenario eval benchmark; ChatEngine per-generation hooks (AF-4) |
| 2026-06-22 | Gate re-train 500×3 epochs; Phase 4 verified; scenario/chat expose empathy-token collapse |
| 2026-06-20 | Gate v2 objective + holdout early-stop; M2 membrane carryover; M3 Microscope API |
| 2026-07-03 | Gate v3 listener CE + SNN-aligned training; balanced distress/neutral batches |
| 2026-07-03 | Gate v3.1 hardening after audit: fixed best-checkpoint tie-break, removed dead noop regularizer, fixed neutral-bucket loss leak, froze Llama params, disjoint gate-training holdout prompts, added gate_output_norm/text_changed diagnostics |
| 2026-07-04 | v3.1 Modal retrain (500×2) completed; behavioral verification found chat A/B false-positive `collapse_detected` caused by scoring full prompt+reply text and a broken diversity fallback in `detect_glued_empathy_morphs` — both fixed, new regression tests added |
| 2026-07-04 | Chat A/B re-run against existing v3.1 checkpoint post-fix: all 3 scenarios `collapse_detected: false`, coherent empathetic replies, real (non-inert) affect modulation confirmed |
| 2026-08-01 | **P0 correctness pass (T1/T3).** Fixed unstable composed affect loop (`AFFECT_DECAY` 0.85 → 0.60, drive norm-clipped, both conditions asserted at import); made the AF-4 neutral policy content-based and reachable. All chat-path numbers above are superseded pending the retrain cascade. |
| 2026-08-01 | **T2/T7/T11.** Masked supervision to dims 0–7 (free dims no longer regressed to zero); SNN train and inference unified on one streaming implementation, ending both the ~8× membrane double-integration and the train/inference regime mismatch. Encoder and SNN checkpoints invalidated — retrain cascade required before the gate. |
| 2026-08-01 | **T4/T5.** Gate checkpoint selection is now collapse-hard-gated with held-out listener CE delta as the tiebreak — previously every collapse-free eval tied at `0.0` and "best" meant "last". Added a `use_snn=False` ablation arm that never calls the amygdala, plus `benchmark_phase_snn_ablation.py` to compare arms. `GATE_VERSION` → `v4.0_stable_affect_ce_selection`. Ablation not yet run (blocked on retrain cascade). |
| 2026-08-01 | **T12/T13.** All four generation surfaces (engine, CLI, Microscope API, Modal worker) resolve `max_new_tokens`/`temperature` from config — they were already value-identical, so this removes drift risk rather than fixing behaviour; the real divergence was introspection, now a declared per-surface constant. Added a difference-of-means steering control injecting through the same hooks at the same layers with norm matched to the gate's own output, plus `benchmark_phase_steering_baseline.py`. Not yet run. |
| 2026-08-02 | **Retrain cascade on v4.0 code.** Encoder (test VAD MAE 0.1517), SNN (streaming), gate (held-out CE delta +0.606, collapse-free). First-ever GPU chat soak **passed**: 10 turns × 256 tokens, collapse guard never fired, affect norm rose 0.240 → 0.558 without saturating — direct empirical confirmation of T1. |
| 2026-08-02 | **T13 result: null hypothesis rejected.** Learned gate beats a norm-matched difference-of-means control 5–0–1, with ~4× the logit KL at matched norm. `scientific: true`. |
| 2026-08-02 | **T5 result: the SNN earns its place.** Held-out listener CE delta 1.011 (`snn`) vs 0.772 (`encoder_direct`), a 31% advantage, independently corroborated on the selection set (0.701 vs 0.510). Schedule parity verified. Both arms collapse-free across all 37 rows, re-establishing behavioral verification on v4.0. `mean_empathy_delta` is negative for *both* arms while CE delta is strongly positive — direct evidence the lexical empathy metric is the wrong instrument (T8). |
| 2026-08-02 | **T10 result: rollout does not help.** Held-out CE delta 0.588 vs 0.606 teacher-forced (a ~3% regression), and the collapse guard already never fires without it. Mechanics verified (247/254 rolled out, 2.8% short-reply fallback, 1.20× cost). Stays off by default; canonical checkpoint is teacher-forced. |
| 2026-08-02 | **T2 partially achieved.** Encoder free dims measure 0.0013 and shrink each epoch — no longer force-regressed to zero, but nothing rewards using them, so the capacity is effectively dead. Recorded as a limitation, not a fix. |
| 2026-08-01 | **T10.** Scheduled-sampling rollout stage for gate training, behind `GATE_ROLLOUT_ENABLED` (off) and reachable via `train_gate.py --rollout`. Flag-off is bit-identical to the pre-T10 loop (tested with `torch.equal`, and rollout's two generators never touch the global RNG streams). ~2× cost at the default schedule. Not yet run — all gate numbers remain teacher-forced. `gate_health()` now reports `trained_with_snn`/`trained_with_rollout` and warns when a T5 ablation gate is loaded into chat, since that mismatch is invisible in the version tag. |
| 2026-08-01 | **Repo-wide entrypoint fix.** All 14 root scripts registered the Modal tag `"main"` on the shared app; importing any two in one process raised `InvalidError`. The suite had been passing on pytest collection order. All entrypoints now have explicit unique names, pinned by `tests/test_modal_entrypoints.py`. |
| 2026-08-01 | **T14–T17.** Removed the documented-but-nonexistent "Phase 5 — STDP" benchmark and `train_snn.py --stub/--stdp-steps` flags; moved STDP to `src/experimental/` with a test enforcing no production import; deleted `patch_attention_pre_softmax` rather than documenting around its KV-cache hazard; marked vestigial paths in `compress.py`/`tribev2_client.py`. `dominant_tone` thresholds remain tuned against pre-T11 firing rates — open item. |
| 2026-08-01 | **T8/T9.** Phenotype gained semantic-similarity and base-model-perplexity metrics (`metric_type` now `hybrid`/`hybrid_partial`/`heuristic`); the collapsed-vs-coherent contrast is a passing test. Coupling correlation returns `None` below n=8 and its zero-variance guard was fixed — it had been reporting r = −0.87 on pure float32 rounding noise. Honest 10-turn coupling r ≈ 0.008; Track B coupling claim is unsupported. |
