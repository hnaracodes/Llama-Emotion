# Llama-Emotion — Next Steps

**Audience:** implementing agent. Every task has exact files, concrete changes, and acceptance criteria.
**Basis:** full read of `src/`, `tests/`, `docs/`, `data/` at HEAD.
**Rule:** do not mark a task complete without its acceptance criterion passing. Do not batch P0 items into one PR.

---

## Priority map

| Tier | Meaning | Items |
|---|---|---|
| **P0** | Bugs that invalidate claims currently in the README | T1–T4 |
| **P1** | Claims made without evidence; the decisive experiments | T5–T9 |
| **P2** | Known gaps that cap quality | T10–T13 |
| **P3** | Dead code and hygiene | T14–T17 |
| **R** | Research extensions — what actually takes this further | R1–R6 |

Dependency order: **T1 → T2 → T3** must land in sequence (T3's test depends on T1's fix). T4 is independent. T5 blocks the SNN's entire justification and should start in parallel. Everything else can be scheduled freely.

---

# P0 — Correctness

## T1 — Fix the unstable affect dynamics loop

**Problem.** `couple()` and `AffectDynamics.step()` are composed in `ChatEngine.refresh_affect` into a feedback loop with a pole above 1:

```
c_t = 0.65·v_{t−1} + 0.35·x_t                    # couple(coupling=0.35)
s_t = 0.85·s_{t−1} + 0.35·c_t                    # AffectDynamics(decay=0.85, gain=0.35)
    = 0.85·s_{t−1} + 0.2275·v_{t−1} + 0.1225·x_t
```

In the unsaturated regime `v = s`, so the homogeneous coefficient is `0.85 + 0.2275 = 1.0775 > 1`. The state grows ~7.75%/turn until `clip_affect_norm` breaks the feedback, settling at `‖s‖ ≈ 2.33` (fixed point of `0.15r = 0.35`). Simulated with unit-norm inputs: internal norm crosses 1.0 at turn 1, exposed norm pinned at exactly 1.0000 thereafter.

**Consequences:** `affect_vector_norm` is a constant and carries no information; per-turn input contributes ~5–12% of direction so affect is sticky over 12+ turns; and T3's neutral policy becomes unreachable.

**Why the test suite missed it.** `tests/test_dynamics.py` exercises `AffectDynamics` standalone with zero input, where `decay=0.85` is trivially stable. The instability exists only in the composed loop, which has no test.

**Files:** `src/config.py`, `src/affective/dynamics.py`, `tests/test_dynamics.py`

**Change:**

1. `src/config.py` — set `AFFECT_DECAY = 0.65`.

   Derivation: stability requires `decay + gain·(1 − coupling) < 1`. With `gain = 0.35`, `coupling = 0.35`: `decay < 1 − 0.35·0.65 = 0.7725`. Choose `0.65` for margin → effective pole `0.65 + 0.2275 = 0.8775`, τ ≈ 7.6 turns. Preserves inertia, restores stability.

2. Add a stability assertion at import time so this cannot silently regress if someone retunes a constant:

```python
# src/affective/dynamics.py
from src.config import AFFECT_DECAY, AFFECT_GAIN, AFFECT_DIM

# The chat loop composes couple(coupling=c) with AffectDynamics, producing
# homogeneous coefficient  decay + gain*(1-c).  Must be < 1 or the affect
# state grows until clip_affect_norm saturates it and ||v|| stops carrying
# information.  See docs/NEXT_STEPS.md T1.
CHAT_COUPLING = 0.35
_POLE = AFFECT_DECAY + AFFECT_GAIN * (1.0 - CHAT_COUPLING)
if _POLE >= 1.0:
    raise ValueError(
        f"Unstable affect dynamics: decay={AFFECT_DECAY} + "
        f"gain={AFFECT_GAIN}*(1-{CHAT_COUPLING}) = {_POLE:.4f} >= 1.0"
    )
```

3. Replace the hardcoded `coupling=0.35` at `src/chat/engine.py` (the `couple(new_vec, prev_vector, coupling=0.35)` call) with `coupling=CHAT_COUPLING` so the constant used in the guard is the constant actually used.

**Acceptance:** new test `test_composed_coupling_dynamics_is_stable` — drive the actual composed recursion for 200 steps with unit-norm random inputs, assert the *pre-clip* internal norm stays below 1.5 and that `‖v_t‖ < 0.999` for at least 90% of steps (i.e. the clip is not permanently active).

```python
def test_composed_coupling_dynamics_is_stable():
    from src.affective.coupling import couple
    from src.affective.dynamics import AffectDynamics, CHAT_COUPLING
    from src.affective.affect_norm import clip_affect_norm
    rng = np.random.default_rng(0)
    dyn, v = AffectDynamics(), None
    raw_norms, exposed_norms = [], []
    for _ in range(200):
        x = rng.normal(size=AFFECT_DIM).astype(np.float32)
        x /= np.linalg.norm(x)
        s = dyn.step(couple(x, v, coupling=CHAT_COUPLING) if v is not None else x)
        raw_norms.append(float(np.linalg.norm(s)))
        v = clip_affect_norm(np.asarray(s, dtype=np.float32))
        exposed_norms.append(float(np.linalg.norm(v)))
    assert max(raw_norms) < 1.5
    assert sum(n < 0.999 for n in exposed_norms) / len(exposed_norms) > 0.9
```

**Risk:** changes affect trajectories, so every prior chat benchmark number is invalidated. Re-run Phase 4 + chat A/B after landing. Note in `docs/results.md` that pre-T1 numbers used the saturated regime.

---

## T2 — Stop supervising dims 8–31 to zero

**Problem.** `vad_to_32d` writes only indices 0–7 and returns `np.zeros(32)` elsewhere. That vector is the MSE target in **both** `src/train/encoder.py` and `src/train/snn.py`, so dims 8–31 — advertised as `learned_dims` in `lexicon_metadata()` — are actively regressed to zero at both stages.

**Consequence:** effective affect dimensionality is 8, not 32. Gate `W ∈ ℝ^{2048×32}` is only ever exercised on an ≤8-d manifold, so the reachable steering subspace has rank ≤ 8 out of 2048. Columns 8–31 receive near-zero gradient and are dead weight.

**Files:** `src/train/encoder.py`, `src/train/snn.py`, `src/affective/emotion_lexicon.py`, `tests/test_affect_encoder.py`

**Change.** Mask the supervised loss to the interpretable prefix, and give the free dims a real objective.

1. Add to `src/affective/emotion_lexicon.py`:

```python
SUPERVISED_DIMS = 8  # 0-2 VAD + 3-7 macro buckets; 8+ are free capacity
```

2. In both training loops, replace `F.mse_loss(pred, target)` with a prefix-masked version:

```python
def _masked_mse(pred, target, k: int = SUPERVISED_DIMS):
    """Supervise only the interpretable prefix; leave dims k: free."""
    return F.mse_loss(pred[..., :k], target[..., :k])
```

3. Constrain the free dims instead of leaving them unbounded — without *some* pressure they can drift arbitrarily large and swamp the prefix after L2 normalization. Cheapest option, add to the encoder loss:

```python
free_penalty = 1e-3 * pred[..., SUPERVISED_DIMS:].pow(2).mean()
loss = masked_mse + AFFECT_ENCODER_CONTRASTIVE_WEIGHT * contrastive + free_penalty
```

Keep the existing `_contrastive_loss` — it now operates over the *full* 32-d vector and becomes the primary thing shaping dims 8–31 (same-emotion samples cluster, so the free dims learn whatever within-emotion structure exists).

4. Update `lexicon_metadata()` so `learned_dims` is accurate, and add `supervised_dims: SUPERVISED_DIMS`.

**Acceptance:**
- Retrain the encoder. Assert `mean(|pred[8:]|) > 0.01` on held-out data (currently ≈ 0).
- Assert test VAD MAE has not regressed beyond 0.175 (baseline 0.160). If it degrades badly, lower `free_penalty` weight or raise contrastive weight — do not revert the mask.
- Add `test_free_dims_are_not_supervised_to_zero` asserting `_masked_mse` returns identical values for two preds differing only in dims 8:.

**Risk:** invalidates the encoder and SNN checkpoints; both must be retrained before the gate. Sequence: encoder → SNN → gate. Budget one full M1 run.

---

## T3 — Make the AF-4 neutral policy actually reachable, and test it

**Problem.** `ChatEngine._should_modulate()` returns `False` only when `‖affect_vector‖ ≤ GATE_NOOP_EPS = 1e-3`. Post-T1 the norm no longer saturates at 1.0, but 1e-3 is still far below anything the SNN produces — `fc1`'s bias injects constant current even on an all-zero spike train, so the SNN floor is well above 1e-3. **Hooks are effectively always on in live chat**, regardless of content. The README's "hooks off when `‖affect‖ ≈ 0` (AF-4)" holds only in the benchmark harness, which passes an explicit `aff_low = zeros`.

**Why the test suite missed it.** Every test touching this path mocks it: `tests/test_chat_engine_collapse_guard.py` lines 58, 81, 101 all `patch.object(engine, "_should_modulate", ...)`. The real predicate is never exercised.

**Files:** `src/chat/engine.py`, `src/config.py`, `tests/test_chat_engine_collapse_guard.py` (new test file preferred: `tests/test_neutral_policy.py`)

**Change.** Replace the norm-threshold predicate with a decision grounded in the affect vector's *content*, not its magnitude.

Option A (recommended, minimal): threshold on the neutral bucket dimension.

```python
NEUTRAL_BUCKET_IDX = 7   # dims 3-7 = (distress, warmth, tension, calm, neutral)
CHAT_NEUTRAL_DOMINANCE = 0.6   # new config constant

def _should_modulate(self) -> bool:
    """AF-4: skip modulation when affect is absent or dominantly neutral."""
    if self.session.hook_strength <= 0:
        return False
    vec = self.session.affect_vector
    if vec is None:
        return False
    if float(np.linalg.norm(vec)) <= GATE_NOOP_EPS:
        return False
    bucket = vec[3:8]
    total = float(np.abs(bucket).sum())
    if total > 1e-6 and float(bucket[NEUTRAL_BUCKET_IDX]) / total >= CHAT_NEUTRAL_DOMINANCE:
        return False
    return True
```

Option B (more principled, more work): calibrate an empirical threshold by running the encoder+SNN over the neutral-labelled ED validation split, recording `‖a‖` and bucket distributions, and setting the cut at the distribution boundary. Do this if Option A's fixed 0.6 proves brittle.

**Acceptance:** new `tests/test_neutral_policy.py` — build a `ChatEngine` with real (or checkpoint-loaded) encoder/SNN, **no mocking of `_should_modulate`**, and assert:
- factual prompt ("In one sentence, what causes ocean tides?") → `_should_modulate() is False`
- distress prompt ("I failed my exam today and I feel awful.") → `_should_modulate() is True`
- a 12-turn neutral conversation → `_should_modulate()` stays `False` on every turn (this is the regression that catches T1-style saturation returning)

**Risk:** a too-aggressive threshold silences the gate on genuinely emotional turns. Log `hooks_active` rate per benchmark and expect roughly the training mix (~50% neutral). If hooks fire on <20% or >80% of scenario turns, the threshold is wrong.

---

## T4 — Add a quality term to gate checkpoint selection

**Problem.** `_is_new_best_checkpoint(score, best) → score <= best`, where `score = max_collapse_score`. Per `docs/results.md`, collapse hits 0.0 by step 550 — after which every eval ties, `<=` accepts the tie, and the rule degenerates to "keep the latest checkpoint." **There is no quality term at all.** The `<=` was a deliberate fix for a worse bug (strict `<` pinned the save to whichever step first reached the floor), but the fix is incomplete.

**Files:** `src/train/gate.py`, `src/benchmark/gate_holdout.py`, `tests/test_gate_training.py`

**Change.** Make collapse a hard gate and add held-out listener CE as the tiebreaker.

1. In `_eval_holdout_gate`, additionally compute held-out listener CE on a small fixed set of ED validation samples (10–20, drawn once with a fixed seed, never used in training):

```python
ce_deltas = []
for s in holdout_ce_samples:            # fixed, seeded, from the *valid* split
    ctx, reply = s.gate_context_and_listener()
    a, _, _ = build_gate_affect_vector(ctx, encoder=encoder,
                                       amygdala=amygdala, device=device)
    with torch.no_grad():
        on  = listener_sequence_ce(model, tokenizer, ctx, reply, gate=gate,
                                   affect_vector=a, hooks_on=True,  device=device)
        off = listener_sequence_ce(model, tokenizer, ctx, reply, gate=gate,
                                   affect_vector=a, hooks_on=False, device=device)
    ce_deltas.append(float(off - on))   # positive = hooks help
summary["holdout_ce_delta"] = sum(ce_deltas) / len(ce_deltas)
```

2. Replace the selection rule:

```python
def _is_new_best_checkpoint(holdout: dict, best: dict | None) -> bool:
    """Collapse is a hard gate; CE delta is the tiebreaker."""
    if holdout["max_collapse_score"] > 0.0:
        return False                                    # never save a collapsing gate
    if best is None:
        return True
    return holdout["holdout_ce_delta"] > best["holdout_ce_delta"]
```

Store the full `holdout` dict as `best_holdout` rather than a bare float.

**Acceptance:**
- `test_checkpoint_selection_rejects_collapse` — a holdout dict with `max_collapse_score=0.3` is never selected, even with a great CE delta.
- `test_checkpoint_selection_prefers_higher_ce_delta` — among two zero-collapse evals, the higher `holdout_ce_delta` wins.
- After retraining, `train_gate.json` reports `best_step` that is *not* simply `total_steps`.

**Risk:** adds ~20 forward passes per holdout eval (every 50 steps). At 500 samples × 3 epochs that's ~30 extra evals ≈ 600 forwards. Acceptable; if the L4 timeout bites, raise `GATE_GPU_TIMEOUT_SEC` or cut the CE set to 10.

---

# P1 — Missing evidence

## T5 — The SNN ablation (highest-value experiment in the backlog)

**Problem.** `docs/results.md:148` flags it and it has never been run. Nothing in the repo establishes that the SNN improves on feeding the encoder's 32-d directly to the gate. This matters more than usual because `delta_modulate` discards all magnitude before the SNN sees anything (§ the SNN reconstructs continuous VAD targets from a binary change mask), and `fc1`'s bias produces nonzero output even from an all-zero spike train.

**Until this runs, "spiking" is an architectural claim with no empirical support.** It is also the cheapest experiment on this list.

**Files:** `src/train/gate_vector.py`, `src/train/gate.py`, new `benchmark_phase_snn_ablation.py`

**Change.**

1. Add a mode switch to `build_gate_affect_vector`:

```python
def build_gate_affect_vector(messages, *, encoder, amygdala, device,
                             snn_mem_state=None, use_snn: bool = True):
    pipe, _ = run_encoder_pipeline(messages, encoder=encoder)
    if not use_snn:
        # Ablation: encoder output directly, skipping spikes + SNN entirely.
        vec_np = clip_affect_norm(np.asarray(pipe["affective_vectors"][-1],
                                             dtype=np.float32))
        return (torch.from_numpy(vec_np).to(device=device, dtype=torch.float32),
                None, pipe)
    ...  # existing path unchanged
```

2. Thread `use_snn` through `train_gate_loop` and `_eval_holdout_gate` as a parameter, defaulting `True`.

3. Train **two gates** from identical seeds, identical schedules, identical data — one `use_snn=True`, one `use_snn=False`.

4. New `benchmark_phase_snn_ablation.py` running both gates through Phase 4 extended + chat A/B + the 29 holdout scenarios, reporting side by side.

**Acceptance:** a results table with `holdout_ce_delta`, `fraction_text_changed`, mean logit KL, `empathy_delta`, and collapse rate for both arms. Publish the honest result whichever way it lands.

**Interpretation guide — decide before you see the numbers:**
- SNN arm meaningfully better → the spiking dynamics earn their place. Lead the paper with it.
- Indistinguishable → the SNN is architectural decoration. Either justify it on the *multi-turn* axis specifically (run a variant with ≥10-turn contexts where membrane carry can actually matter — single-turn benchmarks structurally cannot show the SNN's advantage) or reframe the contribution honestly.
- SNN arm worse → the delta-modulation bottleneck is costing you. Consider T11.

**Risk:** none technical. The risk is motivational — plan for the null result before running it.

---

## T6 — Run the chat soak benchmark on GPU

**Problem.** `benchmark_phase_chat_soak.py` is written and never executed. `docs/chat_hardening_plan.md:17` marks it as the one open item. It is the only test exercising the real `ChatEngine` at production generation length (`CHAT_MAX_NEW_TOKENS = 256`) — 4× the 64 tokens most benchmarks use and >2.5× the 96-token gate training holdout. **The collapse regime lives beyond what any offline eval currently probes.**

**Files:** none — execution only.

**Change:** `python -m modal run benchmark_phase_chat_soak.py`

**Acceptance:** `summary.passed == true`, zero collapses across 10 turns × 256 tokens on both chained scenarios. Commit the result JSON to `docs/results.md`, flip the README row from "Script ready" to "Done."

**Do this after T1 and T3 land** — the soak exercises exactly the code paths those tasks change, so running it now measures a configuration you're about to discard.

**Risk:** it may fail. That is the point. If it collapses, you have found the failure the entire hardening plan was written to catch, and `docs/chat_hardening_plan.md` gets a new phase.

---

## T7 — Fix the SNN train/inference mismatch

**Problem.** `src/train/snn.py` calls `model(spikes)` — full sequence, fresh membrane, one forward. Inference (`sequence_affective_vectors`) uses overlapping 8-step windows *with* membrane carryover. The SNN is trained under one temporal regime and deployed under another.

`src/train/gate_vector.py` correctly uses the inference path, so the gate at least sees the right distribution — but the SNN itself was optimized for a regime it never runs in.

**Files:** `src/train/snn.py`, `tests/test_m1_train_snn.py`

**Change.** Train through the same function used at inference:

```python
from src.brain.lif_network import sequence_affective_vectors
# in the training loop, replacing `aff, _ = model(spikes)`:
aff_seq, _, _ = sequence_affective_vectors_differentiable(spikes, model)
aff = aff_seq[-1]
```

Note `sequence_affective_vectors` is wrapped in `torch.no_grad()` and returns numpy — it cannot be used directly for training. Add a differentiable sibling in `src/brain/lif_network.py` that shares the window/carry logic but keeps the graph and returns tensors. Factor the loop body so both call one implementation; do not copy-paste it.

**Acceptance:** `test_sequence_affective_vectors_differentiable_matches_nograd` — same inputs produce the same values (atol 1e-5) as the existing no-grad version, and `aff.requires_grad is True`. Retrain the SNN, confirm `train_snn.json` MSE is comparable or better.

**Risk:** BPTT through ~8× more timesteps (see T11) raises memory and time. If it OOMs, do T11 first.

---

## T8 — Give the phenotype metrics a non-lexical component

**Problem.** Every quality metric — `empathy_lexical_score`, `sentiment_lexical_score`, hedging rate, question rate — is word counting. `phenotype.py` honestly returns `"metric_type": "heuristic"`. But this caps what *any* benchmark number can mean: a reply can score high on empathy-term density and be incoherent, which is exactly the v1/v2 failure that lexical `empathy_delta` reported as success.

**Files:** `src/benchmark/affect_metrics.py`, `src/benchmark/phenotype.py`

**Change.** Add two cheap non-lexical metrics — no human eval required:

1. **Semantic similarity to the gold listener reply.** MiniLM is already a dependency. Cosine between the generated reply's embedding and the actual human listener reply's embedding. Directly measures "did it say something like what a human said" rather than "did it use empathy words."

```python
def semantic_similarity_to_reference(generated: str, reference: str) -> float:
    from src.affective.encoder import _shared_minilm   # add a module-level cache
    a, b = _shared_minilm().encode([generated, reference], convert_to_tensor=True)
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
```

2. **Perplexity of the reply under the unmodified frozen Llama.** A collapsed or incoherent reply has high perplexity under the base model. This catches degeneration that lexical scores miss, and it's free — you already have the model loaded.

Set `"metric_type": "hybrid"` once both are wired into `build_phenotype`.

**Acceptance:** re-run Phase 4 extended and confirm the new metrics are reported. Sanity check: feed a deliberately collapsed string (`"I feel feel sorry feel sorry"`) and confirm it scores high on `empathy_lexical_score` but poorly on both new metrics. That contrast is the whole justification for the task — put it in a test.

---

## T9 — Calibrate or retire the coupling correlation metric

**Problem.** `docs/verification_session.md:104` flags `coupling_corr = −1.0` as suspicious: `affect_coupling_corr` computes Pearson r over consecutive deltas, and with 3 turns you get **2 data points**, where any anti-correlated pair yields exactly ±1. The doc correctly says "do not publish this as evidence of coupling."

**Files:** `src/affective/coupling.py`, `tests/test_coupling.py`

**Change.** Guard the metric and make its unreliability explicit rather than returning a confident-looking number:

```python
MIN_COUPLING_SAMPLES = 8

def affect_coupling_corr(user_traj, internal_traj) -> float | None:
    """Pearson r between consecutive deltas. Returns None below
    MIN_COUPLING_SAMPLES — r is degenerate at n=2 (always ±1)."""
    n = min(len(user_traj), len(internal_traj)) - 1
    if n < MIN_COUPLING_SAMPLES:
        return None
    ...
```

Update every call site to handle `None` and render it as `"insufficient data (n<8)"` rather than 0.0 — a returned 0.0 reads as "measured no coupling," which is a different and false claim.

**Acceptance:** `test_coupling_corr_returns_none_below_threshold`. Any report emitting `coupling_corr` on a 3-turn transcript must now show the insufficient-data marker. Then run it on the 29 holdout scenarios (several are long enough) to get a number that means something.

---

# P2 — Known gaps

## T10 — Exposure bias: add a rollout stage

**Problem.** The gate is trained entirely with teacher forcing — `listener_sequence_ce` conditions on the *gold* listener tokens. At inference the model conditions on its own samples. It never practices recovering from its own mistakes, and errors compound in a regime the training distribution doesn't cover.

**Estimated contribution:** high. This is very likely the root cause of the v1/v2 collapse, and it is why the runtime collapse guard is load-bearing rather than belt-and-braces. A guard that fires is a symptom, not a fix.

**Files:** `src/train/gate.py`, `src/train/gate_loss.py`, `src/config.py`

**Change.** Scheduled sampling — start fully teacher-forced, progressively mix in the model's own tokens.

```python
# src/config.py
GATE_ROLLOUT_START_EPOCH = 1      # epoch 0 stays pure teacher forcing
GATE_ROLLOUT_MAX_RATIO   = 0.5    # by the final epoch, half the steps roll out
GATE_ROLLOUT_TOKENS      = 32     # generate this many, then teacher-force the rest
```

Per step, with probability `ratio(epoch)`:
1. Generate `GATE_ROLLOUT_TOKENS` from the model with hooks on (`torch.no_grad`, sampled).
2. Append them to the context.
3. Compute CE on the *remaining* gold listener tokens from that new context, with grad.

This teaches the gate to keep the reply on track after the model has already committed to its own opening — the exact regime where collapse starts.

**Acceptance:**
- `holdout_ce_delta` (T4) does not regress.
- Chat soak (T6) passes with the runtime collapse guard **never firing** — i.e. `recovered == False` on every turn. That is the real success criterion: the guard should become dead weight.
- Add `rollout_ratio` to `train_gate.json` history so the schedule is auditable.

**Risk:** meaningfully slower (a generation call per rolled-out step). Gate it behind a flag and measure on a 100-sample run before committing to a full one.

---

## T11 — Fix window/carryover double-integration

**Problem.** `sequence_affective_vectors(window=8)` re-runs the SNN on chunk `spikes[max(0,t−7):t+1]` for each t **while also carrying membrane state across those calls**. Spike row `k` is integrated once per window containing it — up to 8 times. Total membrane updates ≈ `8T` instead of `T`. Combined with β=0.9 this substantially over-weights recent input relative to what the equations nominally describe.

You want *either* windowed readout with a fresh membrane per window, *or* a single streaming pass with carryover. Currently both.

**Files:** `src/brain/lif_network.py`, `tests/test_lif_membrane.py`

**Change.** Recommended: single streaming pass. It's simpler, matches the LIF equations, and is ~8× cheaper.

```python
def sequence_affective_vectors(spikes, model, mem_state=None):
    """Streaming: one forward per timestep, membrane carried. One vector per t."""
    T = spikes.shape[0]
    out = np.zeros((T, model.output_dim), dtype=np.float32)
    state, last_stats = mem_state, {}
    model.eval()
    with torch.no_grad():
        for t in range(T):
            aff, stats, state = model(spikes[t:t+1], mem_state=state, return_state=True)
            out[t], last_stats = aff.detach().cpu().numpy(), stats
    return out, state, last_stats
```

Note this changes what `firing_rate` means: with a 1-step window it's the instantaneous spike (0 or 1) rather than a windowed mean, so the readout leans harder on `mem_summary`. That is arguably more correct — the membrane already *is* the temporal integrator, and β=0.9 gives a τ≈9.5 window for free. Verify empirically rather than assuming.

Keep the `window` parameter with a deprecation path if any caller depends on it (`grep -rn "sequence_affective_vectors" src/ tests/` first).

**Acceptance:** `test_streaming_membrane_integrates_each_spike_once` — feed a spike train with a single 1 at t=0 and assert the membrane trace follows `β^t` exactly, with no re-integration bumps. **Depends on T7** (whichever lands second must be validated against the other). Retrain the SNN after.

---

## T12 — Reconcile Microscope API and CLI defaults

**Problem.** Noted in your own `docs/chat_hardening_plan.md:44` — the API and CLI diverge on temperature and introspection defaults, so the web UI and the CLI can produce different behavior from the same input. Marked P2 there; agreed.

**Files:** `src/serve/microscope_api.py`, `chat.py`, `run_chat.py`, `src/config.py`

**Change.** Move every generation default into `src/config.py` (`CHAT_MAX_NEW_TOKENS` and `DEFAULT_TEMPERATURE` already exist — use them in both paths) and delete the local literals. Any surface-specific override should be an explicit named constant, not an inline default.

**Acceptance:** `test_cli_and_api_share_generation_defaults` — assert both entry points resolve to identical `max_new_tokens` and `temperature`.

---

## T13 — Add a strong non-learned baseline

**Problem.** You have no baseline for the gate. "Gate changes the output" is established (Phase 4 KL 0.312), but "the *learned* gate beats a trivially constructed steering vector" is not. Without it, a reviewer's first question has no answer.

**Files:** new `benchmark_phase_steering_baseline.py`

**Change.** Implement classic difference-of-means activation steering (ActAdd-style) and compare:

1. Take ~100 distress-labelled and ~100 neutral-labelled ED contexts.
2. Run each through frozen Llama, capture layer-15 hidden states at the last prompt token.
3. `v_steer = mean(distress_activations) − mean(neutral_activations)`.
4. Inject `v_steer` (scaled to match your gate's typical output norm) exactly where the gate injects.
5. Run both through Phase 4 + chat A/B + holdout scenarios.

**Acceptance:** side-by-side table. If the trained gate doesn't beat difference-of-means, the contribution isn't the gate — it's the *dynamics* feeding it, and the write-up should say so and measure that instead (a static steering vector has no time-course; your multi-turn benchmarks are where it should lose).

**This is the single most useful thing for making the work publishable.** Everything else improves the system; this establishes that the system was worth building.

---

# P3 — Hygiene

## T14 — Resolve STDP dead code
`src/brain/stdp.py` implements pair-based STDP correctly and is imported by **nothing** except `tests/test_stdp.py`. As-is it implies the trained system uses biologically-plausible local learning; it uses Adam + BPTT + surrogate gradients. Either wire it in as an unsupervised local-adaptation pass (interesting — see R4) or move it to `src/experimental/` with a module docstring stating it is not in the trained path. Do not leave it ambiguous — it's the kind of thing that reads as overclaiming in review.

## T15 — Remove or fix `patch_attention_pre_softmax`
`src/llm/hooks.py`. Drops KV-cache handling entirely and returns `(attn_output, None, None)` — would break incremental decoding if ever called. Unreferenced. Delete it, or fix it properly and add a test that runs a multi-token generation through it.

## T16 — Mark the TRIBEv2 / compressor path as vestigial
`src/affective/compress.py` (`AffectiveCompressor`, PCA/ROI pooling) and `src/affective/tribev2_client.py` are not on the v1 path. `run_encoder_pipeline` is the only pipeline in use. Add module docstrings stating they are optional/inference-only channels not used in v1 supervision, so nobody wires them in by accident. The README is already honest here; the code should match.

## T17 — Fix the `firing_rate` semantics note
If T11 lands, `stats["mean_firing_rate"]` changes meaning, and `compute_traits` uses it for the `arousal` trait, which feeds `dominant_tone()`, which drives the CLI/web colors. Re-tune the `dominant_tone` thresholds after T11 or the UI tone colors will silently drift. Also worth noting in code: `compute_traits` reads the **encoder** trajectory (`pipe["affective_vectors"]`), not the final affect vector that drives the gate — so displayed tone is a parallel heuristic, not a readout of the steering signal. Add that as a comment so no one later treats the colors as ground truth.

---

# R — Research extensions

Ordered by (impact × tractability). These are what take the project from "working system" to "contribution."

## R1 — Time-varying affect during generation
**Currently:** the affect vector is computed once per turn and held **constant for the entire generation** — a DC offset at every token position.

**The idea:** update `a` *during* decoding. Feed the model's own emerging tokens back through the encoder every N tokens, or let the SNN membrane continue evolving across the generation timesteps.

**Why it's the most interesting thing on this list:** it's the difference between "emotional tone as a static bias" and "emotional state as a dynamical process coupled to language production." A constant offset is what everyone in activation steering already does. A *closed loop* where generated text feeds the affective state, which steers the next tokens, which feed the state again — that's a genuinely different system and nobody's steering setup does it. It's also the only design in which the SNN's temporal dynamics are doing something a lookup table couldn't.

**Risks:** feedback loops can run away — the collapse guard becomes essential rather than optional, and you'd want a hard damping term on `‖a‖` drift within a single generation. Start with N=32 tokens and a strict norm cap.

## R2 — Restore affect *magnitude* as a signal
Post-T1, `‖a‖` varies again. Currently nothing consumes it beyond the clip. Because the gate is a pure linear map (`Gate(αa) = α·Gate(a)`), magnitude maps directly to intervention strength — the architecture already supports intensity, you're just not using it. Explore: does a stronger distress signal produce measurably more supportive language, monotonically? That's a clean dose-response curve, it's cheap to run (`PHASE4_STRENGTH_SWEEP` already exists), and a monotonic result is a genuinely nice figure.

## R3 — Layer sweep for the injection site
You inject at layers 14–15 because they're last. That's a reasonable prior, never tested. Sweep single-layer injection across all 16 and measure `holdout_ce_delta` and coherence. Cheap, and likely to produce a real finding — the literature suggests mid-to-late layers are often better than final layers for steering, since the last layer is closest to a fixed output projection and has less room to influence downstream computation.

## R4 — Online STDP adaptation during chat
Wire `STDPUpdater` into `ChatEngine` so the SNN's synapses adapt *within a conversation* using local, unsupervised plasticity — no gradients, no labels. The system would then personalize to a specific user's emotional patterns over a long session.

Speculative, and the failure mode is obvious (unbounded drift — STDP has no objective telling it to stay useful). But it's the only path that makes "brain-inspired" more than architectural, it uses code you've already written and tested, and it's a natural fit for the multi-turn framing. Gate it behind a flag, bound the weight updates hard (`w_min`/`w_max` already exist), and measure against a frozen-SNN control.

## R5 — Joint encoder+SNN+gate training
Currently three isolated stages, each optimizing a proxy. The blocker is that `delta_modulate` is a hard threshold with no gradient. Fix: apply a second surrogate gradient there — straight-through estimator, or a sigmoid relaxation `σ((|Δx| − θ)/τ)` with τ annealed toward 0. Then the encoder can learn representations that are *useful to the gate*, not just close to the lexicon. Meaningful work, meaningful payoff — the current staging is the main thing capping end-to-end quality.

## R6 — Scale to 3B
`MODEL_ID_3B` is already in `config.py`. The gate becomes `32 × 3072`. Worth doing **only after T5 and T13** — scaling an architecture whose core component is unvalidated multiplies the cost of a null result.

---

# Suggested execution order

**Sprint 1 — restore correctness (nothing published in this window is valid until it lands)**
T1 → T2 → retrain encoder+SNN → T3 → T4 → retrain gate → re-run Phase 4 + chat A/B.

**Sprint 2 — establish the claims**
T5 (ablation) and T13 (steering baseline) in parallel — these two answer "does the architecture earn its complexity." Then T6 (soak) once T1/T3 are stable. T8 (better metrics) alongside, since T5 and T13 both benefit from metrics that aren't word counts.

**Sprint 3 — robustness**
T10 (exposure bias) is the big one; T7 and T11 together (both touch the SNN temporal path); T9 and T12 are quick.

**Sprint 4 — hygiene + first extension**
T14–T17, then pick one of R1 (highest ceiling) or R3 (cheapest real finding).

---

# Standing rules for the implementing agent

1. **One task per PR.** T1 alone invalidates every chat benchmark number; bundling makes the cause of a regression unrecoverable.
2. **Retraining cascades downstream.** Encoder change → retrain SNN → retrain gate. Never mix a checkpoint from before a change with one from after; `checkpoints.py` records `supervision` and `gate_version` — bump `GATE_VERSION` in `config.py` whenever the gate's training procedure changes, so `gate_health()` catches stale checkpoints at load.
3. **Update `docs/results.md` in the same PR as the change.** Mark superseded numbers as superseded rather than deleting them — the collapse saga is genuinely useful history.
4. **Never weaken a collapse check to make a benchmark pass.** The v1/v2 failure was invisible precisely because a lexical metric looked good while quality failed. `detect_glued_empathy_morphs` already carries a comment documenting one such degenerate check; don't add another.
5. **Every new test that touches `_should_modulate`, `AffectDynamics`, or the SNN membrane must exercise the real function, not a mock.** Both P0 bugs survived 143 tests because the relevant paths were mocked (`test_chat_engine_collapse_guard.py:58,81,101`) or tested in isolation from the composition that broke them (`test_dynamics.py`).
6. **Report null results.** If T5 shows the SNN adds nothing, write that down. A well-executed negative result on the spiking premise is a real contribution; a quietly buried one poisons everything downstream.
