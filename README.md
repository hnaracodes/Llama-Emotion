# Llama-Emotion (Spiking Affective Adapter)

Research system that teaches a **frozen** Llama 3.2 1B to respond with affect-conditioned language — without fine-tuning the LLM. A small trainable stack (text encoder → spiking amygdala → affective gate) injects a learned bias into Llama hidden states during generation.

> **Public framing:** *Brain-inspired spiking affective adapter trained on emotional dialogue and validated by measurable shifts in a frozen Llama — not a digital clone of the human amygdala.*

The shipped product is further along: **EmpatheticDialogues-supervised Gate v3.1**, collapse-hardened interactive chat (CLI + React web), Microscope API, and documented behavioral benchmarks. Full write-ups live in [`docs/`](docs/) and [`data/README.md`](data/README.md).

> ### Status: v4.0 retrained and re-verified (August 2026)
>
> A correctness pass (`NEXT_STEPS.md` T1–T17) fixed bugs that changed the affect
> representation itself, not just the code around it — most importantly the composed
> affect loop was unstable and **saturated at the clip ceiling** (T1), and the SNN
> membrane **integrated each spike up to 8×** (T11). The full encoder → SNN → gate
> cascade has since been retrained and the benchmarks re-run.
>
> Three headline results, all from experiments that had never been run before:
>
> - **The 10-turn chat soak passes and the runtime collapse guard never fires.** The
>   affect norm rises 0.240 → 0.558 across turns without saturating, which is the direct
>   empirical confirmation that T1 was the load-bearing bug.
> - **The learned gate beats a norm-matched difference-of-means activation-steering
>   control 5–0–1**, moving the logit distribution ~4× further at equal injection
>   magnitude. This was the project's most important missing control, and it was built
>   to be able to win.
> - **The spiking amygdala earns its place**: held-out listener CE delta is 31% higher
>   with the SNN than with the encoder wired straight to the gate (1.011 vs 0.772),
>   corroborated independently on a second sample set.
>
> Full numbers in [`docs/results.md`](docs/results.md).

---

## Current state (August 2026)

| Layer | Status | Notes |
|-------|--------|-------|
| **W4 Llama 3.2 1B** | Done | Frozen NF4 weights (bitsandbytes); ~4 GB VRAM class for chat |
| **Affect encoder** | Trained (v4.0) | Hybrid MiniLM-L6-v2 + MLP → 32-d; test VAD MAE **0.152** |
| **LIF amygdala (SNN)** | Trained (v4.0) | Streaming membrane (T7/T11); train MSE 0.138 → 0.125 |
| **Affective gate** | **v4.0** | Listener CE + neutral noop; collapse-hard-gated CE-delta selection. Held-out CE delta **+0.606**, collapse-free |
| **Interactive chat** | Done | CLI (`chat.py`), Modal worker, runtime collapse guard |
| **Emotion Microscope API** | Done | FastAPI `/chat`, `/state`, `/reset`, `/health` |
| **React web UI** | Done | Vite SPA + Modal deploy (`run_web_serve.py`) |
| **Holdout scenarios** | Done | 29 eval-only scripts in `data/scenarios/` |
| **Behavioral verification** | **Passed (v4.0)**, with a caveat | Collapse-free across all 37 rows (5 Phase 4 prompts, 3 chat A/B, 29 scenarios) — but measured *inside* the SNN ablation, so on the ablation `snn` arm (3 epochs) rather than the canonical gate (2 epochs). Same configuration, different checkpoint. The standalone `phase4_extended` / `phase_chat_ab` / `phase_scenarios` artifacts on the volume are still v3.1-era |
| **10-turn chat soak (256 tok)** | **Passed** | Collapse guard never fired; affect norm 0.240 → 0.558, no saturation |
| **Steering baseline (does the architecture help?)** | **Passed** | Learned gate beats norm-matched difference-of-means 5–0–1 |
| **SNN ablation (does the SNN help?)** | **Passed** | Held-out listener CE delta **+31%** with the SNN (1.011 vs 0.772) |
| **T10 rollout (exposure bias)** | Measured, off by default | Regressed CE delta 0.588 vs 0.606, and the guard already never fires |
| **TRIBEv2 / fMRI alignment** | Optional / stub | Not the v1 supervisor; brain-alignment reports `scientific: false` without fMRI |

**Canonical checkpoints** live on Modal volume `saa-models` (`/models/{affect,snn,gate}/`).

---

## Architecture

```
User transcript
      │
      ▼
AffectEncoder (MiniLM + head)  →  32-d affect per turn
      │
      ▼
delta_modulate → LIF Amygdala (SNN, membrane may carry across turns)
      │
      ▼
AffectDynamics (leaky integrator) → AffectiveGate → forward hooks on Llama layers
      │
      ▼
Frozen Llama-3.2-1B-Instruct (W4)  →  reply (hooks on only when affect is non-neutral)
```

**Neutral policy (AF-4):** hooks **off** when the affect vector is dominantly neutral — decided on the macro-bucket slice (dims 3–7), not on `‖affect‖`. A magnitude threshold cannot express this: the SNN's `fc1` bias keeps `‖affect‖` well above zero even for an all-zero spike train, so the old norm-only test left hooks on for every turn. See [`docs/results.md`](docs/results.md) § P0 correctness pass.

**Supervision (v1):** EmpatheticDialogues emotion labels → fixed **lexicon prototypes** (VAD + macro buckets), **not** human continuous ratings and **not** TRIBEv2/fMRI. TRIBEv2 remains an optional inference channel only.

---

## What we can verify (supported claims)

All rows below are measured on **v4.0** checkpoints (retrained 2026-08-02). Full numbers
and caveats in [`docs/results.md`](docs/results.md).

One claim was *withdrawn* on measurement rather than superseded: the affect/user coupling
correlation was computing Pearson r over as few as two points, and over float32 rounding
noise (T9). The honest 10-turn value is r ≈ 0.008, so **the coupling claim is unsupported**.

| Claim | Evidence |
|-------|----------|
| Encoder maps text to lexicon VAD geometry | Test VAD MAE **0.152** (held-out EmpatheticDialogues) |
| Affect state is stable and informative over a session | Soak norm trajectory **0.240 → 0.558** across 10 turns, no saturation (T1) |
| The architecture beats plain activation steering | **5–0–1** vs a norm-matched difference-of-means control; ~4× logit KL at equal magnitude |
| The spiking amygdala contributes | Held-out listener CE delta **1.011 vs 0.772** (+31%) against an encoder-direct arm on an identical schedule |
| Trained stack modulates generation | `fraction_text_changed` **37/37** rows; gate held-out CE delta **+0.606** |
| Neutral baseline is honest | Content-based AF-4 policy (T3), tested unmocked against the real predicate |
| Runtime chat is collapse-free | **0 collapses / 0 recoveries** over 10 turns × 256 tokens, and 0 across all 37 benchmark rows |
| Runtime chat has a safety net | Collapse detector → hooks-off retry → safe fallback; gate health + arm provenance at load |
| Unit/integration suite is green | **289 tests** pass, 5 skipped; CUDA-only / checkpoint-dependent modules skip |

### Success criteria (benchmarks for “green”)

| Benchmark | Target | Status |
|-----------|--------|--------|
| Phase 4 extended | `fraction_text_changed` ≥ 0.8, mean KL > 0.05 | **Met** (1.0 changed, KL 0.166) |
| Chat A/B | No empathy-token run-length collapse; coherent previews | **Met** (0 collapses) |
| Holdout scenarios | `collapse_detected: false` on hooks-on; factual prompts must not degrade into loops | **Met** (0/29 collapses) |
| Chat soak (10 turns × 256 tokens) | `summary.passed == true`, 0 collapses | **Met** (`passed: true`, guard never fired) |
| SNN ablation | `snn` beats `encoder_direct` on held-out listener CE delta | **Met** (1.011 vs 0.772, +31%) |
| Steering baseline | Learned gate beats norm-matched difference-of-means control | **Met** (5–0–1, `primary_beats_control: true`) |
| pytest | Chat / gate / collapse / microscope coverage green | **Met** (289 pass, 5 skipped) |

---

## What we cannot claim yet

| Limitation | Why |
|------------|-----|
| **Human-quality empathy** | Metrics are lexical/embedding heuristics — no human eval. Measured `mean_empathy_delta` is in fact **negative** (−0.031) while listener CE delta is strongly positive, which says the lexical instrument is wrong more than it says anything about empathy |
| **Accurate emotion detection** | Targets are lexicon prototypes from coarse labels, not ratings |
| **“Brain-aligned” / amygdala clone** | Architecture is brain-*inspired*; no fMRI correlation in v1 |
| **Trained by STDP / local plasticity** | The SNN is trained with Adam + BPTT + surrogate gradients. STDP is implemented but isolated in `src/experimental/` and called by nothing (a test enforces this) |
| **Free capacity in dims 8–31 is used** | T2 stopped force-regressing them to zero, but nothing rewards using them: measured `free_dim_abs_mean` is 0.0013 and shrinks each epoch. The capacity is nominally free and effectively dead |
| **Affect tracks user emotion turn-to-turn** | Coupling r ≈ 0.008 over 10 turns. Earlier ±1.0 values were n=2 artifacts; a −0.87 was Pearson r over float32 rounding noise (T9) |
| **Tone labels are calibrated** | `dominant_tone` thresholds were tuned against pre-T11 firing rates (~8× over-integrated). Unreliable until re-tuned (T17) |
| **Stability beyond 10 turns / 256 tokens** | The soak passes at that length, but nothing longer has been measured |
| **Rollout training helps** | Measured and it does not: held-out CE delta 0.588 with rollout vs 0.606 teacher-forced, and the collapse guard already never fires without it. Implemented and tested, off by default (T10) |

### Historical failure mode (fixed)

Gate **v1** (empathy-token logprob) and **v2** (contrastive) **collapsed** on multi-turn holdouts into `feel`/`sorry` loops. Lexical `empathy_delta` looked good while quality failed. **Gate v3 / v3.1** (listener CE + neutral noop + training audits) + collapse detection on `new_text` only resolved that in the published benchmarks.

On **v4.0** the runtime collapse guard never fires — 0 recoveries across the 10-turn soak
and 0 collapses across all 37 benchmark rows. T10 predicted exposure bias was the root
cause and added scheduled sampling to address it; the measurement says the symptom was
already gone, so that hypothesis is untested rather than confirmed.

---

## Product surfaces

### CLI chat (local CUDA or Modal)

```bash
pip install -r requirements.txt
# Modal secret once: modal secret create huggingface-secret HF_TOKEN=<token>

python chat.py --local    # ~4 GB VRAM W4 1B
python chat.py --modal    # warm GPU worker, no local GPU
```

In-session: `/mood` `/colors` `/refresh` `/strength` `/affect` `/status` `/save` `/quit`.  
Collapse → `[collapse guard]` banner + hooks-off retry or safe fallback.

### Emotion Microscope API

```bash
pip install fastapi uvicorn
python run_microscope.py
# POST /chat  {"message": "...", "session_id": "demo"}
# GET  /health/{session_id}
# GET  /state/{session_id}
# POST /reset/{session_id}
```

### React web chat

```bash
# Dev: API on :8765 + Vite on :5173
python run_microscope.py
cd web && npm install && npm run dev

# Prod: GPU API + static SPA on Modal
cd web && npm run build && cd ..
python -m modal deploy run_web_serve.py
```

See [`web/README.md`](web/README.md).

---

## Training & evaluation

```bash
# M1 stack (encoder + SNN; gate separately)
python -m modal run train_m1.py
python -m modal run train_gate.py --max-samples 500 --epochs 2   # Gate v4.0

# Behavioral verification bundle
python scripts/run_behavioral_verification.py --skip-train

# Individual benchmarks
python -m modal run benchmark_phase4_extended.py
python -m modal run benchmark_phase_chat_ab.py --max-new-tokens 64
python -m modal run benchmark_phase_scenarios.py --max-new-tokens 64
python -m modal run benchmark_phase_chat_soak.py   # pending GPU sign-off

# Infrastructure (still valid)
python -m modal run benchmark_phase1a.py           # W4 weight VRAM / throughput
python -m modal run benchmark_phase1b.py           # HF QuantizedDynamicCache KV
python -m modal run benchmark_phase1b_vllm.py      # vLLM auto vs fp8 KV
```

Local tests (no GPU required for most):

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/ -q
```

---

## Project layout

| Path | Role |
|------|------|
| `src/affective/` | Encoder, lexicon, dynamics, coupling, ED dataset |
| `src/brain/` | LIF amygdala (Adam + BPTT + surrogate gradients), checkpoints |
| `src/train/` | Encoder / SNN / gate training (listener CE) |
| `src/chat/` | `ChatEngine`, session metrics schema v2, collapse guard |
| `src/serve/` | Microscope FastAPI |
| `src/benchmark/` | Phase 4 metrics, phenotype, scenarios, holdout collapse |
| `src/llm/` | W4 loader, hooks, KV / vLLM benchmarks |
| `data/scenarios/` | 29 holdout multi-turn scripts (never in train) |
| `data/lexicon/` | 32-d emotion prototypes |
| `web/` | React (Vite) chat UI |
| `docs/` | Results, benchmarks, plans, verification log |

---

## Documentation map

| Doc | Contents |
|-----|----------|
| [`docs/results.md`](docs/results.md) | Training metrics, collapse saga, Gate v3.1 findings |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Reproduction commands + metric definitions |
| [`docs/verification_session.md`](docs/verification_session.md) | Post-M1 verification log + milestone status |
| [`docs/chat_hardening_plan.md`](docs/chat_hardening_plan.md) | Interactive chat hardening checklist |
| [`docs/teaching_ai_emotion_plan.md`](docs/teaching_ai_emotion_plan.md) | Research / implementation plan |
| [`docs/kv_cache_and_quantization.md`](docs/kv_cache_and_quantization.md) | W4 weights vs KV (HF INT8/4, vLLM FP8) |
| [`data/README.md`](data/README.md) | Data layout, claims, chat quick start |

---

## Quantization (do not conflate)

| Component | Method |
|-----------|--------|
| **Weights** | bitsandbytes NF4 (`load_in_4bit=True`) — Phase 1a |
| **KV (hooks path)** | HF `QuantizedDynamicCache` INT8/INT4 — Phase 1b |
| **KV (serving)** | vLLM `kv_cache_dtype=auto` vs `fp8` — Phase 1b |

Phase 1a does **not** quantize the KV cache.

---

## Licenses

- **Llama 3.2:** Meta community license (gated on Hugging Face)
- **EmpatheticDialogues / TRIBEv2:** CC-BY-NC-4.0 (non-commercial)
- **Holdout scenarios:** synthetic templates in-repo (not derived from ED utterances)
