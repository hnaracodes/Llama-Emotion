# Llama-Emotion (Spiking Affective Adapter)

Research system that teaches a **frozen** Llama 3.2 1B to respond with affect-conditioned language — without fine-tuning the LLM. A small trainable stack (text encoder → spiking amygdala → affective gate) injects a learned bias into Llama hidden states during generation.

> **Public framing:** *Brain-inspired spiking affective adapter trained on emotional dialogue and validated by measurable shifts in a frozen Llama — not a digital clone of the human amygdala.*

The root README previously described an early TRIBEv2 → SNN → Llama prototype. The shipped product is further along: **EmpatheticDialogues-supervised Gate v3.1**, collapse-hardened interactive chat (CLI + React web), Microscope API, and documented behavioral benchmarks. Full write-ups live in [`docs/`](docs/) and [`data/README.md`](data/README.md).

---

## Current state (July 2026)

| Layer | Status | Notes |
|-------|--------|-------|
| **W4 Llama 3.2 1B** | Done | Frozen NF4 weights (bitsandbytes); ~4 GB VRAM class for chat |
| **Affect encoder** | Trained | Hybrid MiniLM-L6-v2 + MLP → 32-d; test VAD MAE **0.160** |
| **LIF amygdala (SNN)** | Trained | Spike path reconstructs lexicon targets; membrane carryover in chat (M2) |
| **Affective gate** | **v3.1** | Listener CE + neutral noop; tag `v3.1_listener_ce_hardened` |
| **Interactive chat** | Done | CLI (`chat.py`), Modal worker, runtime collapse guard |
| **Emotion Microscope API** | Done | FastAPI `/chat`, `/state`, `/reset`, `/health` |
| **React web UI** | Done | Vite SPA + Modal deploy (`run_web_serve.py`) |
| **Holdout scenarios** | Done | 29 eval-only scripts in `data/scenarios/` |
| **Behavioral verification** | Done | Phase 4, chat A/B, scenarios — collapse-free on Modal |
| **10-turn chat soak (256 tok)** | Script ready | `benchmark_phase_chat_soak.py` **not yet run on GPU** |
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

**Neutral policy (AF-4):** hooks **off** when `‖affect‖ ≈ 0` — not “zero vector through a trained bias.”

**Supervision (v1):** EmpatheticDialogues emotion labels → fixed **lexicon prototypes** (VAD + macro buckets), **not** human continuous ratings and **not** TRIBEv2/fMRI. TRIBEv2 remains an optional inference channel only.

---

## What we can verify (supported claims)

Evidence from Modal runs + unit tests after Gate v3.1 hardening and collapse-detector fixes ([`docs/results.md`](docs/results.md), [`data/README.md`](data/README.md)):

| Claim | Evidence |
|-------|----------|
| Encoder maps text to lexicon VAD geometry | Test VAD MAE **0.160** (held-out EmpatheticDialogues) |
| Trained stack modulates short-form generation | Phase 4: text changed **5/5**, mean logit KL **0.312**, empathy_delta **+0.037** |
| Neutral baseline is honest | Hooks-off for neutral (AF-4) in chat + Phase 4 |
| Gate training holdout is collapse-free | 500×2: `collapse_score: 0.0`, `any_collapse: false` from step 550+ |
| Gate is not inert | Holdout `text_changed` + non-zero `gate_output_norm`; Phase 4 `fraction_text_changed ≥ 0.8` |
| Chat A/B is collapse-free with real modulation | distress / neutral / hopeful: all `collapse_detected: false`; distress/hopeful differ from neutral (`text_changed`, empathy deltas ≈ +0.25) |
| Scenario holdout is collapse-free | Hooks-on generation checked on **generated text only** (`stats["new_text"]`) |
| Runtime chat has a safety net | Collapse detector → hooks-off retry → safe fallback; gate health at load |
| Unit/integration suite is green | **143 tests** pass (commit `c4f9aa8`); CUDA-only / unimplemented modules may skip |

### Success criteria (benchmarks for “green”)

| Benchmark | Target | Status |
|-----------|--------|--------|
| Phase 4 extended | `fraction_text_changed` ≥ 0.8, mean KL > 0.05, phenotype empathy_delta ≥ 0 | **Met** (post v3.1) |
| Chat A/B | No empathy-token run-length collapse; coherent previews; distress ≠ neutral | **Met** (after detector fix) |
| Holdout scenarios | `collapse_detected: false` on hooks-on; factual prompts must not degrade into loops | **Met** for collapse; quality still lexical/heuristic |
| Chat soak (10 turns × 256 tokens) | `summary.passed == true`, 0 collapses | **Pending** GPU run |
| pytest | Chat / gate / collapse / microscope coverage green | **Met** (143 pass at hardening commit) |

---

## What we cannot claim yet

| Limitation | Why |
|------------|-----|
| **Human-quality empathy** | Metrics are lexical/embedding heuristics — no human eval |
| **Accurate emotion detection** | Targets are lexicon prototypes from coarse labels, not ratings |
| **“Brain-aligned” / amygdala clone** | Architecture is brain-*inspired*; no fMRI correlation in v1 |
| **SNN improves quality beyond encoder** | Encoder+SNN vs encoder-only ablation not published as decisive |
| **Long-session stability at 256 tokens/turn** | Soak script exists; **no empirical Modal result yet** |
| **Teacher-forcing ≡ rollout** | Gate trains on gold listener tokens; inference samples its own (exposure bias) |

### Historical failure mode (fixed)

Gate **v1** (empathy-token logprob) and **v2** (contrastive) **collapsed** on multi-turn holdouts into `feel`/`sorry` loops. Lexical `empathy_delta` looked good while quality failed. **Gate v3 / v3.1** (listener CE + neutral noop + training audits) + collapse detection on `new_text` only resolved that in the published benchmarks.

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
python -m modal run train_gate.py --max-samples 500 --epochs 2   # Gate v3.1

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
| `src/brain/` | LIF amygdala, STDP, checkpoints |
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
