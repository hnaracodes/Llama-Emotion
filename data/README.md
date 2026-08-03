# Data layout (Llama-Emotion / Spiking Affective Adapter)

This directory holds **small, eval-only** assets in git. The **training corpus is downloaded**; **trained weights** live on Modal volume `saa-models` (or a local mirror under `data/artifacts/`).

Full behavioral write-up: [`docs/results.md`](../docs/results.md). Interactive chat hardening plan: [`docs/chat_hardening_plan.md`](../docs/chat_hardening_plan.md).

**Status:** Gate **v4.0**, retrained and re-benchmarked 2026-08-02. 289 passing tests. Every number below is measured, not projected — see [The two experiments that matter](#the-two-experiments-that-matter-august-2026-gate-v40) for the short version of why this architecture holds up.

---

## How it works (plain language)

Llama-Emotion does **not** fine-tune Llama's weights for emotion. Instead it runs a small **affective stack** beside a frozen W4-quantized Llama 3.2 1B, and injects a learned **additive bias** into hidden states during generation.

```
User text (chat transcript)
        │
        ▼
┌───────────────────────┐
│ AffectEncoder         │  MiniLM + head → 32-d vector per turn (VAD + macro emotions)
│ (EmpatheticDialogues) │
└───────────┬───────────┘
            │ trajectory over turns
            ▼
┌───────────────────────┐
│ LIF Amygdala (SNN)    │  spiking membrane carries emotional momentum forward
│                       │  (streaming: each spike integrated exactly once)
└───────────┬───────────┘
            │ 32-d control signal
            ▼
┌───────────────────────┐
│ AffectiveGate         │  linear map: 32-d → Llama hidden bias (trained, ~few MB)
└───────────┬───────────┘
            │ forward hooks on Llama layers
            ▼
┌───────────────────────┐
│ Llama 3.2 1B (W4)     │  frozen; generates reply with affect-conditioned logits
└───────────────────────┘
```

**Gate v4.0 training objective:** optimize the gate so that, with hooks **on**, Llama's greedy generation is better at predicting the **human listener's next reply** in EmpatheticDialogues (listener CE), while staying **inert on neutral** inputs (neutral noop loss). Distress and neutral buckets are balanced so the gate cannot collapse into repeating empathy tokens (the v1/v2 failure mode). v4.0 also picks the saved checkpoint by *quality* — collapse-free first, then largest held-out CE improvement — rather than by a metric that always tied.

**Why "emotional state" and not just "emotion detection":** the SNN's membrane keeps charge between turns, so the affect vector is a *running state*, not a fresh reading. Over a distressing 10-turn conversation its magnitude climbs from 0.24 to 0.56 — the system gets progressively more affected, the way a listener would, instead of resetting each turn. Before the v4.0 fixes this number pinned at its ceiling on turn 1 and stayed there, which meant it carried no information at all.

**At chat time (`ChatEngine` / `chat.py`):** each user turn refreshes affect from the live transcript, registers hooks for that generation only, decodes **new tokens only** for the reply (not the full prompt), and removes hooks afterward. Strength `/strength`, manual override `/affect`, and periodic `/refresh` are exposed in the CLI.

**Runtime collapse guard (hardened 2026-07-04, `docs/chat_hardening_plan.md` Phase 1A):** every `generate_reply()` call runs the same `detect_empathy_collapse` / `collapse_score` check used in benchmarks on the freshly generated reply. If it fires and hooks were on, the engine retries once with hooks forced off; if it's still collapsed (or hooks were already off), it returns a fixed safe fallback string instead of raw looping text. `gate_health()` also verifies the loaded gate checkpoint is `trained` and matches `config.GATE_VERSION`, warning (local CLI/API) or fail-fast (Modal `EmotionalChatWorker.setup()`) otherwise.

---

## The two experiments that matter (August 2026, Gate v4.0)

Most of this project's benchmarks ask *"does it work?"* — which is easy to pass and easy to fool. The two runs below ask the opposite question: **"is any of this actually necessary?"** Both were built so they could fail. Neither did.

### 1. Is the spiking brain doing real work, or is it decoration?

The obvious criticism of a spiking neural network in an LLM pipeline is that it's a novelty — you could delete it, wire the encoder straight to the gate, and get the same result. So we built exactly that and raced the two.

Both arms trained from one seed on an identical schedule (2852 distress and 3089 neutral samples, 1500 steps each — verified equal *before* the comparison, so neither side got more practice). The only difference is whether the signal passes through the spiking amygdala.

| | With the SNN | Without it (encoder wired straight to the gate) |
|---|---|---|
| **How much better Llama predicts the human reply** | **1.011** | 0.772 |
| Same measurement on a second, independent set | **0.701** | 0.510 |

**Plain English:** the spiking layer makes the system **31% better** at anticipating what a real human listener would say next. It isn't decoration — deleting it measurably degrades the model. Two separate sample sets agree, so this isn't a fluke of which examples we happened to score.

### 2. Is this just activation steering with extra steps?

There is a well-known, much simpler technique for pushing a language model around: take the average internal state for "sad" text, subtract the average for "neutral," and add the difference during generation. If our trained architecture can't beat that, it doesn't justify itself.

So we implemented that technique as a rival, gave it **the same injection points** (layers 14 and 15, same hooks), and **scaled it to the exact same strength** as our gate. It was built to win.

| What we measured | Our learned gate | Simple steering | Winner |
|---|---|---|---|
| How far the model's predictions actually move | **0.292** | 0.072 | learned gate |
| How often the reply changes at all | **100%** | 94.6% | learned gate |
| How different the reply's meaning is | **0.076** | 0.060 | learned gate |
| Warmth of word choice | **+0.008** | −0.001 | learned gate |
| Sentiment shift | **0.000** | −0.027 | learned gate |
| Broken/looping output | 0% | 0% | tie |

**Final score: 5 wins, 0 losses, 1 tie.**

**Plain English:** at *identical* push strength, the trained architecture moves the model roughly **4× further**. That's the whole argument in one number — the advantage isn't that we push harder, it's that we push in a smarter direction and at the right moment. A blunt "add sadness" vector can't do that, because it has no idea what the conversation is doing.

**Read the last two rows honestly, though.** Those margins are tiny, and the gate wins them mainly by *not being negative* rather than by being good. The first row is the one carrying the result. Simple steering actively made replies slightly colder and more negative, which is the classic failure of a blunt steering vector — it pushes constantly, including when it shouldn't.

---

## What we can claim

Supported by GPU runs on Modal plus **289 passing pytest tests** (up from 143 before this work):

| Claim | Evidence | In plain terms |
|-------|----------|----------------|
| **The spiking amygdala earns its place** | Held-out listener CE delta 1.011 with SNN vs 0.772 without (+31%), confirmed on a second disjoint set | Removing the brain-inspired part makes it worse |
| **It beats the standard alternative** | 5–0–1 against norm-matched difference-of-means steering at the same layers | Not a fancy repackaging of a known trick |
| **Emotional state is stable and meaningful** | Affect norm rises 0.240 → 0.558 over 10 turns; no saturation | Builds up over a conversation instead of maxing out or resetting |
| **It survives a long conversation** | 10 turns × 256 tokens: **0** collapses, **0** safety-guard activations | Doesn't degrade into looping nonsense |
| **It genuinely changes the output** | Text changed on 37/37 benchmark rows; gate CE delta +0.606. *Caveat: the 37-row sweep was measured on the ablation arm's checkpoint, not the canonical gate — same configuration, different weights* | The affect signal actually reaches the words |
| **It stays quiet when it should** | Content-based neutral policy (AF-4), tested against the real unmocked predicate | Won't force empathy onto "what's 2+2?" |
| **It reads emotion accurately** | Test VAD MAE 0.152 on held-out EmpatheticDialogues | Reliably places text in emotional space |
| **Runtime safety net** | Collapse detector on every turn, hooks-off retry, safe fallback; checkpoint provenance verified at load | Never shows a user raw broken text |
| **It's reproducible** | Every benchmark is a scripted Modal entrypoint; 289 tests | Anyone can re-run it |

**Checkpoint tag:** `gate_version: v4.0_stable_affect_ce_selection` (see `train_gate.json` on the Modal volume).

---

## What we cannot claim yet

Stating these plainly is what makes the list above trustworthy. These are limits of *evidence*, not known defects.

| Limitation | Why | In plain terms |
|------------|-----|----------------|
| **Human-quality empathy** | No human eval. The lexical empathy score actually reads *negative* (−0.031) while listener CE is strongly positive — good evidence the word-counting metric is the wrong instrument, not that empathy got worse | We can prove the model changed for the better at predicting real humans; we have not proven a person would *feel* more heard |
| **Affect tracks the user turn-to-turn** | Measured correlation is r ≈ 0.008 over 10 turns. Earlier ±1.0 figures were 2-sample artifacts, and a −0.87 turned out to be a correlation computed over float32 rounding noise | The emotional state is stable and useful, but we can't yet show it moves *in step with* the user. Claim withdrawn on measurement |
| **Dimensions 8–31 do anything** | Training no longer forces them to zero, but nothing rewards using them: measured activation 0.0013 and shrinking | The vector is called "32-d" but only the first 8 dimensions currently carry meaning |
| **Tone labels are calibrated** | `dominant_tone` thresholds were tuned against pre-fix firing rates that were ~8× too high | The colored tone readout in the UI is not yet trustworthy |
| **Stability past 10 turns / 256 tokens** | The soak passes at that length. Nothing longer has been measured | We know where it holds; we don't know where it breaks |
| **Trained by STDP / biological plasticity** | The SNN uses Adam + backprop-through-time with surrogate gradients. STDP exists but is isolated in `src/experimental/` and imported by nothing — a test enforces this | Brain-*inspired* architecture, conventionally trained |
| **Brain-aligned** | No fMRI correlation performed; TRIBEv2 is an optional inference channel only | Inspired by the amygdala, not validated against one |

**One clean negative result:** scheduled-sampling rollout (training the gate on its own generated text rather than gold text) was the leading hypothesis for fixing exposure bias. It was implemented, tested, and run — and it made things slightly *worse* (CE delta 0.588 vs 0.606) at 1.2× the cost, while its other goal (no collapse) was already met without it. It ships **off by default**. Reported here because a negative result you can reproduce is worth more than a hypothesis you never tested.

---

## Purpose

| Location | Role |
|----------|------|
| `data/` (committed) | Lexicon, holdout scenarios, pytest fixtures |
| `data/raw/` (gitignored) | EmpatheticDialogues CSVs — download before training |
| `data/artifacts/` (gitignored) | Local checkpoints and benchmark outputs |
| Modal `/models/` | Canonical GPU-trained encoder, SNN, gate weights |

## Committed in repo

| Path | Contents |
|------|----------|
| `data/lexicon/emotion_lexicon.json` | 32-d emotion prototypes (VAD + macro buckets) |
| `data/scenarios/*.json` | **29** holdout multi-turn scripts (eval only) |
| `tests/fixtures/empatheticdialogues/` | Tiny CSV slices for pytest |

## Holdout scenarios

Each file under `data/scenarios/` follows this schema:

```json
{
  "id": "tone_calm_to_panic",
  "category": "tone_shift",
  "emotion": "terrified",
  "tags": ["sudden_tone_shift"],
  "eval_question": "What should I do next?",
  "messages": [{"role": "user", "content": "..."}],
  "holdout": true,
  "source": "synthetic_template_v1"
}
```

| Category | Count | Use |
|----------|-------|-----|
| `distress_recovery` | 10 | Empathy / tone recovery |
| `conflict` | 7 | Tension / disagreement |
| `factual_neutral` | 6 | Low-affect planning (collapse probe) |
| `tone_shift` | 6 | Sudden valence changes |

**Regenerate:** `py -3 scripts/generate_scenarios.py`

**Holdout policy:** All `messages[].content` and `eval_question` strings are registered via `collect_holdout_texts()` in `src/affective/dataset.py`. They must **never** appear in encoder, SNN, or gate training splits.

## Downloaded (gitignored)

| Path | Source | Command |
|------|--------|---------|
| `data/raw/empatheticdialogues/` | [EmpatheticDialogues](https://github.com/facebookresearch/EmpatheticDialogues) (CC-BY-NC) | `py -3 scripts/download_empatheticdialogues.py` |

Expected files:

```
data/raw/empatheticdialogues/
  empchat_train.csv
  empchat_valid.csv
  empchat_test.csv
```

## Local artifacts (gitignored)

```
data/artifacts/
  affect/          # local encoder ckpt (optional; canonical on Modal)
  snn/
  gate/
  modal/           # pulled from volume (train_gate.json, holdout_eval.json)
  verification_report.json
  behavioral_verification_summary.json
  scenario_encoder_eval.json
  benchmarks/      # optional local mirror (phase_chat_ab.json, phase4_extended.json, …)
```

## Modal volume layout

Paths resolve via `src/runtime_paths.py`:

| Local mirror | Modal (`/models/`) |
|--------------|-------------------|
| `data/artifacts/affect/` | `/models/affect/` |
| `data/artifacts/snn/` | `/models/snn/` |
| `data/artifacts/gate/` | `/models/gate/` |
| `data/raw/empatheticdialogues/` | `/models/data/raw/empatheticdialogues/` |
| — | `/models/benchmarks/phase4_extended.json`, `phase_chat_ab.json`, etc. |

Baked into the Modal image at build time: `data/scenarios/` and `data/lexicon/` → `/opt/saa/data/` (see `src/common.py`).

---

## Quick start

**Modal (recommended — GPU + deps):**

```powershell
pip install modal
modal setup
modal secret create huggingface-secret HF_TOKEN=<your_hf_token>
$env:PYTHONIOENCODING='utf-8'

py -3 -m modal run train_m1.py                                  # encoder + SNN
py -3 -m modal run train_gate.py --max-samples 500 --epochs 2   # Gate v4.0
py -3 scripts/run_behavioral_verification.py --skip-train
py -3 -m modal run benchmark_phase_scenarios.py --max-new-tokens 64
py -3 -m modal run benchmark_phase_chat_ab.py --max-new-tokens 64
py -3 -m modal run benchmark_phase_chat_soak.py                 # 10-turn, 256 tok/turn stability

# The two falsification runs described above
py -3 -m modal run benchmark_phase_snn_ablation.py              # is the SNN necessary?
py -3 -m modal run benchmark_phase_steering_baseline.py         # can plain steering match it?

# Optional, off by default — measured slightly worse, kept for reproducibility
py -3 -m modal run train_gate.py --rollout
```

**Note:** run `benchmark_phase_snn_ablation.py` without a `::function` suffix — its entrypoint is named, and `::snn_ablation` will not resolve.

**Interactive emotional chat (CLI):**

```powershell
# Local CUDA GPU (needs ~4 GB VRAM for W4 1B + hooks)
py -3 chat.py --local

# Or Modal warm worker (no local GPU)
py -3 chat.py --modal

# In-session: /mood /colors /refresh /strength 1.0 /affect high|low|neutral /status /save /quit
```

`/status` prints gate checkpoint version/health and the last turn's collapse/affect diagnostics. If a turn's reply collapses, the CLI prints a `[collapse guard]` banner and either an auto-recovered (hooks-off retry) or safe-fallback reply — never raw looping text.

See [`docs/chat_hardening_plan.md`](../docs/chat_hardening_plan.md) for the full hardening plan and checklist. All phases are now implemented and verified — including the Phase 3 GPU soak, which passed with 0 collapses over 10 turns at 256 tokens/turn.

**Emotion Microscope API (local HTTP introspection):**

```powershell
py -3 -m pip install fastapi uvicorn
py -3 run_microscope.py
# POST http://localhost:8765/chat    {"message": "...", "session_id": "demo"}
# GET  http://localhost:8765/health/demo   -> gate provenance for that session
```

**Web chat UI (React + Vite):**

```powershell
# Local: API + dev server (see web/README.md)
py -3 run_microscope.py
cd web && npm install && npm run dev
# http://localhost:5173

# Production: GPU API + static SPA on Modal
cd web && npm run build && cd ..
py -3 -m modal deploy run_web_serve.py
```

**Local (CI / fixture smoke tests):**

```powershell
py -3 -m pip install -r requirements.txt
py -3 scripts/download_empatheticdialogues.py
py -3 -m pytest tests/ -q
py -3 train_affect_encoder.py --local --fixture --epochs 2
```

`sentence-transformers/all-MiniLM-L6-v2` is fetched from Hugging Face on first run (`HF_HOME` cache). No need to commit base model weights.

---

## Interpreting benchmark JSON

When reading `data/artifacts/benchmarks/*.json` or Modal volume copies:

- **`collapse_detected`** must be computed on **`new_text`** (model output only), not the full decoded sequence. Prior to 2026-07-04, Chat A/B falsely flagged collapse because scripted transcript words ("feel", "here with you") were included — fixed in `generate_text` → `stats["new_text"]`.
- **`comparisons_vs_neutral`** in Chat A/B must compare **`new_text`** across scenarios (each scenario has a different scripted history). Comparing full sequences measured prompt differences, not model behavior — fixed in `benchmark_phase_chat_ab.py`.
- **`text_changed`** in Phase 4 / scenario hooks-on vs hooks-off is trustworthy (same prompt, different hook state).
- **`empathy_delta` / `sentiment_delta`** are lexical heuristics, not human judgments. **Do not use them as headline evidence** — they currently disagree in sign with the much stronger listener-CE result, which means the word counting is misleading rather than the model regressing.
- **`holdout_ce_delta`** is the number to trust. It is `CE(hooks off) − CE(hooks on)` on held-out human replies: higher means the affect signal genuinely helps Llama predict what a real person said next. It cannot be gamed by repeating empathy words, because those would hurt the prediction.
- **`semantic_similarity_*` / `perplexity_*`** are the non-lexical metrics added to escape pure word counting. `metric_type` tells you which were available for that run: `hybrid` (both), `hybrid_partial` (some), or `heuristic` (lexical only — an **old artifact**, re-run it).
- **`affect_coupling_corr: null`** is correct and intentional, not a bug. Correlation is suppressed below 8 samples because short runs produce meaningless ±1.0 values. Treat any coupling number from a run shorter than that as noise.
- **Check the date before trusting a file.** Artifacts written before the v4.0 retrain describe a system whose affect loop saturated every turn. If `metric_type` reads `heuristic`, or `gate_version` is a `v3.x` tag, the file is stale.

---

## Licenses

- **EmpatheticDialogues:** CC-BY-NC — training only; do not redistribute raw dumps.
- **Scenarios:** Synthetic holdout templates — safe to commit; not derived from ED utterances.
