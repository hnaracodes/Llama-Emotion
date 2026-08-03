# Benchmarks — Spiking Affective Adapter

Reproduction commands and metric definitions for Phases 1–6.

## Prerequisites

```bash
# Use project .venv only — do not install deps globally
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt   # Windows
# .venv/bin/pip install -r requirements.txt     # macOS/Linux

modal secret create huggingface-secret HF_TOKEN=<token>
.venv\Scripts\pip install -r requirements-dev.txt   # includes pytest
.venv\Scripts\python.exe -m pytest tests/ -q
```

## Phase 1a — W4 NF4 weights

```bash
modal run benchmark_phase1a.py
modal run benchmark_phase1a.py --skip-fp16
```

| Metric | Description |
|--------|-------------|
| `peak_vram_gb` | `torch.cuda.max_memory_allocated()` during generation |
| `tokens_per_sec` | `new_tokens / elapsed_sec` |
| `vram_reduction_ratio` | FP16 peak / W4 peak (when FP16 baseline run) |

**Artifact:** `/artifacts/benchmarks/phase1a_w4.json` on Modal volume `saa-models`.

**Note:** bitsandbytes quantizes **weights** (NF4), not KV cache.

References:

- [Transformers bitsandbytes](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)
- [bitsandbytes quickstart](https://huggingface.co/docs/bitsandbytes/main/quickstart)

## Phase 1b — KV cache

### HF path (hook-compatible, light Modal image)

```bash
modal run benchmark_phase1b.py
modal run benchmark_phase1b.py --skip-8192
modal run benchmark_phase1b.py --seq-lens 512,2048,8192
```

Default HF live runs use `BENCHMARK_CONTEXT_LENGTHS` (**512, 2048, 8192**). The 8192 run stress-tests long-context KV; skip it for faster iteration.

| Metric | Description |
|--------|-------------|
| `analytic_kv_table` | Theoretical FP16 / INT8 / INT4 KV size vs `seq_len` |
| `hf_quantized_cache_benchmarks` | `QuantizedDynamicCache` INT8/INT4 vs `DynamicCache` FP16 |
| `modes.*.kv_storage_mb` | Stored K/V bytes (`cache_storage_bytes`; FP16 uses layer tensors) |
| `actual_seq_len` | Should match `target_seq_len` after prefill padding fix |

### vLLM serving path (Python 3.12, separate image)

```bash
modal run benchmark_phase1b_vllm.py
```

| Metric | Description |
|--------|-------------|
| `vllm_kv_benchmark.modes.auto_kv` | Baseline `kv_cache_dtype=auto` |
| `vllm_kv_benchmark.modes.fp8_kv` | FP8 KV cache (`kv_cache_dtype=fp8`) |

Run both and merge into one artifact:

```bash
modal run benchmark_phase1b.py && modal run benchmark_phase1b_vllm.py
```

**Code:** `src/llm/kv_cache.py`, `src/llm/kv_benchmark.py`

**Artifact:** `/artifacts/benchmarks/phase1b_kv.json`

**Guide:** [kv_cache_and_quantization.md](kv_cache_and_quantization.md)

### JSON schema note (breaking change from LMDeploy era)

| Old key | New key |
|---------|---------|
| `lmdeploy_kv_benchmark` | `vllm_kv_benchmark` |
| `policies.int8_kv` / `int4_kv` | `modes.fp8_kv` |
| `quant_policy` | `kv_cache_dtype` |

References:

- [vLLM Quantized KV Cache](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)
- [KVQuant](https://github.com/SqueezeAILab/KVQuant)

## Phase 2–3 — Affective + SNN

```bash
modal run train_snn.py --max-samples 500 --epochs 2
```

> Earlier revisions of this page documented `--stub` and `--stdp-steps` flags.
> Neither has ever existed on `train_snn.py`; its entrypoint accepts only
> `max_samples` and `epochs`. STDP is not in the trained path at all — see
> Phase 5 below.

| Metric | Description |
|--------|-------------|
| `spike_sparsity` | Fraction of timesteps with any spike |
| `mean_firing_rate` | SNN output layer activity |
| `affective_vector` | 32-d float32 state |

**Artifacts:** `/artifacts/snn/*.npy`, `amygdala.pt`, `train_snn.json`

## Phase 4 — Hybrid modulation

```bash
modal run run_hybrid.py --strength 1.0
```

| Metric | Description |
|--------|-------------|
| `conditions.neutral` | Generation with zero affective vector |
| `conditions.high_affect` | Generation with amplified TRIBEv2/SNN vector |
| `generated_preview` | Compare text shifts between conditions |

**Artifact:** `/artifacts/benchmarks/phase4_hybrid.json`

## Phase 4 extended — Strength sweep, logit KL, multi-prompt ablation

```bash
modal run benchmark_phase4_extended.py
modal run benchmark_phase4_extended.py --strengths 0,1,2,4
modal run benchmark_phase4_extended.py --skip-strength-sweep
```

| Metric | Description |
|--------|-------------|
| `strength_sweep[]` | Same prompt at `strength ∈ PHASE4_STRENGTH_SWEEP` with high affect vector |
| `strength_sweep[].logit_kl_*` | KL divergence at last prompt token (neutral vs high vector) |
| `prompt_ablation[]` | Per-prompt neutral vs high_affect vs hooks-off ablation |
| `neutral_vs_high_affect` | `text_changed`, lexical empathy/sentiment deltas, embedding cosine distance |
| `hooks_effect` | high vector with hooks on vs hooks off |
| `summary.fraction_text_changed` | Share of prompts where neutral ≠ high_affect text |

**Artifact:** `/artifacts/benchmarks/phase4_extended.json`

**Code:** `src/benchmark/affect_metrics.py`, `src/benchmark/hybrid_runner.py`

## Phase chat A/B — Transcript-conditioned affect

```bash
modal run benchmark_phase_chat_ab.py
```

| Metric | Description |
|--------|-------------|
| `scenarios.*.traits` | Affect traits from distress / neutral / hopeful transcripts |
| `scenarios.*.generation` | Reply to fixed user question under scenario affect |
| `scenarios.*.generation.collapse_detected` | Empathy-token repetition collapse (gate holdout heuristic) |
| `comparisons_vs_neutral` | Lexical + embedding deltas vs neutral transcript baseline |
| `distress_vs_hopeful` | Mood-arc comparison (same opening, different closing turn) |

**Artifact:** `/artifacts/benchmarks/phase_chat_ab.json`

**Config:** `CHAT_AB_TRANSCRIPTS`, `CHAT_AB_USER_QUESTION` in `src/config.py`

## Holdout scenarios — multi-turn eval

```bash
modal run benchmark_phase_scenarios.py --max-new-tokens 64
modal run benchmark_phase_scenarios.py --scenario-ids tone_calm_to_panic,factual_week_planning
```

| Metric | Description |
|--------|-------------|
| `scenarios.*.collapse_detected` | Hooks-on generation collapsed to empathy-token loops |
| `scientific` | `true` when holdout scripts + trained checkpoints used |

**Artifact:** `/models/benchmarks/phase_scenarios.json` · Scripts in `data/scenarios/` (29 holdout JSON files).

## M2 — SNN membrane carryover (interactive chat)

| Policy | Behavior |
|--------|----------|
| Chat / Microscope | `snn_mem_state` threads across `refresh_affect` turns |
| Phase 4 / scenario benchmarks | Fresh membrane per eval row (default) |
| Reset | New session, `/reset`, or `AFFECT_MEMBRANE_RESET_TURNS` (32) exceeded |

**Code:** `src/brain/lif_network.py`, `src/chat/session.py`, `src/chat/engine.py`

## M3 — Emotion Microscope API

```bash
py -3 run_microscope.py
# POST /chat  {"message": "...", "session_id": "demo"}
# GET  /state/demo
# POST /reset/demo
```

| Endpoint | Description |
|----------|-------------|
| `POST /chat` | Reply + affect introspection (one `ChatEngine` per `session_id`) |
| `GET /state/{session_id}` | Current vector, trajectory, tone |
| `POST /reset/{session_id}` | Clear session + membrane |

**Code:** `src/serve/microscope_api.py`, `src/chat/engine.py` (`return_introspection`)

## Gate v4 training (listener CE + CE-selected checkpoints)

```bash
$env:PYTHONIOENCODING='utf-8'   # Windows console
py -3 -m modal run train_gate.py --max-samples 500 --epochs 2
py -3 -m modal run train_gate.py --max-samples 500 --epochs 2 --no-use-snn   # T5 ablation arm
py -3 -m modal run train_gate.py --max-samples 100 --epochs 2 --rollout      # T10 scheduled sampling
```

`--rollout` requires `--epochs 2` or more and refuses `--epochs 1`: the ramp is zero for
every epoch when `epochs <= GATE_ROLLOUT_START_EPOCH`, so a 1-epoch run would be pure
teacher forcing while appearing to honour the flag.

| Metric | Description |
|--------|-------------|
| `gate_version` | `v4.0_stable_affect_ce_selection` |
| `distress_samples` / `neutral_samples` | Balanced batch pools |
| `holdout_history[].max_collapse_score` | **Hard gate** — any eval `> 0.0` is never selected |
| `holdout_history[].holdout_ce_delta` | `CE(hooks off) − CE(hooks on)`; higher is better, breaks ties among collapse-free evals. `None` = unmeasurable, never `0.0` |
| `holdout_history[].holdout_ce_samples` | How many of `GATE_HOLDOUT_CE_SAMPLES` actually scored |
| `best_holdout_ce_delta` / `checkpoint_selected` | `checkpoint_selected: false` means **every** eval collapsed and no gate was saved |
| `use_snn` / `gate_arm` | Which T5 arm produced this checkpoint |
| `history[].rollout_ratio` | T10 schedule for that epoch; `[0.0, 0.5]` at 2 epochs, `[0.0, 0.25, 0.5]` at 3 |
| `history[].rollout_attempted` / `rollout_steps` | Steps that rolled the coin vs actually rolled out |
| `history[].rollout_fallbacks` | Keyed by reason — why `rollout_steps < rollout_attempted` (usually a gold reply too short to leave a scorable tail) |
| `history[].rollout_eos_early` | Model sampled EOS during the prefix |
| `rollout` (top level) / `rollout_enabled` (checkpoint) | Schedule config and provenance |
| `history[].loss` | Listener CE + distress margin or neutral noop + noop reg |

After a rollout smoke run, verify `history[1]["rollout_ratio"] == 0.5` and
`rollout_steps > 0` — otherwise the run measured nothing. Rollout costs roughly **2×**
overall at the default schedule (~5× per rolled-out step).

**Training path:** encoder → SNN (`build_gate_affect_vector`) → teacher-forced CE on human listener reply.
With `use_snn=False` the amygdala is skipped entirely and the encoder's norm-clipped last
vector feeds the gate directly.

Selection knobs live in `src/config.py`: `GATE_HOLDOUT_CE_SAMPLES` (16) and
`GATE_HOLDOUT_CE_SEED` (1234). The CE term costs 32 extra forwards per eval; drop the
sample count to ~10 if the L4 timeout bites.

**Code:** [`src/train/gate.py`](src/train/gate.py), [`src/train/gate_loss.py`](src/train/gate_loss.py), [`src/train/gate_vector.py`](src/train/gate_vector.py)

**Artifacts:** `/models/gate/affect_gate.pt`, `train_gate.json`, `holdout_eval.json`

## Gate v2 training (superseded)

```bash
py -3 -m modal run train_gate.py --max-samples 500 --epochs 3
```

| Metric | Description |
|--------|-------------|
| `gate_version` | `v2_contrastive` |
| `holdout_history[]` | Periodic collapse checks; `stopped_early` on 2 consecutive collapses |
| `history[].loss` | Contrastive + repetition + noop regularizer |

**Artifacts:** `/models/gate/affect_gate.pt`, `train_gate.json`, `holdout_eval.json`

## Phase 5 — STDP (not implemented; not in the trained path)

**There is no runnable STDP phase.** This section previously described
`train_snn.py --stdp-steps N` producing `stdp_log[].delta_norm` in
`train_snn.json`. No such flag, no such log, and no training code path ever
called the STDP implementation.

The amygdala is trained with **Adam + BPTT + surrogate gradients**, not local
plasticity. The pair-based STDP implementation is real and tested but lives in
`src/experimental/stdp.py`, imported by nothing outside its own test
(NEXT_STEPS.md T14). `tests/test_stdp.py` enforces that isolation so the
"brain-inspired" framing cannot quietly drift into "trained by STDP."

Wiring it in as online adaptation during chat is proposed as NEXT_STEPS R4 and
would need a frozen-SNN control to mean anything.

## SNN ablation (does the amygdala earn its place?)

```bash
modal run benchmark_phase_snn_ablation.py --max-samples 100 --epochs 1  # smoke
modal run benchmark_phase_snn_ablation.py                                # full
modal run benchmark_phase_snn_ablation.py --no-train                     # reuse arms
```

> Use the bare form. An explicit `name=` on the decorator registers as
> `app.snn_ablation`, so `::snn_ablation` does **not** resolve — it would have to be
> `::main` or `::app.snn_ablation`. The bare form picks the module's own entrypoint at
> top priority and is what the other scripts here use.

Trains two gates from one shared seed — `with_snn` (encoder → SNN → gate) and `no_snn`
(encoder → gate) — into separate `gate/ablation_<arm>/` directories, then evaluates both.

| Block | What it compares |
|-------|------------------|
| Phase 4 prompt ablation | Logit KL, generation deltas |
| Chat A/B | Transcript-conditioned replies |
| Holdout scenarios | All 29 scripts |
| CE delta | Held-out listener CE, on a set **disjoint** from T4's selection set |

The disjointness matters: scoring on the set T4 selected against would report a number
biased upward by that selection. The selection-set value is reported separately for
continuity with `train_gate.json`.

~2–2.5 h L4 wall clock for both arms (~$2). Before trusting the comparison, confirm from
the output JSON that `schedule_len`, `distress_samples`, `neutral_samples` and
`total_steps` agree across arms — per-epoch losses will differ, that being the effect
under measurement.

**Status: not yet run.** Only meaningful after the T2/T7/T11 retrain cascade, since both
arms would otherwise train against invalidated encoder/SNN checkpoints.

**Code:** [`benchmark_phase_snn_ablation.py`](../benchmark_phase_snn_ablation.py)

## Steering baseline (does the architecture beat plain activation steering?)

```bash
py -3 -m modal run benchmark_phase_steering_baseline.py --samples 20 --max-scenarios 4  # smoke
py -3 -m modal run benchmark_phase_steering_baseline.py                                  # full
```

Compares the trained gate against **difference-of-means activation steering** — the
standard cheap technique — across Phase 4 extended, chat A/B, and all 29 holdout
scenarios.

The control is built to be able to win: per-layer steering vectors (not one averaged
vector), the same `register_affective_hooks` path, the same layers, the same hook
strength, the same modulate decision, and a norm scaled to the trained gate's own mean
output norm on the same contexts. The only thing it lacks is a time-course, which is the
hypothesis under test.

| Field | Meaning |
|-------|---------|
| `config.gate_mean_output_norm` | Norm target the control was scaled to |
| `collapse_rate` | **Lower is better**; never traded off against lexical scores |
| `primary_beats_control` | Plain win tally — reads `false` if the gate doesn't distinguish itself |
| `responds_to_affect` | `false` for the control arm by construction (positive control on the comparison) |
| `scientific` | `false` if encoder/amygdala/gate is random-init — a random gate makes the norm target meaningless |

Exact ties count as a win for neither arm. Requires the EmpatheticDialogues CSVs on the
volume; the control is built from the `train` split with the existing holdout filtering,
so no scenario or Phase 4 prompt leaks into the steering vector.

~10–15 min on an L4, roughly $0.15–0.25. **Status: not yet run.**

> If the baseline wins, the contribution is the affect **dynamics**, not the gate. That is
> a publishable finding either way.

**Code:** [`benchmark_phase_steering_baseline.py`](../benchmark_phase_steering_baseline.py),
[`src/benchmark/steering_baseline.py`](../src/benchmark/steering_baseline.py)

## A note on Modal entrypoints

All root scripts share one `src.common.app`, and Modal derives an entrypoint's tag from
the decorated function's name. Every root script here defines `main`, so a bare
`@app.local_entrypoint()` registers the tag `"main"` and collides with every other script
the moment two are imported into one process.

**Always pass an explicit name:** `@app.local_entrypoint(name="my_benchmark")`.
`tests/test_modal_entrypoints.py` enforces this. Invocation is unaffected —
`modal run script.py` still resolves the module's own entrypoint, and
`modal run script.py::my_benchmark` works too.

## Phase 6 — Summary table

| Phase | VRAM | Throughput | Affective ablation |
|-------|------|------------|-------------------|
| 1a | Yes | Yes | — |
| 1b | KV analytic + HF + vLLM | vLLM latency | — |
| 4 | Yes (W4) | Yes | neutral vs high_affect |
| 4 ext | Yes (W4) | Yes | strength sweep, logit KL, multi-prompt, hooks off |
| chat A/B | Yes (W4) | Yes | transcript scenarios vs neutral |
| SNN ablation | Yes (W4) | — | with_snn vs no_snn (not yet run) |
| Steering baseline | Yes (W4) | — | learned gate vs difference-of-means (not yet run) |
| 3/5 | — | SNN latency | firing rate stats |

## Local unit tests (no GPU)

```bash
pytest tests/ -q
```
