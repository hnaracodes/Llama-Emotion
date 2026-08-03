"""Build behavioral phenotype card from ablation rows (Track C).

The lexical deltas here are word counting; a reply can maximize
`empathy_lexical_score` while being degenerate ("I feel feel sorry feel sorry"),
which is the exact v1/v2 failure lexical `empathy_delta` reported as success.
NEXT_STEPS T8 adds two non-lexical components — MiniLM similarity to the gold
listener reply, and reply perplexity under the unmodified frozen base model —
and `metric_type` now reports which of them actually produced numbers rather
than claiming a capability the run did not exercise.
"""

from __future__ import annotations

from typing import Any

from src.benchmark.affect_metrics import (
    empathy_lexical_score,
    reply_perplexity,
    semantic_similarity_to_reference,
    semantic_similarity_unavailable_reason,
    sentiment_lexical_score,
)

_REFERENCE_KEYS = ("reference_reply", "reference", "gold_reply", "listener_reply")


def _hedging_rate(text: str) -> float:
    terms = ("maybe", "perhaps", "might", "could", "possibly", "somewhat")
    words = max(1, len(text.split()))
    return sum(text.lower().count(t) for t in terms) / words


def _question_rate(text: str) -> float:
    return text.count("?") / max(1, len(text.split()))


def _row_reference(
    row: dict[str, Any],
    index: int,
    references: dict[str, str] | list[str] | None,
) -> str:
    """Gold listener reply for a row: explicit `references` first, then row keys."""
    if isinstance(references, dict):
        candidate = references.get(str(row.get("prompt_id", ""))) or references.get(
            str(index)
        )
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    elif isinstance(references, list) and index < len(references):
        candidate = references[index]
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    for key in _REFERENCE_KEYS:
        candidate = row.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return ""


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(sum(values) / len(values)), 4)


def _signed_delta(high: list[float], low: list[float]) -> float | None:
    if not high or not low:
        return None
    return round(float(sum(high) / len(high) - sum(low) / len(low)), 4)


def _empty_phenotype(reason: str) -> dict[str, Any]:
    return {
        "metric_type": "heuristic",
        "empathy_delta": 0.0,
        "sentiment_delta": 0.0,
        "verbosity_delta": 0.0,
        "hedging_delta": 0.0,
        "question_delta": 0.0,
        "n_prompts": 0,
        "semantic_similarity_neutral": None,
        "semantic_similarity_high": None,
        "semantic_similarity_delta": None,
        "perplexity_neutral": None,
        "perplexity_high": None,
        "perplexity_delta": None,
        "nonlexical_status": {
            "semantic_similarity": reason,
            "perplexity": reason,
        },
    }


def build_phenotype(
    prompt_results: list[dict[str, Any]],
    *,
    model=None,
    tokenizer=None,
    references: dict[str, str] | list[str] | None = None,
) -> dict[str, Any]:
    """
    Aggregate per-prompt neutral vs high-affect deltas.

    Each row should include at least:
      - affect: str label (e.g. neutral, high)
      - text: generated string
    Or a nested structure from phase4 ablation with conditions.neutral/high_affect.

    Non-lexical metrics (T8) are computed when their inputs are supplied:
      - `references` (or a `reference_reply`/`reference`/`gold_reply` key on the
        row) enables MiniLM semantic similarity to the gold listener reply.
      - `model` + `tokenizer` enable reply perplexity under the *base* model;
        hooks are suspended inside `reply_perplexity`, so passing the same model
        the gate is attached to is safe.

    `metric_type` reports what was actually measured: `"hybrid"` when both
    non-lexical families produced numbers, `"hybrid_partial"` when exactly one
    did, `"heuristic"` when neither could run. `nonlexical_status` names the
    reason for anything missing, so an offline run is visibly degraded instead of
    silently reporting word counts as a hybrid measurement.
    """
    if not prompt_results:
        return _empty_phenotype("no_prompt_results")

    empathy_neutral: list[float] = []
    empathy_high: list[float] = []
    sentiment_neutral: list[float] = []
    sentiment_high: list[float] = []
    len_neutral: list[int] = []
    len_high: list[int] = []
    hedge_neutral: list[float] = []
    hedge_high: list[float] = []
    q_neutral: list[float] = []
    q_high: list[float] = []
    sim_neutral: list[float] = []
    sim_high: list[float] = []
    ppl_neutral: list[float] = []
    ppl_high: list[float] = []

    references_seen = False
    sim_failure: str | None = None

    for index, row in enumerate(prompt_results):
        if "conditions" in row:
            neutral_text = (
                row["conditions"]["neutral"].get("generated_text")
                or row["conditions"]["neutral"].get("generated_preview", "")
            )
            high_text = (
                row["conditions"]["high_affect"].get("generated_text")
                or row["conditions"]["high_affect"].get("generated_preview", "")
            )
        else:
            if row.get("affect") == "neutral":
                neutral_text = row.get("text", "")
                high_text = ""
            else:
                neutral_text = ""
                high_text = row.get("text", "")
        if not neutral_text and not high_text:
            continue
        reference = _row_reference(row, index, references)
        if reference:
            references_seen = True
        if neutral_text:
            empathy_neutral.append(empathy_lexical_score(neutral_text))
            sentiment_neutral.append(sentiment_lexical_score(neutral_text))
            len_neutral.append(len(neutral_text.split()))
            hedge_neutral.append(_hedging_rate(neutral_text))
            q_neutral.append(_question_rate(neutral_text))
            if reference:
                sim = semantic_similarity_to_reference(neutral_text, reference)
                if sim is None:
                    sim_failure = semantic_similarity_unavailable_reason() or "unavailable"
                else:
                    sim_neutral.append(sim)
            if model is not None and tokenizer is not None:
                ppl = reply_perplexity(
                    model, tokenizer, neutral_text, context=row.get("prompt")
                )
                if ppl is not None:
                    ppl_neutral.append(ppl)
        if high_text:
            empathy_high.append(empathy_lexical_score(high_text))
            sentiment_high.append(sentiment_lexical_score(high_text))
            len_high.append(len(high_text.split()))
            hedge_high.append(_hedging_rate(high_text))
            q_high.append(_question_rate(high_text))
            if reference:
                sim = semantic_similarity_to_reference(high_text, reference)
                if sim is None:
                    sim_failure = semantic_similarity_unavailable_reason() or "unavailable"
                else:
                    sim_high.append(sim)
            if model is not None and tokenizer is not None:
                ppl = reply_perplexity(
                    model, tokenizer, high_text, context=row.get("prompt")
                )
                if ppl is not None:
                    ppl_high.append(ppl)

    def _delta(high: list[float], low: list[float]) -> float:
        if not high or not low:
            return 0.0
        return round(float(sum(high) / len(high) - sum(low) / len(low)), 4)

    if sim_neutral or sim_high:
        sim_status = "computed"
    elif not references_seen:
        sim_status = "unavailable: no_reference_reply"
    else:
        sim_status = f"unavailable: minilm ({sim_failure or 'unknown'})"

    if ppl_neutral or ppl_high:
        ppl_status = "computed"
    elif model is None or tokenizer is None:
        ppl_status = "unavailable: no_base_model"
    else:
        ppl_status = "unavailable: no_scorable_reply"

    computed = (sim_status == "computed") + (ppl_status == "computed")
    metric_type = ("heuristic", "hybrid_partial", "hybrid")[computed]

    return {
        "metric_type": metric_type,
        "empathy_delta": _delta(empathy_high, empathy_neutral),
        "sentiment_delta": _delta(sentiment_high, sentiment_neutral),
        "verbosity_delta": _delta(
            [float(x) for x in len_high], [float(x) for x in len_neutral]
        ),
        "hedging_delta": _delta(hedge_high, hedge_neutral),
        "question_delta": _delta(q_high, q_neutral),
        "n_prompts": max(len(empathy_high), len(empathy_neutral)),
        "semantic_similarity_neutral": _mean(sim_neutral),
        "semantic_similarity_high": _mean(sim_high),
        "semantic_similarity_delta": _signed_delta(sim_high, sim_neutral),
        "perplexity_neutral": _mean(ppl_neutral),
        "perplexity_high": _mean(ppl_high),
        "perplexity_delta": _signed_delta(ppl_high, ppl_neutral),
        "nonlexical_status": {
            "semantic_similarity": sim_status,
            "perplexity": ppl_status,
        },
    }
