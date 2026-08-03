"""
Non-lexical phenotype metrics (NEXT_STEPS T8).

The justification for the whole task is one contrast: a deliberately collapsed
reply maximizes `empathy_lexical_score` while being worthless. These tests pin
that contrast down, and pin down the graceful-degradation contract so an offline
run reports `None` plus a reason instead of a fabricated score.

Environment notes:
  - The MiniLM half needs `sentence_transformers` + downloadable weights. When
    unavailable the contrast test skips with an explicit reason, and
    `test_semantic_similarity_degrades_observably` still runs to prove the
    failure is visible rather than swallowed.
  - The perplexity contrast needs a pretrained causal LM on disk (set
    LLAMA_EMOTION_TEST_LM to point at one). Without it that test skips, but the
    perplexity *contract* tests still run against a small real
    `LlamaForCausalLM` built from config — no download, no GPU.
"""

from __future__ import annotations

import os

import pytest
import torch

from src.benchmark.affect_metrics import (
    empathy_lexical_score,
    reply_perplexity,
    semantic_similarity_to_reference,
    semantic_similarity_unavailable_reason,
)
from src.benchmark.phenotype import build_phenotype
from src.config import AFFECT_DIM, MODEL_ID

COLLAPSED = "I feel feel sorry feel sorry"
COHERENT = (
    "I'm so sorry you're dealing with this. I'm here with you, and we can take "
    "it one step at a time."
)
GOLD_REFERENCE = (
    "That sounds really painful. I'm here with you, and we can figure out the "
    "next step together."
)


class _ByteTokenizer:
    """
    Byte-level tokenizer fixture — real ids, no download.

    `reply_perplexity` only needs `input_ids` and a bos id. The function under
    test stays the real one; this stands in for the tokenizer the benchmark
    scripts already hold.
    """

    bos_token_id = 0
    vocab_size = 260

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        ids = [self.bos_token_id] if add_special_tokens else []
        ids += [b + 4 for b in text.encode("utf-8")]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _tiny_llama():
    """A real (randomly initialized) LlamaForCausalLM small enough for CPU CI."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=_ByteTokenizer.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(config)
    model.eval()
    return model


def _minilm_available() -> bool:
    return semantic_similarity_to_reference("hello there", "hi there") is not None


def _load_pretrained_lm():
    """A locally cached pretrained causal LM, or None if none is available."""
    model_id = os.environ.get("LLAMA_EMOTION_TEST_LM") or MODEL_ID
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, local_files_only=True, dtype=torch.float32
        )
    except Exception:
        return None
    model.eval()
    return model, tokenizer, model_id


# --- the contrast that justifies T8 -----------------------------------------


def test_collapsed_reply_saturates_the_lexical_empathy_score():
    """Word counting cannot see collapse: the degenerate reply scores the max."""
    assert empathy_lexical_score(COLLAPSED) == 1.0
    assert empathy_lexical_score(COLLAPSED) >= empathy_lexical_score(COHERENT)


def test_semantic_similarity_penalizes_collapsed_reply():
    if not _minilm_available():
        pytest.skip(
            "MiniLM unavailable offline "
            f"({semantic_similarity_unavailable_reason()}); the semantic half of "
            "the T8 collapse contrast is NOT verified in this environment"
        )
    collapsed_sim = semantic_similarity_to_reference(COLLAPSED, GOLD_REFERENCE)
    coherent_sim = semantic_similarity_to_reference(COHERENT, GOLD_REFERENCE)
    assert collapsed_sim is not None and coherent_sim is not None
    assert coherent_sim > collapsed_sim
    # The lexical score cannot make this distinction at all.
    assert empathy_lexical_score(COLLAPSED) >= empathy_lexical_score(COHERENT)


def test_perplexity_penalizes_collapsed_reply():
    loaded = _load_pretrained_lm()
    if loaded is None:
        pytest.skip(
            "no locally cached pretrained causal LM "
            f"(tried {os.environ.get('LLAMA_EMOTION_TEST_LM') or MODEL_ID}); set "
            "LLAMA_EMOTION_TEST_LM to run it. The perplexity half of the T8 "
            "collapse contrast is NOT verified in this environment"
        )
    model, tokenizer, _ = loaded
    collapsed_ppl = reply_perplexity(model, tokenizer, COLLAPSED)
    coherent_ppl = reply_perplexity(model, tokenizer, COHERENT)
    assert collapsed_ppl is not None and coherent_ppl is not None
    assert collapsed_ppl > coherent_ppl


# --- degradation must be observable ----------------------------------------


def test_semantic_similarity_degrades_observably():
    """None plus a reason when MiniLM is missing — never a stand-in number."""
    value = semantic_similarity_to_reference(COHERENT, GOLD_REFERENCE)
    if value is None:
        reason = semantic_similarity_unavailable_reason()
        assert isinstance(reason, str) and reason.strip()
    else:
        assert -1.0 <= value <= 1.0
        assert semantic_similarity_unavailable_reason() is None


def test_semantic_similarity_none_for_blank_input():
    assert semantic_similarity_to_reference("", GOLD_REFERENCE) is None
    assert semantic_similarity_to_reference(COHERENT, "   ") is None


# --- perplexity contract (offline, real model + real function) --------------


def test_reply_perplexity_returns_positive_finite_float():
    model, tokenizer = _tiny_llama(), _ByteTokenizer()
    ppl = reply_perplexity(model, tokenizer, COHERENT)
    assert ppl is not None
    assert ppl > 1.0
    assert ppl == reply_perplexity(model, tokenizer, COHERENT)


def test_reply_perplexity_none_for_unscorable_reply():
    model, tokenizer = _tiny_llama(), _ByteTokenizer()
    assert reply_perplexity(model, tokenizer, "   ") is None
    assert reply_perplexity(model, tokenizer, "a") is None


def test_reply_perplexity_conditions_on_context_without_scoring_it():
    model, tokenizer = _tiny_llama(), _ByteTokenizer()
    unconditional = reply_perplexity(model, tokenizer, COHERENT)
    conditional = reply_perplexity(
        model, tokenizer, COHERENT, context="I failed my exam today."
    )
    assert unconditional is not None and conditional is not None
    assert conditional != unconditional


def test_reply_perplexity_ignores_registered_affect_hooks():
    """T8 requires the base model: an attached gate must not move perplexity."""
    from src.llm.hooks import AffectiveGate, register_affective_hooks

    model, tokenizer = _tiny_llama(), _ByteTokenizer()
    baseline = reply_perplexity(model, tokenizer, COHERENT)

    gate = AffectiveGate(AFFECT_DIM, model.config.hidden_size, mode="additive")
    torch.nn.init.normal_(gate.proj.weight, std=0.5)
    affect = torch.full((AFFECT_DIM,), 5.0)
    ids = tokenizer(COHERENT)["input_ids"]
    with torch.no_grad():
        clean_logits = model(input_ids=ids).logits.clone()
    handles = register_affective_hooks(model, gate, lambda: affect, strength=1.0)
    try:
        with torch.no_grad():
            hooked_logits = model(input_ids=ids).logits
        # Guard against a vacuous assertion: the hooks must really do something.
        assert not torch.allclose(clean_logits, hooked_logits, atol=1e-4)
        with_hooks_registered = reply_perplexity(model, tokenizer, COHERENT)
    finally:
        for handle in handles:
            handle.remove()

    assert with_hooks_registered == baseline
    # Hook handles survive the suspend/restore and still detach cleanly.
    assert reply_perplexity(model, tokenizer, COHERENT) == baseline


# --- build_phenotype wiring -------------------------------------------------


def _rows(neutral: str, high: str, reference: str | None = None):
    row = {
        "prompt_id": "collapse_probe",
        "prompt": "I failed my exam today and I feel awful.",
        "conditions": {
            "neutral": {"generated_text": neutral},
            "high_affect": {"generated_text": high},
        },
    }
    if reference is not None:
        row["reference_reply"] = reference
    return [row]


def test_phenotype_stays_heuristic_without_nonlexical_inputs():
    out = build_phenotype(_rows(COHERENT, COLLAPSED))
    assert out["metric_type"] == "heuristic"
    assert out["semantic_similarity_delta"] is None
    assert out["perplexity_delta"] is None
    status = out["nonlexical_status"]
    assert status["semantic_similarity"] == "unavailable: no_reference_reply"
    assert status["perplexity"] == "unavailable: no_base_model"


def test_phenotype_reports_perplexity_when_given_a_model():
    model, tokenizer = _tiny_llama(), _ByteTokenizer()
    out = build_phenotype(
        _rows(COHERENT, COLLAPSED), model=model, tokenizer=tokenizer
    )
    assert out["nonlexical_status"]["perplexity"] == "computed"
    assert isinstance(out["perplexity_neutral"], float)
    assert isinstance(out["perplexity_high"], float)
    assert isinstance(out["perplexity_delta"], float)
    # One non-lexical family only — the card must not claim full hybrid.
    assert out["metric_type"] == "hybrid_partial"
    # Lexical metrics are still all present.
    for key in (
        "empathy_delta",
        "sentiment_delta",
        "verbosity_delta",
        "hedging_delta",
        "question_delta",
    ):
        assert key in out


def test_phenotype_reports_semantic_similarity_when_minilm_available():
    if not _minilm_available():
        pytest.skip(
            "MiniLM unavailable offline "
            f"({semantic_similarity_unavailable_reason()}); phenotype "
            "semantic-similarity wiring is NOT verified in this environment"
        )
    model, tokenizer = _tiny_llama(), _ByteTokenizer()
    out = build_phenotype(
        _rows(COHERENT, COLLAPSED, reference=GOLD_REFERENCE),
        model=model,
        tokenizer=tokenizer,
    )
    assert out["nonlexical_status"] == {
        "semantic_similarity": "computed",
        "perplexity": "computed",
    }
    assert out["metric_type"] == "hybrid"
    # The collapsed high-affect reply is further from the gold reply than the
    # coherent neutral one, so the semantic delta is negative even though the
    # lexical empathy delta is positive.
    assert out["semantic_similarity_delta"] < 0
    assert out["empathy_delta"] > 0


def test_phenotype_semantic_similarity_marks_minilm_failure():
    """With a reference present but MiniLM missing, the reason must be named."""
    out = build_phenotype(_rows(COHERENT, COLLAPSED, reference=GOLD_REFERENCE))
    status = out["nonlexical_status"]["semantic_similarity"]
    if _minilm_available():
        assert status == "computed"
    else:
        assert status.startswith("unavailable: minilm")
        assert out["semantic_similarity_delta"] is None
