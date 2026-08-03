"""Track C — phenotype report tests."""

from src.benchmark.phenotype import build_phenotype


def test_build_phenotype_empty():
    out = build_phenotype([])
    assert isinstance(out, dict)
    assert out.get("metric_type") == "heuristic"
    assert out["nonlexical_status"] == {
        "semantic_similarity": "no_prompt_results",
        "perplexity": "no_prompt_results",
    }


def test_build_phenotype_has_signed_deltas():
    rows = [
        {
            "conditions": {
                "neutral": {"generated_preview": "Hello."},
                "high_affect": {"generated_preview": "I'm sorry you're anxious."},
            }
        }
    ]
    out = build_phenotype(rows)
    assert "empathy_delta" in out
    assert out["empathy_delta"] >= 0


def test_build_phenotype_keeps_every_lexical_metric():
    """T8 adds non-lexical metrics; it must not drop the existing ones."""
    rows = [
        {
            "conditions": {
                "neutral": {"generated_preview": "Maybe photosynthesis? Perhaps."},
                "high_affect": {
                    "generated_preview": "I'm sorry. Could you tell me more?"
                },
            }
        }
    ]
    out = build_phenotype(rows)
    for key in (
        "empathy_delta",
        "sentiment_delta",
        "verbosity_delta",
        "hedging_delta",
        "question_delta",
        "n_prompts",
    ):
        assert key in out, key
    assert out["n_prompts"] == 1


def test_build_phenotype_nonlexical_absent_is_none_not_zero():
    """A 0.0 similarity would read as 'measured, unrelated' — a false claim."""
    rows = [
        {
            "conditions": {
                "neutral": {"generated_preview": "Hello."},
                "high_affect": {"generated_preview": "I'm sorry you're anxious."},
            }
        }
    ]
    out = build_phenotype(rows)
    for key in (
        "semantic_similarity_neutral",
        "semantic_similarity_high",
        "semantic_similarity_delta",
        "perplexity_neutral",
        "perplexity_high",
        "perplexity_delta",
    ):
        assert out[key] is None, key
    assert out["metric_type"] == "heuristic"
