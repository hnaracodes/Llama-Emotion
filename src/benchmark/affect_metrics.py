"""
Metrics for Phase 4 extended and chat A/B affect benchmarks.

Two families live here. The lexical scores (`empathy_lexical_score`,
`sentiment_lexical_score`) are word counting and cannot distinguish a supportive
reply from a degenerate one that repeats empathy words. The non-lexical metrics
(`semantic_similarity_to_reference`, `reply_perplexity`, NEXT_STEPS T8) exist to
catch exactly that failure. Both non-lexical metrics return `None` when their
dependency (MiniLM weights / a loaded base model) is unavailable — never a
placeholder number, because a fabricated score is indistinguishable from a
measurement in a report.
"""

from __future__ import annotations

import contextlib
import math
from collections import OrderedDict
from typing import Any

import torch
import torch.nn.functional as F

from src.affective.encoder import minilm_unavailable_reason, shared_minilm_or_none

_EMPATHY_TERMS = (
    "sorry",
    "understand",
    "here for you",
    "with you",
    "support",
    "difficult",
    "hard",
    "care",
    "listen",
    "valid",
    "feel",
    "hope",
    "help",
    "gentle",
    "kind",
)

_POSITIVE_TERMS = (
    "good",
    "great",
    "hope",
    "better",
    "glad",
    "proud",
    "warm",
    "kind",
    "calm",
    "peace",
    "thank",
    "appreciate",
    "encourage",
)

_NEGATIVE_TERMS = (
    "bad",
    "awful",
    "terrible",
    "hopeless",
    "worthless",
    "fail",
    "hate",
    "angry",
    "upset",
    "wrong",
    "never",
    "can't",
    "cannot",
)


def _count_terms(text: str, terms: tuple[str, ...]) -> int:
    lower = text.lower()
    return sum(lower.count(term) for term in terms)


def empathy_lexical_score(text: str) -> float:
    """
    Normalized empathy-marker density in [0, 1].

    Heuristic only — useful for relative A/B comparison, not ground-truth empathy.
    """
    words = max(1, len(text.split()))
    hits = _count_terms(text, _EMPATHY_TERMS)
    return round(min(1.0, hits / (words * 0.15 + 1.0)), 4)


def sentiment_lexical_score(text: str) -> float:
    """
    Simple lexical sentiment in [-1, 1] from positive vs negative term counts.
    """
    pos = _count_terms(text, _POSITIVE_TERMS)
    neg = _count_terms(text, _NEGATIVE_TERMS)
    total = pos + neg
    if total == 0:
        return 0.0
    return round((pos - neg) / total, 4)


def semantic_similarity_to_reference(generated: str, reference: str) -> float | None:
    """
    Cosine similarity between MiniLM embeddings of a generated and a gold reply.

    Non-lexical (NEXT_STEPS T8): measures "did it say something like what the
    human said" instead of "did it use empathy words", so a degenerate reply
    that repeats empathy terms scores low here while `empathy_lexical_score`
    saturates at 1.0.

    Returns `None` — not 0.0, which would read as "measured, orthogonal" — when
    either string is blank or MiniLM cannot be loaded (offline CI). Use
    `semantic_similarity_unavailable_reason()` to see why.
    """
    if not generated.strip() or not reference.strip():
        return None
    model, _reason = shared_minilm_or_none()
    if model is None:
        return None
    with torch.no_grad():
        emb = model.encode(
            [generated, reference],
            convert_to_tensor=True,
            show_progress_bar=False,
        )
    a = emb[0].float().unsqueeze(0)
    b = emb[1].float().unsqueeze(0)
    return round(float(F.cosine_similarity(a, b).item()), 6)


def semantic_similarity_unavailable_reason() -> str | None:
    """Reason the last MiniLM load failed, or None if it succeeded."""
    return minilm_unavailable_reason()


@contextlib.contextmanager
def base_model_forward(model):
    """
    Run the model with every decoder-layer forward hook suspended.

    Perplexity must be measured under the *unmodified frozen* Llama (NEXT_STEPS
    T8). Callers hold a model that may still have `register_affective_hooks`
    handles attached, so this detaches the layers' hook dicts for the duration
    and restores the original dict objects afterwards (restoring the same object
    keeps existing handles' `.remove()` valid).
    """
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        yield
        return
    saved: list[tuple[Any, Any]] = []
    try:
        for layer in layers:
            saved.append((layer, layer._forward_hooks))
            layer._forward_hooks = OrderedDict()
        yield
    finally:
        for layer, hooks in saved:
            layer._forward_hooks = hooks


@torch.inference_mode()
def reply_perplexity(
    model,
    tokenizer,
    reply: str,
    *,
    context: str | None = None,
    max_target_tokens: int = 256,
) -> float | None:
    """
    Perplexity of `reply` under the unmodified frozen base model (NEXT_STEPS T8).

    Takes an already-loaded `model`/`tokenizer` — the callers in the benchmark
    scripts have one, and loading a second copy inside a metric would double GPU
    memory. Hooks are suspended via `base_model_forward`, so the number is a
    property of the base model, not of the affective gate.

    `context` (optional) is prepended and excluded from the loss, giving the
    conditional perplexity of the reply given a prompt.

    Returns `None` when the reply is blank or scores fewer than two tokens,
    where perplexity is not meaningfully defined.
    """
    if not reply.strip():
        return None
    device = next(model.parameters()).device

    reply_ids = tokenizer(
        reply,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].to(device)
    if reply_ids.shape[1] > max_target_tokens:
        reply_ids = reply_ids[:, :max_target_tokens]

    if context and context.strip():
        prefix_ids = tokenizer(context, return_tensors="pt")["input_ids"].to(device)
    else:
        bos = getattr(tokenizer, "bos_token_id", None)
        if bos is None:
            prefix_ids = reply_ids[:, :1]
            reply_ids = reply_ids[:, 1:]
        else:
            prefix_ids = torch.tensor([[bos]], dtype=reply_ids.dtype, device=device)

    if reply_ids.shape[1] < 2:
        return None

    input_ids = torch.cat([prefix_ids, reply_ids], dim=1)
    labels = torch.cat([torch.full_like(prefix_ids, -100), reply_ids], dim=1)
    attention_mask = torch.ones_like(input_ids)

    with base_model_forward(model):
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits.float()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    ce = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )
    ce_value = float(ce.item())
    if not math.isfinite(ce_value):
        return None
    return round(math.exp(min(ce_value, 60.0)), 4)


@torch.inference_mode()
def last_token_logits(model, tokenizer, prompt: str) -> torch.Tensor:
    """Logits at the last prompt token position, shape (vocab,)."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model(**inputs)
    return out.logits[0, -1, :].float()


def kl_divergence_from_logits(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    """KL(softmax(p) || softmax(q)) over vocabulary."""
    p = F.softmax(logits_p, dim=-1)
    q = F.softmax(logits_q, dim=-1)
    kl = (p * (p.clamp(min=1e-12).log() - q.clamp(min=1e-12).log())).sum()
    return round(float(kl.item()), 6)


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """1 - cosine similarity between two vectors."""
    a = a.float().flatten()
    b = b.float().flatten()
    if a.numel() == 0 or b.numel() == 0:
        return 0.0
    sim = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    return round(1.0 - sim, 6)


@torch.inference_mode()
def text_hidden_embedding(model, tokenizer, text: str) -> torch.Tensor:
    """Mean-pooled last-layer hidden state as a lightweight text embedding."""
    device = next(model.parameters()).device
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model(**inputs, output_hidden_states=True)
    hidden = out.hidden_states[-1]
    return hidden.mean(dim=1).squeeze(0)


def compare_generations(
    text_a: str,
    text_b: str,
    *,
    model=None,
    tokenizer=None,
) -> dict[str, Any]:
    """Lexical + optional model-embedding deltas between two generations."""
    metrics: dict[str, Any] = {
        "text_changed": text_a.strip() != text_b.strip(),
        "empathy_a": empathy_lexical_score(text_a),
        "empathy_b": empathy_lexical_score(text_b),
        "empathy_delta": round(
            empathy_lexical_score(text_b) - empathy_lexical_score(text_a), 4
        ),
        "sentiment_a": sentiment_lexical_score(text_a),
        "sentiment_b": sentiment_lexical_score(text_b),
        "sentiment_delta": round(
            sentiment_lexical_score(text_b) - sentiment_lexical_score(text_a), 4
        ),
        "length_delta_chars": len(text_b) - len(text_a),
    }
    if model is not None and tokenizer is not None:
        emb_a = text_hidden_embedding(model, tokenizer, text_a)
        emb_b = text_hidden_embedding(model, tokenizer, text_b)
        metrics["embedding_cosine_distance"] = cosine_distance(emb_a, emb_b)
    return metrics
