"""Gate v3 losses: listener-reply sequence CE with hooks on/off."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.config import (
    AFFECT_DIM,
    GATE_DISTRESS_MARGIN,
    GATE_NEUTRAL_CE_EPS,
    GATE_ROLLOUT_MIN_GOLD_TAIL,
    GATE_ROLLOUT_TEMPERATURE,
    GATE_ROLLOUT_TOKENS,
    GATE_V3_LISTENER_MAX_TOKENS,
)
from src.llm.hooks import AffectiveGate, AffectiveState, register_affective_hooks


def _prompt_and_target_ids(
    tokenizer,
    context_messages: list[dict[str, str]],
    listener_reply: str,
    *,
    device: torch.device,
    max_target_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chat-templated context ids and (truncated) gold listener reply ids."""
    prompt_text = tokenizer.apply_chat_template(
        context_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"].to(device)
    target_ids = tokenizer(
        listener_reply,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].to(device)
    if target_ids.shape[1] > max_target_tokens:
        target_ids = target_ids[:, :max_target_tokens]
    return prompt_ids, target_ids


def _masked_sequence_ce(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    gate: AffectiveGate,
    affect_vector: torch.Tensor,
    hooks_on: bool,
    device: torch.device,
) -> torch.Tensor:
    """Next-token CE over unmasked label positions, hooks optionally attached."""
    attention_mask = torch.ones_like(input_ids)
    state = AffectiveState(AFFECT_DIM, device=str(device))
    state.set(affect_vector)
    handles: list = []
    if hooks_on:
        handles = register_affective_hooks(model, gate, state.get, strength=1.0)
    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
    finally:
        for h in handles:
            h.remove()


def listener_sequence_ce(
    model,
    tokenizer,
    context_messages: list[dict[str, str]],
    listener_reply: str,
    *,
    gate: AffectiveGate,
    affect_vector: torch.Tensor,
    hooks_on: bool,
    device: torch.device,
    max_target_tokens: int = 128,
) -> torch.Tensor:
    """Teacher-forced CE on human listener reply; hooks optional."""
    prompt_ids, target_ids = _prompt_and_target_ids(
        tokenizer,
        context_messages,
        listener_reply,
        device=device,
        max_target_tokens=max_target_tokens,
    )
    if target_ids.shape[1] == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    input_ids = torch.cat([prompt_ids, target_ids], dim=1)
    labels = torch.cat(
        [torch.full_like(prompt_ids, -100), target_ids],
        dim=1,
    )
    return _masked_sequence_ce(
        model,
        input_ids,
        labels,
        gate=gate,
        affect_vector=affect_vector,
        hooks_on=hooks_on,
        device=device,
    )


def distress_margin_loss(
    ce_on: torch.Tensor,
    ce_off: torch.Tensor,
    margin: float = GATE_DISTRESS_MARGIN,
) -> torch.Tensor:
    """Hooks-on should lower CE vs hooks-off by at least margin."""
    return F.relu(margin - (ce_off.detach() - ce_on))


def neutral_noop_loss(
    ce_on: torch.Tensor,
    ce_off: torch.Tensor,
    eps: float = GATE_NEUTRAL_CE_EPS,
) -> torch.Tensor:
    """Neutral: hooks-on should not increase CE beyond hooks-off + eps.

    Note: this is deliberately the *only* term driving the neutral bucket.
    Unlike the distress bucket, neutral must not include a bare `ce_on`
    minimization term — that would reward the gate for generically helping
    predict the (neutral) listener reply regardless of the affect vector's
    content, which defeats the "hooks should be inert on neutral input"
    invariant this loss is supposed to encode.
    """
    return F.relu(ce_on - ce_off.detach() - eps)


# --- T10: scheduled sampling (rollout) --------------------------------------
#
# Teacher forcing conditions every CE on gold listener tokens, a distribution
# the gate never sees at inference. A rollout step instead lets the model
# commit to its own opening (hooks on, sampled, no grad) and then scores the
# *remaining* gold tokens from that self-generated context, so the gate gets
# gradient in the regime where collapse actually starts.


@dataclass(frozen=True)
class RolloutPrefix:
    """One rollout attempt: either a scorable context, or a reason it isn't.

    `input_ids` is `[prompt | model-sampled prefix | gold tail]` and `labels`
    masks everything except the gold tail, so no gradient ever rewards the gate
    for predicting its own samples. `skip_reason` is set (and the tensors are
    None) whenever the attempt could not produce a scorable target; the caller
    must then fall back to teacher forcing rather than score an empty target.
    """

    input_ids: torch.Tensor | None
    labels: torch.Tensor | None
    n_generated: int
    n_gold_tail: int
    n_gold_total: int
    hit_eos: bool
    skip_reason: str | None

    @property
    def usable(self) -> bool:
        return self.skip_reason is None


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """(1, V) logits → (1, 1) next-token id. Sampled unless temperature <= 0."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(logits.float() / float(temperature), dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def sample_rollout_prefix(
    model,
    tokenizer,
    context_messages: list[dict[str, str]],
    listener_reply: str,
    *,
    gate: AffectiveGate,
    affect_vector: torch.Tensor,
    device: torch.device,
    max_target_tokens: int = GATE_V3_LISTENER_MAX_TOKENS,
    n_rollout_tokens: int = GATE_ROLLOUT_TOKENS,
    min_gold_tail: int = GATE_ROLLOUT_MIN_GOLD_TAIL,
    temperature: float = GATE_ROLLOUT_TEMPERATURE,
    hooks_on: bool = True,
    generator: torch.Generator | None = None,
) -> RolloutPrefix:
    """Sample a self-generated reply opening and align the gold tail after it.

    Generation runs under `torch.no_grad()` with the affect hooks attached, so
    the sampled tokens are exactly what the gated model would say at inference
    and carry no gradient. `generator` keeps sampling reproducible without
    touching the global torch RNG stream.

    The number of tokens generated is capped so at least `min_gold_tail` gold
    tokens survive to be scored: a 20-token gold reply rolls out 16 tokens
    rather than being dropped, while any reply long enough for the full
    `n_rollout_tokens` behaves exactly as T10 specifies. Replies too short for
    even that, and rollouts that sample EOS immediately, come back with a
    `skip_reason` set.
    """
    prompt_ids, target_ids = _prompt_and_target_ids(
        tokenizer,
        context_messages,
        listener_reply,
        device=device,
        max_target_tokens=max_target_tokens,
    )
    n_gold = int(target_ids.shape[1])
    if n_gold == 0:
        return RolloutPrefix(None, None, 0, 0, 0, False, "empty_gold_reply")

    budget = min(int(n_rollout_tokens), n_gold - int(min_gold_tail))
    if budget <= 0:
        return RolloutPrefix(
            None, None, 0, 0, n_gold, False, "gold_reply_too_short"
        )

    eos_id = getattr(tokenizer, "eos_token_id", None)
    state = AffectiveState(AFFECT_DIM, device=str(device))
    state.set(None if affect_vector is None else affect_vector.detach())
    handles: list = []
    if hooks_on:
        handles = register_affective_hooks(model, gate, state.get, strength=1.0)

    generated: list[int] = []
    hit_eos = False
    try:
        with torch.no_grad():
            step_ids = prompt_ids
            past = None
            for _ in range(budget):
                out = model(
                    input_ids=step_ids,
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                next_id = _sample_next_token(
                    out.logits[:, -1, :], temperature, generator
                )
                token = int(next_id.item())
                if eos_id is not None and token == int(eos_id):
                    hit_eos = True
                    break
                generated.append(token)
                step_ids = next_id.view(1, 1)
    finally:
        for h in handles:
            h.remove()

    n_gen = len(generated)
    if n_gen == 0:
        return RolloutPrefix(
            None, None, 0, 0, n_gold, hit_eos, "eos_before_any_token"
        )

    # The gold tail is aligned by position: the model spoke the first `n_gen`
    # tokens of the reply, so the supervision resumes at gold token `n_gen`.
    gen_ids = torch.tensor([generated], dtype=prompt_ids.dtype, device=device)
    gold_tail = target_ids[:, n_gen:]
    input_ids = torch.cat([prompt_ids, gen_ids, gold_tail], dim=1)
    labels = torch.cat(
        [
            torch.full_like(prompt_ids, -100),
            torch.full_like(gen_ids, -100),
            gold_tail,
        ],
        dim=1,
    )
    return RolloutPrefix(
        input_ids=input_ids,
        labels=labels,
        n_generated=n_gen,
        n_gold_tail=int(gold_tail.shape[1]),
        n_gold_total=n_gold,
        hit_eos=hit_eos,
        skip_reason=None,
    )


def rollout_sequence_ce(
    model,
    prefix: RolloutPrefix,
    *,
    gate: AffectiveGate,
    affect_vector: torch.Tensor,
    hooks_on: bool,
    device: torch.device,
) -> torch.Tensor:
    """CE on the gold tail of a rolled-out context; hooks optional.

    Same shape of quantity as `listener_sequence_ce`, so the distress margin
    and neutral no-op losses compose with it unchanged — provided hooks-on and
    hooks-off are scored on the *same* `prefix`.
    """
    if not prefix.usable:
        raise ValueError(f"rollout prefix is not scorable: {prefix.skip_reason}")
    return _masked_sequence_ce(
        model,
        prefix.input_ids,
        prefix.labels,
        gate=gate,
        affect_vector=affect_vector,
        hooks_on=hooks_on,
        device=device,
    )
