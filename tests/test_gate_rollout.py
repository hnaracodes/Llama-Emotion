"""
T10 — scheduled sampling (rollout) in the gate training loop.

Everything here runs against the real functions the trainer calls. The model is
a genuine (randomly initialized) `LlamaForCausalLM` small enough for CPU: real
forward, real KV cache, real autograd, and `register_affective_hooks` finds
`model.model.layers` exactly as it does on the 1B checkpoint. The tokenizer is
the locally cached one named by LLAMA_EMOTION_TEST_LM (distilgpt2 in CI) with a
chat template attached, falling back to a byte-level tokenizer whose behaviour
is asserted below rather than assumed.

Nothing under test is patched out: the rollout ramp, the coin flip, the
sampling loop and the CE path are all the production implementations.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from src.config import (
    AFFECT_DIM,
    GATE_ROLLOUT_ENABLED,
    GATE_ROLLOUT_MAX_RATIO,
    GATE_ROLLOUT_START_EPOCH,
    GATE_ROLLOUT_TOKENS,
)
from src.llm.hooks import AffectiveGate
from src.train.gate import (
    _epoch_history_entry,
    _should_roll_out,
    _step_ces,
    rollout_ratio,
)
from src.train.gate_loss import (
    GATE_ROLLOUT_MIN_GOLD_TAIL,
    listener_sequence_ce,
    rollout_sequence_ce,
    sample_rollout_prefix,
)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}"
    "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
)

CONTEXT = [{"role": "user", "content": "I failed my exam today and I feel awful."}]
LONG_REPLY = (
    "That sounds really painful, and I'm sorry you're carrying it alone. "
    "One exam does not decide what you are capable of, and it is completely "
    "understandable to feel wrecked right now. I'm here with you, and when "
    "you're ready we can look at what the next step might be together."
)
# Short under either tokenizer: the byte-level fallback charges one token per
# byte, so a reply that is short in words is not automatically short in tokens.
SHORT_REPLY = "Oh."


class _ByteTokenizer:
    """Byte-level tokenizer fixture: real ids, no download.

    Its contract is pinned by `test_fallback_tokenizer_contract` so the
    fallback path is verified rather than assumed.
    """

    bos_token_id = 0
    eos_token_id = 1
    vocab_size = 260

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
        if add_generation_prompt:
            text += "<|assistant|>"
        return text

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        ids = [self.bos_token_id] if add_special_tokens else []
        # +5 keeps every text token clear of bos/eos, so a gold reply can never
        # contain the id that stops a rollout.
        ids += [(b % 250) + 5 for b in text.encode("utf-8")]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _tokenizer():
    """The locally cached test tokenizer with a chat template, or the stub."""
    model_id = os.environ.get("LLAMA_EMOTION_TEST_LM")
    if model_id:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            tok.chat_template = CHAT_TEMPLATE
            return tok
        except Exception:
            pass
    return _ByteTokenizer()


def _tiny_llama(vocab_size: int):
    """A real LlamaForCausalLM, frozen the way `_load_frozen_llama` freezes it."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=1024,
    )
    model = LlamaForCausalLM(config)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _setup():
    tokenizer = _tokenizer()
    vocab = int(getattr(tokenizer, "vocab_size", 260))
    model = _tiny_llama(max(vocab, int(getattr(tokenizer, "eos_token_id", 0)) + 1))
    torch.manual_seed(7)
    gate = AffectiveGate(AFFECT_DIM, model.config.hidden_size, mode="additive")
    torch.nn.init.normal_(gate.proj.weight, std=0.3)
    affect = torch.full((AFFECT_DIM,), 0.4)
    return model, tokenizer, gate, affect


def _gen(seed: int = 0) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


CPU = torch.device("cpu")


# --- the ramp (pure, no model) ---------------------------------------------


def test_rollout_ratio_two_epoch_run():
    """[epoch 0, epoch 1] for the shipped defaults: teacher forcing, then max."""
    assert rollout_ratio(0, 2) == 0.0
    assert rollout_ratio(1, 2) == pytest.approx(GATE_ROLLOUT_MAX_RATIO)


def test_rollout_ratio_three_epoch_run():
    """Half the max on the first ramping epoch, exactly max on the last."""
    assert rollout_ratio(0, 3) == 0.0
    assert rollout_ratio(1, 3) == pytest.approx(GATE_ROLLOUT_MAX_RATIO / 2)
    assert rollout_ratio(2, 3) == pytest.approx(GATE_ROLLOUT_MAX_RATIO)


def test_rollout_ratio_ramps_monotonically_and_is_capped():
    values = [rollout_ratio(e, 6) for e in range(6)]
    assert values == sorted(values)
    assert values[0] == 0.0
    assert max(values) == pytest.approx(GATE_ROLLOUT_MAX_RATIO)
    assert all(0.0 <= v <= GATE_ROLLOUT_MAX_RATIO for v in values)


def test_rollout_ratio_first_ramping_epoch_is_nonzero():
    """A ramp that only fires on the final epoch would be a ramp in name only."""
    for epochs in (2, 3, 4, 8):
        assert rollout_ratio(GATE_ROLLOUT_START_EPOCH, epochs) > 0.0


def test_rollout_ratio_zero_when_there_is_nothing_to_ramp_over():
    """A 1-epoch smoke run with start_epoch=1 stays fully teacher-forced."""
    assert rollout_ratio(0, 1) == 0.0
    assert rollout_ratio(0, 1, start_epoch=2) == 0.0
    assert rollout_ratio(3, 3, start_epoch=3) == 0.0


def test_rollout_ratio_epoch_zero_is_always_teacher_forcing_by_default():
    assert GATE_ROLLOUT_START_EPOCH >= 1
    assert all(rollout_ratio(0, e) == 0.0 for e in range(1, 10))


# --- the coin flip ----------------------------------------------------------


def test_rollout_disabled_consumes_no_randomness():
    """Ratio 0 must not touch an RNG at all — that is the flag-off guarantee."""
    assert _should_roll_out(None, 0.0) is False
    rng = np.random.default_rng(5)
    before = rng.bit_generator.state
    assert _should_roll_out(rng, 0.0) is False
    assert rng.bit_generator.state == before


def test_rollout_coin_is_seeded_and_reproducible():
    first_draws = [_should_roll_out(np.random.default_rng(11), 0.5) for _ in range(3)]
    assert len(set(first_draws)) == 1  # same seed, same first draw
    rng_a, rng_b = np.random.default_rng(99), np.random.default_rng(99)
    seq_a = [_should_roll_out(rng_a, 0.5) for _ in range(50)]
    seq_b = [_should_roll_out(rng_b, 0.5) for _ in range(50)]
    assert seq_a == seq_b
    assert any(seq_a) and not all(seq_a)


def test_rollout_coin_frequency_tracks_the_ratio():
    rng = np.random.default_rng(3)
    draws = [_should_roll_out(rng, 0.25) for _ in range(4000)]
    assert 0.22 < sum(draws) / len(draws) < 0.28


def test_rollout_coin_refuses_a_positive_ratio_without_an_rng():
    """Fail loudly rather than silently degrading to teacher forcing."""
    with pytest.raises(ValueError):
        _should_roll_out(None, 0.5)


def test_rollout_is_off_by_default():
    assert GATE_ROLLOUT_ENABLED is False


# --- what lands in train_gate.json ------------------------------------------


def test_epoch_history_entry_records_the_schedule():
    """T10 acceptance: the schedule must be auditable from the history alone."""
    import json

    entry = _epoch_history_entry(
        1,
        0.75,
        ratio=0.25,
        attempted=40,
        scored=31,
        fallbacks={"gold_reply_too_short": 9},
        eos_early=3,
    )
    assert entry["epoch"] == 1
    assert entry["loss"] == 0.75
    assert entry["rollout_ratio"] == 0.25
    assert entry["rollout_attempted"] == 40
    assert entry["rollout_steps"] == 31
    assert entry["rollout_eos_early"] == 3
    assert entry["rollout_fallbacks"] == {"gold_reply_too_short": 9}
    # It has to survive the json dump the trainer writes.
    assert json.loads(json.dumps(entry)) == entry


def test_epoch_history_entry_marks_a_teacher_forced_epoch_as_zero():
    """Flag off records an explicit 0.0, not a missing key: a run without
    rollout must be positively identifiable in the JSON."""
    entry = _epoch_history_entry(
        0, 1.5, ratio=0.0, attempted=0, scored=0, fallbacks={}
    )
    assert entry["rollout_ratio"] == 0.0
    assert entry["rollout_steps"] == 0
    assert entry["rollout_eos_early"] == 0
    assert entry["rollout_fallbacks"] == {}


# --- the tokenizer fallback contract ---------------------------------------


def test_fallback_tokenizer_contract():
    tok = _ByteTokenizer()
    text = tok.apply_chat_template(CONTEXT, tokenize=False, add_generation_prompt=True)
    assert text.endswith("<|assistant|>")
    assert "I failed my exam today" in text
    ids = tok("abc", add_special_tokens=False)["input_ids"]
    assert ids.tolist() == [[ord("a") + 5, ord("b") + 5, ord("c") + 5]]
    assert tok.eos_token_id not in ids.flatten().tolist()


# --- sampling the rollout prefix -------------------------------------------


def test_rollout_prefix_aligns_gold_tail_after_generated_tokens():
    model, tokenizer, gate, affect = _setup()
    prefix = sample_rollout_prefix(
        model,
        tokenizer,
        CONTEXT,
        LONG_REPLY,
        gate=gate,
        affect_vector=affect,
        device=CPU,
        generator=_gen(1),
    )
    assert prefix.usable
    assert prefix.n_generated == GATE_ROLLOUT_TOKENS or prefix.hit_eos
    assert prefix.n_gold_tail == prefix.n_gold_total - prefix.n_generated
    assert prefix.n_gold_tail >= GATE_ROLLOUT_MIN_GOLD_TAIL

    # input_ids = [prompt | sampled | gold tail]; only the gold tail is scored.
    scored = prefix.labels != -100
    assert int(scored.sum()) == prefix.n_gold_tail
    assert torch.equal(
        prefix.input_ids[scored], prefix.labels[scored]
    )
    tail_start = prefix.input_ids.shape[1] - prefix.n_gold_tail
    assert bool(scored[0, tail_start:].all())
    assert not bool(scored[0, :tail_start].any())


def test_rollout_prefix_generated_tokens_are_the_models_own():
    """The sampled prefix must not be the gold prefix it replaces."""
    model, tokenizer, gate, affect = _setup()
    prefix = sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vector=affect, device=CPU, generator=_gen(2),
    )
    gold = tokenizer(LONG_REPLY, add_special_tokens=False, return_tensors="pt")[
        "input_ids"
    ]
    n = prefix.n_generated
    tail_start = prefix.input_ids.shape[1] - prefix.n_gold_tail
    sampled = prefix.input_ids[0, tail_start - n : tail_start]
    assert not torch.equal(sampled, gold[0, :n])


def test_rollout_prefix_skips_a_gold_reply_shorter_than_the_rollout():
    """No scorable tail means no rollout, with a named reason — never a
    cross-entropy over zero target tokens (which is NaN, not zero)."""
    model, tokenizer, gate, affect = _setup()
    n_gold = int(
        tokenizer(SHORT_REPLY, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ].shape[1]
    )
    assert n_gold <= GATE_ROLLOUT_MIN_GOLD_TAIL, "fixture is not actually short"
    prefix = sample_rollout_prefix(
        model, tokenizer, CONTEXT, SHORT_REPLY,
        gate=gate, affect_vector=affect, device=CPU, generator=_gen(3),
    )
    assert prefix.usable is False
    assert prefix.skip_reason == "gold_reply_too_short"
    assert prefix.input_ids is None and prefix.labels is None
    assert prefix.n_generated == 0
    with pytest.raises(ValueError):
        rollout_sequence_ce(
            model, prefix, gate=gate, affect_vector=affect,
            hooks_on=True, device=CPU,
        )


def test_rollout_prefix_clamps_so_a_medium_reply_still_participates():
    """A reply too short for the full budget rolls out less, rather than being
    dropped: the tail keeps exactly GATE_ROLLOUT_MIN_GOLD_TAIL gold tokens."""
    model, tokenizer, gate, affect = _setup()
    gold_len = int(
        tokenizer(LONG_REPLY, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ].shape[1]
    )
    medium = gold_len - 2  # a couple of tokens short of the full rollout budget
    prefix = sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vector=affect, device=CPU,
        n_rollout_tokens=medium, generator=_gen(4),
    )
    assert prefix.usable
    assert prefix.n_generated <= gold_len - GATE_ROLLOUT_MIN_GOLD_TAIL
    if not prefix.hit_eos:
        assert prefix.n_gold_tail == GATE_ROLLOUT_MIN_GOLD_TAIL


def test_rollout_prefix_reports_an_empty_gold_reply():
    model, tokenizer, gate, affect = _setup()
    prefix = sample_rollout_prefix(
        model, tokenizer, CONTEXT, "",
        gate=gate, affect_vector=affect, device=CPU, generator=_gen(5),
    )
    assert prefix.usable is False
    assert prefix.skip_reason in {"empty_gold_reply", "gold_reply_too_short"}


# --- reproducibility and RNG hygiene ---------------------------------------


def test_rollout_sampling_is_reproducible_under_a_seeded_generator():
    model, tokenizer, gate, affect = _setup()
    kwargs = dict(
        gate=gate, affect_vector=affect, device=CPU,
    )
    a = sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY, generator=_gen(42), **kwargs
    )
    b = sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY, generator=_gen(42), **kwargs
    )
    c = sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY, generator=_gen(43), **kwargs
    )
    assert torch.equal(a.input_ids, b.input_ids)
    assert not torch.equal(a.input_ids, c.input_ids)


def test_rollout_sampling_leaves_the_global_rng_streams_untouched():
    """Enabling rollout must not shift the shuffle stream or torch's global RNG.

    Otherwise a flag-off and a flag-on run would differ in sample order too,
    and the two would not be comparable for anything but the rollout itself.
    """
    model, tokenizer, gate, affect = _setup()
    torch.manual_seed(123)
    np.random.seed(123)
    torch_before = torch.get_rng_state().clone()
    np_before = np.random.get_state()

    sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vector=affect, device=CPU, generator=_gen(9),
    )

    assert torch.equal(torch.get_rng_state(), torch_before)
    assert np.random.get_state()[1].tolist() == np_before[1].tolist()
    assert np.random.get_state()[2] == np_before[2]


def test_rollout_sampling_without_a_generator_uses_the_global_stream():
    """Documented consequence: omit the generator and rollout *does* perturb
    the global torch stream. The trainer always passes one."""
    model, tokenizer, gate, affect = _setup()
    torch.manual_seed(5)
    before = torch.get_rng_state().clone()
    sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vector=affect, device=CPU, generator=None,
    )
    assert not torch.equal(torch.get_rng_state(), before)


# --- the KV-cache decode must match a full re-forward -----------------------


def test_incremental_rollout_decode_matches_full_recomputation():
    """The sampling loop decodes with a KV cache while hooks are attached.

    T15 removed a hook path that silently dropped the cache and re-attended
    only the current chunk; nothing about that failure is visible in the output
    shape. Greedy-decode the same prefix with the cache and by re-running the
    whole sequence every step, and require identical tokens.
    """
    from src.llm.hooks import AffectiveState, register_affective_hooks

    model, tokenizer, gate, affect = _setup()
    prefix = sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vector=affect, device=CPU,
        temperature=0.0, generator=None,
    )
    assert prefix.usable

    prompt_text = tokenizer.apply_chat_template(
        CONTEXT, tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
    state = AffectiveState(AFFECT_DIM, device="cpu")
    state.set(affect)
    handles = register_affective_hooks(model, gate, state.get, strength=1.0)
    reference = []
    try:
        with torch.no_grad():
            for _ in range(prefix.n_generated):
                logits = model(input_ids=ids).logits[:, -1, :]
                nxt = logits.argmax(dim=-1, keepdim=True)
                reference.append(int(nxt.item()))
                ids = torch.cat([ids, nxt], dim=1)
    finally:
        for h in handles:
            h.remove()

    tail_start = prefix.input_ids.shape[1] - prefix.n_gold_tail
    cached = prefix.input_ids[0, tail_start - prefix.n_generated : tail_start]
    assert cached.tolist() == reference


# --- gradients --------------------------------------------------------------


def test_rollout_ce_trains_the_gate_and_leaks_nothing_into_llama():
    model, tokenizer, gate, affect = _setup()
    prefix = sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vector=affect, device=CPU, generator=_gen(6),
    )
    assert prefix.usable
    assert prefix.input_ids.requires_grad is False

    ce = rollout_sequence_ce(
        model, prefix, gate=gate, affect_vector=affect, hooks_on=True, device=CPU
    )
    assert ce.requires_grad
    ce.backward()
    assert gate.proj.weight.grad is not None
    assert float(gate.proj.weight.grad.abs().sum()) > 0.0
    assert all(p.grad is None for p in model.parameters())


def test_rollout_ce_with_hooks_off_carries_no_gate_gradient():
    model, tokenizer, gate, affect = _setup()
    prefix = sample_rollout_prefix(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vector=affect, device=CPU, generator=_gen(7),
    )
    ce_off = rollout_sequence_ce(
        model, prefix, gate=gate, affect_vector=affect, hooks_on=False, device=CPU
    )
    assert ce_off.requires_grad is False
    ce_on = rollout_sequence_ce(
        model, prefix, gate=gate, affect_vector=affect, hooks_on=True, device=CPU
    )
    # The hooks must actually move the loss, or the margin term is vacuous.
    assert abs(float(ce_on.detach()) - float(ce_off)) > 1e-6


# --- _step_ces: the branch the training loop actually calls -----------------


def test_step_ces_teacher_forcing_is_bit_identical_to_the_pre_t10_path():
    """Flag off ⇒ `_step_ces` reproduces the exact two calls the loop made
    before T10, to the bit, including the grad-carrying one."""
    model, tokenizer, gate, affect = _setup()
    ce_on, ce_off, info = _step_ces(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vec=affect, device=CPU, rollout=False,
    )
    assert info["mode"] == "teacher_forcing"
    assert info["skip_reason"] is None

    expected_on = listener_sequence_ce(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vector=affect, hooks_on=True, device=CPU,
        max_target_tokens=128,
    )
    with torch.no_grad():
        expected_off = listener_sequence_ce(
            model, tokenizer, CONTEXT, LONG_REPLY,
            gate=gate, affect_vector=affect, hooks_on=False, device=CPU,
            max_target_tokens=128,
        )
    assert torch.equal(ce_on.detach(), expected_on.detach())
    assert torch.equal(ce_off, expected_off)
    assert ce_on.requires_grad and not ce_off.requires_grad


def test_step_ces_teacher_forcing_ignores_a_generator_entirely():
    """Passing the rollout generator through a non-rollout step must not
    consume from it — the flag-off stream stays byte-for-byte identical."""
    model, tokenizer, gate, affect = _setup()
    g = _gen(21)
    before = g.get_state().clone()
    _step_ces(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vec=affect, device=CPU, rollout=False, generator=g,
    )
    assert torch.equal(g.get_state(), before)


def test_step_ces_rollout_scores_the_tail_and_differs_from_teacher_forcing():
    model, tokenizer, gate, affect = _setup()
    ce_on, ce_off, info = _step_ces(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vec=affect, device=CPU,
        rollout=True, generator=_gen(8),
    )
    assert info["mode"] == "rollout"
    assert info["generated_tokens"] > 0
    assert info["scored_tokens"] >= GATE_ROLLOUT_MIN_GOLD_TAIL
    assert ce_on.requires_grad and not ce_off.requires_grad

    tf_on, _, _ = _step_ces(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vec=affect, device=CPU, rollout=False,
    )
    assert float(ce_on.detach()) != float(tf_on.detach())


def test_step_ces_rollout_falls_back_to_teacher_forcing_on_a_short_reply():
    """The short-reply edge case is a fallback, not a dropped step: the sample
    still produces a gradient, and it is the teacher-forced one."""
    model, tokenizer, gate, affect = _setup()
    ce_on, ce_off, info = _step_ces(
        model, tokenizer, CONTEXT, SHORT_REPLY,
        gate=gate, affect_vec=affect, device=CPU,
        rollout=True, generator=_gen(10),
    )
    assert info["mode"] == "teacher_forcing"
    assert info["skip_reason"] == "gold_reply_too_short"
    assert ce_on.requires_grad

    expected_on = listener_sequence_ce(
        model, tokenizer, CONTEXT, SHORT_REPLY,
        gate=gate, affect_vector=affect, hooks_on=True, device=CPU,
        max_target_tokens=128,
    )
    assert torch.equal(ce_on.detach(), expected_on.detach())
    assert float(ce_off) == float(ce_off)  # not NaN


def test_step_ces_rollout_scores_hooks_on_and_off_on_the_same_context():
    """Both CEs must come from the same rolled-out context, or the distress
    margin compares two different quantities."""
    model, tokenizer, gate, affect = _setup()
    ce_on, ce_off, info = _step_ces(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vec=affect, device=CPU,
        rollout=True, generator=_gen(12),
    )
    assert info["mode"] == "rollout"
    # A hooks-off CE taken from the teacher-forced context would be scored over
    # a different (longer) target and would not match this one.
    tf_off = listener_sequence_ce(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vector=affect, hooks_on=False, device=CPU,
        max_target_tokens=128,
    )
    assert float(ce_off) != float(tf_off)
    assert torch.isfinite(ce_on) and torch.isfinite(ce_off)


def test_step_ces_rollout_leaves_llama_frozen():
    model, tokenizer, gate, affect = _setup()
    ce_on, ce_off, _ = _step_ces(
        model, tokenizer, CONTEXT, LONG_REPLY,
        gate=gate, affect_vec=affect, device=CPU,
        rollout=True, generator=_gen(13),
    )
    (ce_on + 0.0 * ce_off).backward()
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert gate.proj.weight.grad is not None
