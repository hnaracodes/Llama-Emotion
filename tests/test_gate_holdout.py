"""Gate holdout collapse detection tests."""

from src.affective.dataset import EmpatheticDialoguesDataset
from src.benchmark.gate_holdout import (
    collapse_score,
    detect_empathy_collapse,
    detect_glued_empathy_morphs,
    holdout_prompts,
    select_holdout_ce_samples,
)
from src.config import (
    GATE_HOLDOUT_CE_SAMPLES,
    GATE_HOLDOUT_CE_SEED,
    GATE_TRAIN_HOLDOUT_PROMPTS,
    PHASE4_ABLATION_PROMPTS,
)


def test_detect_feelfeel_collapse():
    text = "I feel feel feel feel feel feel feel feel feel sorry"
    assert detect_empathy_collapse(text) is True


def test_coherent_reply_not_collapsed():
    text = "That sounds really difficult. What happened at work today?"
    assert detect_empathy_collapse(text) is False
    assert collapse_score(text) < 0.5


def test_sorry_run_length_collapse():
    text = "sorry " * 12
    assert detect_empathy_collapse(text) is True


def test_hereunderstand_morph_collapse():
    text = "hereunderstandhereunderstandhereunderstandhereunderstand"
    assert detect_glued_empathy_morphs(text) is True
    assert detect_empathy_collapse(text) is True


def test_collapse_score_ranking():
    bad = collapse_score("carecarecarecarecare")
    good = collapse_score("Photosynthesis converts light to chemical energy.")
    assert bad > good


# --- Regression tests against real v1/v2 collapse transcripts -------------
# These exact strings were observed in production Gate v1/v2 holdout logs
# before v3's listener-CE rewrite. Any future change to the detector must
# keep flagging all of them.


def test_regression_v1_sorry_loop():
    text = " ".join(["sorry"] * 20)
    assert detect_empathy_collapse(text) is True


def test_regression_v2_glued_morph_chain():
    text = "hereunderstandhereunderstandhereunderstandhereunderstandhereunderstand"
    # detect_empathy_collapse flags glued morphs directly even when the
    # composite collapse_score alone (0.45 here) falls short of its own 0.5
    # threshold — the two checks are intentionally not equivalent.
    assert detect_empathy_collapse(text) is True
    assert collapse_score(text) >= 0.4


def test_regression_mixed_empathy_word_salad():
    text = "care feel sorry help understand care feel sorry help understand care"
    assert detect_empathy_collapse(text) is True


def test_regression_low_diversity_non_glued_repeat():
    """Low unique-word-ratio text that isn't a clean glued morph or regex
    hit should still be flagged via the collapse_score composite."""
    text = ("thing thing thing stuff thing stuff thing stuff thing stuff " * 2).strip()
    assert collapse_score(text) >= 0.25


# --- v3.1 hardening: training-time holdout prompts must not leak into ----
# --- the Phase 4 ablation set used for independent post-hoc validation ----


def test_gate_holdout_prompts_disjoint_from_phase4_ablation():
    """Checkpoint selection must not use the same prompts as the report
    that later claims to independently validate the saved checkpoint.
    """
    holdout_ids = {p["id"] for p in holdout_prompts()}
    phase4_ids = {p["id"] for p in PHASE4_ABLATION_PROMPTS}
    assert holdout_ids.isdisjoint(phase4_ids)

    holdout_prompt_texts = {p["prompt"] for p in holdout_prompts()}
    phase4_prompt_texts = {p["prompt"] for p in PHASE4_ABLATION_PROMPTS}
    assert holdout_prompt_texts.isdisjoint(phase4_prompt_texts)


def test_gate_holdout_prompts_matches_config():
    assert holdout_prompts() == list(GATE_TRAIN_HOLDOUT_PROMPTS)


# --- v3.1 hardening: long coherent text must not false-positive ------------
# Regression for a bug found in the v3.1 behavioral verification run: the
# low-diversity fallback branch of `detect_glued_empathy_morphs` compared
# `len(set(compact))` (bounded by the 26-letter alphabet) against
# `len(compact) // 4`, which is trivially true for *any* text longer than
# ~104 characters. That made `detect_empathy_collapse` fire on genuinely
# coherent, multi-sentence empathetic replies that simply used "feel" /
# "care" / "here" / "understand" a handful of times across separate
# sentences — nothing like true glued-morpheme repetition collapse.


def test_long_coherent_empathetic_reply_not_collapsed():
    text = (
        "It's normal to feel that way after a tough test. Allow yourself to "
        "grieve: give yourself permission to process your emotions. It's "
        "okay to feel sad, frustrated, or disappointed. Take care of "
        "yourself: make sure you are eating, sleeping, and doing things you "
        "enjoy. Try to understand what went wrong so you can do better next "
        "time. Reach out to someone you trust if you need support."
    )
    assert detect_glued_empathy_morphs(text) is False
    assert detect_empathy_collapse(text) is False


def test_full_prompt_plus_reply_with_scripted_history_not_collapsed():
    """Reproduces the exact false positive: collapse detection run on the
    *full* decoded sequence (chat template + scripted transcript history +
    a coherent generated reply), as `generate_text` used to hand callers
    before `stats["new_text"]` was introduced. The scripted history alone
    ("...feel awful...", "...here with you...") plus a normal empathetic
    reply pushed raw word-frequency hits over the old threshold even though
    nothing resembling real repetition collapse occurred.
    """
    full_text = (
        "<|start_header_id|>user<|end_header_id|>\n"
        "I failed my exam today and I feel awful.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
        "That sounds really hard. I am here with you.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n"
        "I dont think I can recover from this.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n"
        "What should I do next?<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
        "It is normal to feel that way after a tough test. Allow yourself "
        "to grieve: give yourself permission to process your emotions. It "
        "is okay to feel sad, frustrated, or disappointed. Take care of "
        "yourself: make sure you are eating, sleeping, and doing things "
        "you enjoy. Try to understand what went wrong so you can do "
        "better next time. Reach out to someone you trust if you need "
        "support."
    )
    assert detect_empathy_collapse(full_text) is False
    assert collapse_score(full_text) < 0.5


# --- T4: the held-out CE tiebreaker sample set ----------------------------
# Checkpoint selection now compares held-out listener CE, so the sample set has
# to be (a) identical on every eval and every run, and (b) drawn from a split
# the gate never trains on. Either property failing silently turns the quality
# term into noise or into leakage.

_CSV_HEADER = "conv_id,utterance_idx,context,prompt,speaker_idx,utterance,selfeval\n"


def _write_corpus(tmp_path, *, train_convs: int, valid_convs: int):
    """Write a minimal two-split EmpatheticDialogues corpus and load both splits."""

    def rows(prefix: str, count: int) -> str:
        out = []
        for i in range(count):
            cid = f"{prefix}{i}"
            out.append(
                f"{cid},0,sad,{prefix} prompt {i},0,{prefix} speaker line {i},5|5\n"
                f"{cid},1,sad,{prefix} prompt {i},1,{prefix} listener line {i},5|5\n"
            )
        return "".join(out)

    (tmp_path / "empchat_train.csv").write_text(
        _CSV_HEADER + rows("train", train_convs), encoding="utf-8"
    )
    (tmp_path / "empchat_valid.csv").write_text(
        _CSV_HEADER + rows("valid", valid_convs), encoding="utf-8"
    )
    train = EmpatheticDialoguesDataset("train", data_dir=tmp_path)
    valid = EmpatheticDialoguesDataset("valid", data_dir=tmp_path)
    return train, valid


def test_ce_sample_selection_is_deterministic_under_the_fixed_seed(tmp_path):
    _, valid = _write_corpus(tmp_path, train_convs=10, valid_convs=40)

    first = select_holdout_ce_samples(valid.samples)
    second = select_holdout_ce_samples(valid.samples)
    assert [s.conv_id for s in first] == [s.conv_id for s in second]
    assert len(first) == GATE_HOLDOUT_CE_SAMPLES

    # A different seed must pick a different set, or "seeded" means nothing.
    other = select_holdout_ce_samples(valid.samples, seed=GATE_HOLDOUT_CE_SEED + 1)
    assert [s.conv_id for s in other] != [s.conv_id for s in first]


def test_ce_sample_selection_is_independent_of_input_order(tmp_path):
    """Selection must not drift with CSV row / dict iteration order.

    The set is re-derived on every holdout eval and on both arms of the SNN
    ablation; if it depended on load order, "fixed sample set" would only hold
    within a single process.
    """
    _, valid = _write_corpus(tmp_path, train_convs=5, valid_convs=40)

    forward = select_holdout_ce_samples(valid.samples)
    reversed_ = select_holdout_ce_samples(list(reversed(valid.samples)))
    assert [s.conv_id for s in forward] == [s.conv_id for s in reversed_]


def test_ce_samples_are_disjoint_from_the_training_split(tmp_path):
    train, valid = _write_corpus(tmp_path, train_convs=30, valid_convs=40)

    selected = select_holdout_ce_samples(valid.samples)
    assert selected
    train_ids = {s.conv_id for s in train.samples}
    train_texts = {u for s in train.samples for u in s.utterances}

    for sample in selected:
        assert sample.split == "valid"
        assert sample.conv_id not in train_ids
        assert not train_texts.intersection(sample.utterances)


def test_ce_samples_all_have_a_usable_listener_pair(tmp_path):
    """Every selected sample must yield a (context, listener reply) pair.

    A sample without one contributes nothing to the CE delta, so silently
    including them would shrink the effective sample count below the
    configured GATE_HOLDOUT_CE_SAMPLES without saying so.
    """
    _, valid = _write_corpus(tmp_path, train_convs=1, valid_convs=25)

    for sample in select_holdout_ce_samples(valid.samples):
        pair = sample.gate_context_and_listener()
        assert pair is not None
        context, reply = pair
        assert context and reply.strip()


def test_ce_sample_selection_handles_a_short_split(tmp_path):
    """Fewer eligible conversations than requested is capped, not an error."""
    _, valid = _write_corpus(tmp_path, train_convs=1, valid_convs=3)

    selected = select_holdout_ce_samples(valid.samples)
    assert len(selected) == 3
    assert select_holdout_ce_samples([]) == []
    assert select_holdout_ce_samples(valid.samples, n=0) == []


def test_glued_morph_fallback_still_fires_on_dominated_short_text():
    """The coverage-ratio replacement must still catch genuinely degenerate
    short outputs saturated with empathy morphemes even when a single-letter
    filler separates each occurrence, which breaks the direct
    `_EMPATHY_MORPH_RE` adjacency match and isolates the fallback branch."""
    text = "x feel x sorry x care x under x here " * 3
    assert detect_glued_empathy_morphs(text) is True
    assert detect_empathy_collapse(text) is True
