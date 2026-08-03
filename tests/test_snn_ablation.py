"""Pure-helper tests for the T5 SNN ablation harness.

Only the aggregation and reporting helpers are exercised here — the Modal
functions in `benchmark_phase_snn_ablation.py` need a GPU, a trained gate, and
a Llama checkpoint. The helpers below are the part that decides what the
published comparison table says, so they are worth testing on their own.
"""

import pytest

from benchmark_phase_snn_ablation import (
    ABLATION_ARMS,
    ARM_ENCODER_DIRECT,
    ARM_SNN,
    COMPARISON_METRICS,
    arm_out_dirname,
    arm_uses_snn,
    build_comparison_table,
    render_comparison_markdown,
    split_ce_sample_sets,
    summarize_arm,
    summarize_rows,
)
from src.affective.dataset import EmpatheticDialoguesDataset
from src.benchmark.gate_holdout import select_holdout_ce_samples


def _row(*, changed=True, collapsed=False, empathy=0.1, kl=0.3):
    return {
        "text_changed": changed,
        "collapse_detected": collapsed,
        "empathy_delta": empathy,
        "logit_kl": kl,
    }


def test_arm_identity():
    assert arm_uses_snn(ARM_SNN) is True
    assert arm_uses_snn(ARM_ENCODER_DIRECT) is False
    assert arm_out_dirname(ARM_SNN) != arm_out_dirname(ARM_ENCODER_DIRECT)
    with pytest.raises(ValueError):
        arm_uses_snn("not_an_arm")


def test_summarize_rows_aggregates_the_reported_metrics():
    rows = [
        _row(changed=True, collapsed=False, empathy=0.2, kl=0.4),
        _row(changed=False, collapsed=True, empathy=0.0, kl=0.2),
        _row(changed=True, collapsed=False, empathy=0.1, kl=0.6),
    ]
    out = summarize_rows(rows)
    assert out["rows"] == 3
    assert out["text_changed_count"] == 2
    assert out["fraction_text_changed"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["collapse_count"] == 1
    assert out["collapse_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert out["mean_empathy_delta"] == pytest.approx(0.1, abs=1e-4)
    assert out["mean_logit_kl"] == pytest.approx(0.4, abs=1e-6)


def test_summarize_rows_reports_none_not_zero_for_an_empty_block():
    """An unmeasured block must not read as a measured zero.

    Reporting 0.0 collapse rate for a block that never ran would be a false
    clean-run claim in the published table.
    """
    out = summarize_rows([])
    assert out["rows"] == 0
    for key in (
        "fraction_text_changed",
        "collapse_rate",
        "mean_empathy_delta",
        "mean_logit_kl",
    ):
        assert out[key] is None


def test_summarize_rows_skips_missing_kl_without_counting_it_as_zero():
    """Scenario rows carry no logit KL; they must not drag the mean toward 0."""
    rows = [_row(kl=0.5), {"text_changed": True, "empathy_delta": 0.0}]
    out = summarize_rows(rows)
    assert out["rows"] == 2
    assert out["mean_logit_kl"] == pytest.approx(0.5, abs=1e-6)


def test_summarize_arm_pools_blocks_and_keeps_them_separate():
    summary = summarize_arm(
        arm=ARM_SNN,
        blocks={
            "phase4_ablation": [_row(collapsed=True)],
            "scenario_holdout": [_row(), _row(), _row()],
        },
        holdout_ce_delta=0.125,
        holdout_ce_samples=16,
    )
    assert summary["arm"] == ARM_SNN
    assert summary["use_snn"] is True
    assert summary["holdout_ce_delta"] == pytest.approx(0.125)
    assert summary["holdout_ce_samples"] == 16
    assert summary["by_block"]["phase4_ablation"]["collapse_rate"] == 1.0
    assert summary["by_block"]["scenario_holdout"]["collapse_rate"] == 0.0
    assert summary["overall"]["rows"] == 4
    assert summary["overall"]["collapse_rate"] == pytest.approx(0.25)


def _arm_summaries(*, snn_ce, direct_ce, snn_collapsed=0, direct_collapsed=0):
    def blocks(collapsed):
        return {
            "scenario_holdout": [
                _row(collapsed=i < collapsed, empathy=0.1, kl=0.2) for i in range(4)
            ]
        }

    return {
        ARM_SNN: summarize_arm(
            arm=ARM_SNN,
            blocks=blocks(snn_collapsed),
            holdout_ce_delta=snn_ce,
            holdout_ce_samples=16,
        ),
        ARM_ENCODER_DIRECT: summarize_arm(
            arm=ARM_ENCODER_DIRECT,
            blocks=blocks(direct_collapsed),
            holdout_ce_delta=direct_ce,
            holdout_ce_samples=16,
        ),
    }


def test_build_comparison_table_covers_every_required_metric():
    table = build_comparison_table(_arm_summaries(snn_ce=0.4, direct_ce=0.1))
    metrics = [row["metric"] for row in table]
    assert metrics == [key for key, _desc, _hib in COMPARISON_METRICS]
    for required in (
        "holdout_ce_delta",
        "fraction_text_changed",
        "mean_logit_kl",
        "mean_empathy_delta",
        "collapse_rate",
    ):
        assert required in metrics
    for row in table:
        assert set(ABLATION_ARMS).issubset(row.keys())


def test_build_comparison_table_reports_a_signed_delta_only():
    """The table states the difference and the metric's direction, not a winner.

    Whichever way the ablation lands has to be readable off the same table, so
    no helper here is allowed to bake in an expected outcome.
    """
    table = build_comparison_table(_arm_summaries(snn_ce=0.4, direct_ce=0.1))
    ce_row = next(r for r in table if r["metric"] == "holdout_ce_delta")
    assert ce_row[ARM_SNN] == pytest.approx(0.4)
    assert ce_row[ARM_ENCODER_DIRECT] == pytest.approx(0.1)
    assert ce_row["delta_snn_minus_encoder_direct"] == pytest.approx(0.3)
    assert ce_row["higher_is_better"] is True
    assert "winner" not in ce_row

    collapse_row = next(r for r in table if r["metric"] == "collapse_rate")
    assert collapse_row["higher_is_better"] is False


def test_build_comparison_table_handles_a_null_result_symmetrically():
    """A dead-even ablation reports a zero delta, not a missing row."""
    table = build_comparison_table(_arm_summaries(snn_ce=0.2, direct_ce=0.2))
    ce_row = next(r for r in table if r["metric"] == "holdout_ce_delta")
    assert ce_row["delta_snn_minus_encoder_direct"] == pytest.approx(0.0)


def test_build_comparison_table_handles_a_missing_or_unmeasured_arm():
    summaries = _arm_summaries(snn_ce=None, direct_ce=0.1)
    del summaries[ARM_ENCODER_DIRECT]
    table = build_comparison_table(summaries)
    ce_row = next(r for r in table if r["metric"] == "holdout_ce_delta")
    assert ce_row[ARM_SNN] is None
    assert ce_row[ARM_ENCODER_DIRECT] is None
    assert ce_row["delta_snn_minus_encoder_direct"] is None


def test_render_comparison_markdown_is_a_complete_table():
    table = build_comparison_table(_arm_summaries(snn_ce=0.4, direct_ce=0.1))
    md = render_comparison_markdown(table)
    lines = md.splitlines()
    assert lines[0].startswith("| Metric |")
    assert lines[1] == "|---|---|---|---|---|"
    assert len(lines) == 2 + len(COMPARISON_METRICS)
    assert "holdout_ce_delta" in md
    assert "collapse_rate" in md
    assert all(row.count("|") == 6 for row in lines[2:])


def test_render_comparison_markdown_marks_unmeasured_cells():
    summaries = _arm_summaries(snn_ce=None, direct_ce=None)
    md = render_comparison_markdown(build_comparison_table(summaries))
    assert "n/a" in md


# --- the reported CE set must be clean of checkpoint-selection influence ---


def _valid_split(tmp_path, convs: int):
    header = "conv_id,utterance_idx,context,prompt,speaker_idx,utterance,selfeval\n"
    rows = "".join(
        f"v{i},0,sad,valid prompt {i},0,valid speaker line {i},5|5\n"
        f"v{i},1,sad,valid prompt {i},1,valid listener line {i},5|5\n"
        for i in range(convs)
    )
    (tmp_path / "empchat_valid.csv").write_text(header + rows, encoding="utf-8")
    return EmpatheticDialoguesDataset("valid", data_dir=tmp_path).samples


def test_report_ce_set_is_disjoint_from_the_selection_ce_set(tmp_path):
    """The headline CE number must not be measured on the samples that chose
    the checkpoint — that set is optimized against and reads high by
    construction."""
    samples = _valid_split(tmp_path, 60)
    selection, report = split_ce_sample_sets(samples)

    assert selection and report
    selection_ids = {s.conv_id for s in selection}
    report_ids = {s.conv_id for s in report}
    assert selection_ids.isdisjoint(report_ids)
    # The selection half must be exactly what gate training would have used.
    assert selection_ids == {s.conv_id for s in select_holdout_ce_samples(samples)}


def test_ce_set_split_is_deterministic(tmp_path):
    samples = _valid_split(tmp_path, 60)
    first = split_ce_sample_sets(samples)
    second = split_ce_sample_sets(samples)
    for a, b in zip(first, second):
        assert [s.conv_id for s in a] == [s.conv_id for s in b]


def test_ce_set_split_degrades_gracefully_on_a_tiny_split(tmp_path):
    """Too few conversations to fill both sets yields an empty report set, not
    an overlapping one."""
    samples = _valid_split(tmp_path, 4)
    selection, report = split_ce_sample_sets(samples)
    assert len(selection) == 4
    assert report == []
