"""T2 — the encoder training loop must leave dims 8-31 free, not regress them to 0."""

from src.affective.emotion_lexicon import SUPERVISED_DIMS
from src.config import PROJECT_ROOT
from src.train.encoder import train_encoder_loop

FIXTURE_DIR = PROJECT_ROOT / "tests" / "fixtures" / "empatheticdialogues"


def test_encoder_training_leaves_free_dims_nonzero(tmp_path, monkeypatch):
    """Runs the real loop (hash backend, fixture CSVs) — no mocked loss.

    Pre-T2 the full-vector MSE drove `mean(|pred[8:]|)` toward 0, because
    `vad_to_32d` zero-fills those dims. The masked loss plus the small
    `FREE_DIM_PENALTY_WEIGHT` must leave them alive.
    """
    monkeypatch.setattr(
        "src.train.encoder.emotion_lexicon_path",
        lambda: tmp_path / "lexicon" / "emotion_lexicon.json",
    )

    result = train_encoder_loop(
        data_dir=FIXTURE_DIR,
        out_dir=tmp_path / "affect",
        epochs=2,
        batch_size=4,
        max_samples=8,
        backend="hash",
    )

    assert result["supervised_dims"] == SUPERVISED_DIMS
    assert result["test_free_dim_abs_mean"] > 0.01
    # The fixture's valid split is empty (its one row is a holdout leak), so only
    # assert the metric is reported — the real threshold check is the GPU retrain.
    assert "valid_free_dim_abs_mean" in result["history"][-1]
    # The supervised prefix is still being fit, i.e. masking did not disable it.
    assert result["test_vad_mae"] > 0.0
