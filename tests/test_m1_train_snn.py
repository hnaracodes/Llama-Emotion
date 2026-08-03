"""M1 — local SNN training smoke test."""

import math
from pathlib import Path

from src.affective.emotion_lexicon import SUPERVISED_DIMS
from src.brain.checkpoints import load_amygdala
from src.config import SNN_CKPT_DIR


def test_train_snn_fixture_creates_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.SNN_CKPT_DIR", tmp_path)
    from train_snn import train_local

    result = train_local(fixture=True, max_samples=4, epochs=1)
    assert Path(result["checkpoint"]).is_file()
    assert result["tribev2_used"] is False
    model, load = load_amygdala(path=Path(result["checkpoint"]), input_dim=32)
    assert load.source == "trained"


def test_train_snn_uses_streaming_regime_and_masked_loss(tmp_path, monkeypatch):
    """T7/T2 provenance: the loop must record the regime it actually trained in.

    BPTT now runs through `sequence_affective_vectors_differentiable`, so a
    non-finite train_mse here means the streaming graph is broken.
    """
    monkeypatch.setattr("src.config.SNN_CKPT_DIR", tmp_path)
    from train_snn import train_local

    result = train_local(fixture=True, max_samples=4, epochs=1)
    assert result["temporal_regime"] == "streaming"
    assert result["supervised_dims"] == SUPERVISED_DIMS
    train_mse = result["history"][-1]["train_mse"]
    assert math.isfinite(train_mse)
    assert train_mse >= 0.0
