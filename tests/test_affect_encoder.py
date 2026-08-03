"""Tests for AffectEncoder."""

import numpy as np
import torch
import torch.nn.functional as F

from src.affective.emotion_lexicon import (
    SUPERVISED_DIMS,
    _masked_mse,
    lexicon_metadata,
)
from src.affective.encoder import AffectEncoder, lexicon_baseline_vector
from src.config import AFFECT_DIM


def test_encode_text_shape():
    enc = AffectEncoder(output_dim=AFFECT_DIM, backend="hash")
    vec = enc.encode_text("I feel anxious about tomorrow.")
    assert vec.shape == (AFFECT_DIM,)


def test_encode_transcript_timesteps():
    enc = AffectEncoder(backend="hash")
    msgs = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    traj = enc.encode_transcript(msgs)
    assert traj.shape == (2, AFFECT_DIM)


def test_checkpoint_roundtrip(tmp_path):
    enc = AffectEncoder(backend="hash")
    path = tmp_path / "encoder.pt"
    enc.save_checkpoint(path, extra={"valid_vad_mse": 0.1})
    loaded, meta = AffectEncoder.load_checkpoint(path)
    assert meta["supervision"] == "empatheticdialogues_v1"
    enc.eval()
    loaded.eval()
    t = "test utterance"
    np.testing.assert_allclose(enc.encode_text(t), loaded.encode_text(t), rtol=1e-5)


def test_lexicon_baseline_differs_by_emotion():
    a = lexicon_baseline_vector("anxious")
    b = lexicon_baseline_vector("grateful")
    assert not np.allclose(a[:3], b[:3])


def test_free_dims_are_not_supervised_to_zero():
    """T2: the label vector zero-fills dims 8-31, so the loss must ignore them.

    Two predictions that agree on the supervised prefix but differ wildly in the
    free dims must be indistinguishable to the training objective.
    """
    target = torch.zeros(AFFECT_DIM)
    target[:SUPERVISED_DIMS] = 0.5

    pred_a = torch.zeros(AFFECT_DIM)
    pred_a[:SUPERVISED_DIMS] = 0.4
    pred_b = pred_a.clone()
    pred_b[SUPERVISED_DIMS:] = 3.0

    assert float(_masked_mse(pred_a, target)) == float(_masked_mse(pred_b, target))
    # The pre-T2 objective did distinguish them — that is exactly the bug.
    assert float(F.mse_loss(pred_b, target)) > float(F.mse_loss(pred_a, target))


def test_masked_mse_still_penalizes_the_supervised_prefix():
    """The mask must not weaken supervision on dims 0-7."""
    target = torch.zeros(AFFECT_DIM)
    target[:SUPERVISED_DIMS] = 0.5
    close = torch.zeros(AFFECT_DIM)
    close[:SUPERVISED_DIMS] = 0.45
    far = torch.zeros(AFFECT_DIM)

    assert float(_masked_mse(close, target)) < float(_masked_mse(far, target))
    assert float(_masked_mse(target, target)) == 0.0


def test_lexicon_metadata_reports_supervised_dims():
    meta = lexicon_metadata()
    assert meta["supervised_dims"] == SUPERVISED_DIMS
    assert meta["vad_dims"] + meta["macro_bucket_dims"] == list(range(SUPERVISED_DIMS))
    assert meta["learned_dims"] == list(range(SUPERVISED_DIMS, AFFECT_DIM))
