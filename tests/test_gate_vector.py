"""Gate affect vector builder tests."""

from unittest.mock import MagicMock, patch

import numpy as np
import torch

from src.affective.encoder import AffectEncoder
from src.brain.lif_network import LIFAmygdala
from src.config import AFFECT_DIM
from src.train.gate_vector import build_gate_affect_vector


class _SpyAmygdala(LIFAmygdala):
    """Real LIF amygdala that counts every way the SNN path could touch it.

    A spy rather than a mock: the SNN arm still runs the genuine network, so
    the `use_snn=True` control below is a real end-to-end pass and the
    `use_snn=False` assertion is about the real call graph, not a stub.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.forward_calls = 0
        self.eval_calls = 0

    def forward(self, *args, **kwargs):
        self.forward_calls += 1
        return super().forward(*args, **kwargs)

    def eval(self):
        self.eval_calls += 1
        return super().eval()


def _messages():
    return [
        {"role": "user", "content": "I failed my exam today and I feel awful."},
        {"role": "assistant", "content": "That sounds really hard."},
        {"role": "user", "content": "I don't think I can recover from this."},
    ]


@patch("src.train.gate_vector.run_encoder_pipeline")
@patch("src.train.gate_vector.sequence_affective_vectors")
def test_build_gate_affect_vector_clips_norm(mock_seq, mock_pipe):
    pipe = {
        "spikes": np.zeros((4, AFFECT_DIM), dtype=np.float32),
        "affective_vectors": np.ones((4, AFFECT_DIM), dtype=np.float32) * 5.0,
    }
    mock_pipe.return_value = (pipe, "encoder:test")
    aff = np.ones(AFFECT_DIM, dtype=np.float32) * 5.0
    mock_seq.return_value = (np.stack([aff] * 4), ("m1", "m2"), {})

    encoder = MagicMock()
    amy = LIFAmygdala(input_dim=AFFECT_DIM, output_dim=AFFECT_DIM)
    vec, mem, out_pipe = build_gate_affect_vector(
        [{"role": "user", "content": "hello"}],
        encoder=encoder,
        amygdala=amy,
        device="cpu",
    )
    assert out_pipe is pipe
    assert mem == ("m1", "m2")
    assert vec.shape == (AFFECT_DIM,)
    assert float(torch.linalg.norm(vec).item()) <= 1.0 + 1e-5


# --- T5 SNN ablation: the encoder-direct arm must bypass the SNN entirely ---


def test_use_snn_false_never_touches_the_amygdala():
    """The ablation arm must skip the spiking path, not merely ignore its output.

    Real encoder, real pipeline, real LIF module — only the call counters are
    added. If `build_gate_affect_vector` ran the SNN and discarded the result,
    the arm would still pay for the SNN and the ablation would compare two
    configurations that both depend on it.
    """
    encoder = AffectEncoder(backend="hash")
    amy = _SpyAmygdala(input_dim=AFFECT_DIM, output_dim=AFFECT_DIM)

    vec, mem, pipe = build_gate_affect_vector(
        _messages(),
        encoder=encoder,
        amygdala=amy,
        device="cpu",
        use_snn=False,
    )

    assert amy.forward_calls == 0
    assert amy.eval_calls == 0
    assert mem is None
    assert vec.shape == (AFFECT_DIM,)
    assert vec.dtype == torch.float32
    assert float(torch.linalg.norm(vec).item()) <= 1.0 + 1e-5
    # The encoder pipeline itself still runs — the arm differs only after it.
    assert pipe["D"] == AFFECT_DIM
    assert pipe["T"] == len(_messages())


def test_use_snn_true_does_run_the_amygdala():
    """Control for the test above: the default arm really does use the SNN."""
    encoder = AffectEncoder(backend="hash")
    amy = _SpyAmygdala(input_dim=AFFECT_DIM, output_dim=AFFECT_DIM)

    vec, mem, _ = build_gate_affect_vector(
        _messages(),
        encoder=encoder,
        amygdala=amy,
        device="cpu",
        use_snn=True,
    )

    assert amy.forward_calls > 0
    assert mem is not None
    assert vec.shape == (AFFECT_DIM,)
    assert float(torch.linalg.norm(vec).item()) <= 1.0 + 1e-5


def test_use_snn_false_returns_the_encoders_last_vector_norm_clipped():
    """The ablation vector is the encoder's last affective vector, clipped."""
    encoder = AffectEncoder(backend="hash")
    amy = _SpyAmygdala(input_dim=AFFECT_DIM, output_dim=AFFECT_DIM)

    vec, _, pipe = build_gate_affect_vector(
        _messages(),
        encoder=encoder,
        amygdala=amy,
        device="cpu",
        use_snn=False,
    )

    expected = np.asarray(pipe["affective_vectors"][-1], dtype=np.float32)
    norm = float(np.linalg.norm(expected))
    if norm > 1.0:
        expected = expected / norm
    np.testing.assert_allclose(vec.numpy(), expected, atol=1e-6)


def test_snn_and_encoder_direct_arms_produce_different_vectors():
    """The two arms are genuinely different signals, not a relabelled default."""
    encoder = AffectEncoder(backend="hash")
    amy = LIFAmygdala(input_dim=AFFECT_DIM, output_dim=AFFECT_DIM)

    snn_vec, _, _ = build_gate_affect_vector(
        _messages(), encoder=encoder, amygdala=amy, device="cpu", use_snn=True
    )
    direct_vec, _, _ = build_gate_affect_vector(
        _messages(), encoder=encoder, amygdala=amy, device="cpu", use_snn=False
    )
    assert not torch.allclose(snn_vec, direct_vec, atol=1e-4)
