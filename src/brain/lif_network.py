"""LIF spiking amygdala — maps spikes to 32-d affective state."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import snntorch as snn

from src.config import AFFECT_DIM, SNN_BETA, SNN_HIDDEN, SNN_THRESHOLD

MemState = tuple[Any, Any]


class LIFAmygdala(nn.Module):
    """
    Feedforward SNN: spike input (T, F) → hidden LIF → output LIF.
    Exposes firing rates and membrane summaries for affective_vector.
    """

    def __init__(
        self,
        input_dim: int = AFFECT_DIM,
        hidden_dim: int = SNN_HIDDEN,
        output_dim: int = AFFECT_DIM,
        beta: float = SNN_BETA,
        threshold: float = SNN_THRESHOLD,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.lif1 = snn.Leaky(beta=beta, threshold=threshold)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.lif2 = snn.Leaky(beta=beta, threshold=threshold)
        self.output_dim = output_dim
        self._mem_state: MemState | None = None

    def init_membrane(self) -> MemState:
        return self.lif1.init_leaky(), self.lif2.init_leaky()

    def reset_state(self) -> None:
        self._mem_state = None

    def forward(
        self,
        spikes: torch.Tensor,
        mem_state: MemState | None = None,
        *,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, dict] | Tuple[torch.Tensor, dict, MemState]:
        """
        Args:
            spikes: (T, F) or (B, T, F) — if 2D, batch dim added internally
            mem_state: optional (mem1, mem2) carry from prior forward
            return_state: if True, return updated membrane tuple
        """
        if spikes.dim() == 2:
            spikes = spikes.unsqueeze(0)
        x = spikes.float()
        if mem_state is None:
            mem1, mem2 = self.init_membrane()
        else:
            mem1, mem2 = mem_state
        spk2_hist = []
        mem2_hist = []

        for t in range(x.shape[1]):
            cur = x[:, t, :]
            cur = self.fc1(cur)
            spk1, mem1 = self.lif1(cur, mem1)
            cur = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur, mem2)
            spk2_hist.append(spk2)
            mem2_hist.append(mem2)

        spk2_stack = torch.stack(spk2_hist, dim=1)
        mem2_stack = torch.stack(mem2_hist, dim=1)
        firing_rate = spk2_stack.mean(dim=1)
        mem_summary = mem2_stack[:, -1, :]
        aff = 0.5 * firing_rate + 0.5 * mem_summary
        aff = aff.squeeze(0)

        stats = {
            "mean_firing_rate": float(spk2_stack.mean().item()),
            "firing_rate_per_dim": firing_rate.squeeze(0).detach().cpu().numpy(),
        }
        new_state = (mem1, mem2)
        self._mem_state = new_state
        if return_state:
            return aff, stats, new_state
        return aff, stats


def run_amygdala_on_spikes(
    spikes: np.ndarray | torch.Tensor,
    model: LIFAmygdala | None = None,
    mem_state: MemState | None = None,
    *,
    return_state: bool = False,
):
    """Run SNN on spike array (T, F)."""
    if model is None:
        model = LIFAmygdala(input_dim=spikes.shape[-1] if spikes.ndim > 1 else AFFECT_DIM)
    if isinstance(spikes, np.ndarray):
        spikes = torch.from_numpy(spikes.astype(np.float32))
    model.eval()
    with torch.no_grad():
        out = model(spikes, mem_state=mem_state, return_state=return_state)
    if return_state:
        aff, stats, new_state = out
        return aff.cpu().numpy().astype(np.float32), stats, new_state
    aff, stats = out
    return aff.cpu().numpy().astype(np.float32), stats


def _stream_affective_vectors(
    spikes: torch.Tensor,
    model: LIFAmygdala,
    mem_state: MemState | None = None,
) -> tuple[list[torch.Tensor], MemState | None, dict]:
    """One forward per timestep with the membrane carried across steps.

    The single shared implementation behind both `sequence_affective_vectors`
    (no-grad, numpy) and `sequence_affective_vectors_differentiable` (autograd,
    tensors), so the SNN cannot be trained under a different temporal regime
    than it runs under at inference (NEXT_STEPS.md T7).

    Returns the per-timestep affect tensors untouched — grad state, device and
    dtype are the caller's business.
    """
    state = mem_state
    affs: list[torch.Tensor] = []
    last_stats: dict = {}
    for t in range(int(spikes.shape[0])):
        aff, stats, state = model(spikes[t : t + 1], mem_state=state, return_state=True)
        affs.append(aff)
        last_stats = stats
    return affs, state, last_stats


def sequence_affective_vectors(
    spikes: torch.Tensor,
    model: LIFAmygdala,
    window: int = 8,
    mem_state: MemState | None = None,
) -> tuple[np.ndarray, MemState | None, dict]:
    """Streaming: one forward per timestep, membrane carried. One vector per t.

    Historical note (NEXT_STEPS.md T11): this used to re-run the SNN on the
    overlapping chunk `spikes[max(0, t-window+1) : t+1]` for every t *while also*
    carrying membrane state across those calls. Spike row k was therefore
    integrated once per window containing it — up to `window` times, ~8T
    membrane updates instead of T — which badly over-weighted recent input
    relative to the LIF equations. It is now a single streaming pass: windowed
    readout and membrane carryover are alternatives, not things to compose.

    `window` is accepted for backward compatibility and is ignored. Streaming
    needs no window: the membrane (beta=SNN_BETA, tau~9.5 steps) already *is*
    the temporal integrator. Callers should stop passing it.

    Note `stats["mean_firing_rate"]` now describes a single timestep rather than
    a windowed mean, so it is the instantaneous spike fraction (see T17).
    """
    del window  # deprecated, see docstring
    T = int(spikes.shape[0])
    out = np.zeros((T, model.output_dim), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        affs, state, last_stats = _stream_affective_vectors(
            spikes, model, mem_state=mem_state
        )
    for t, aff in enumerate(affs):
        out[t] = aff.detach().cpu().numpy()
    return out, state, last_stats


def sequence_affective_vectors_differentiable(
    spikes: torch.Tensor,
    model: LIFAmygdala,
    window: int = 8,
    mem_state: MemState | None = None,
) -> tuple[torch.Tensor, MemState | None, dict]:
    """Autograd-preserving sibling of `sequence_affective_vectors`.

    Identical streaming semantics — same shared loop body — but keeps the graph
    and returns a (T, output_dim) tensor so the SNN can be trained through the
    exact function it is deployed with (NEXT_STEPS.md T7). `window` is accepted
    and ignored, as in the no-grad version.
    """
    del window  # deprecated, see sequence_affective_vectors
    affs, state, last_stats = _stream_affective_vectors(
        spikes, model, mem_state=mem_state
    )
    if not affs:
        empty = torch.zeros(
            0, model.output_dim, dtype=torch.float32, device=spikes.device
        )
        return empty, state, last_stats
    return torch.stack(affs, dim=0), state, last_stats
