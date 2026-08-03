"""Spiking neural network amygdala and checkpoint I/O.

Local plasticity (STDP) is **not** here and is not in the trained path — the
amygdala is trained with Adam + BPTT + surrogate gradients. See
`src/experimental/stdp.py` (NEXT_STEPS.md T14 / R4).
"""
