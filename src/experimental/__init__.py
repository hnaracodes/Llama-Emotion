"""Exploratory code that is deliberately NOT wired into any trained path.

Nothing in this package may be imported by `src/train/`, `src/chat/`,
`src/serve/`, `src/benchmark/`, or the root `benchmark_phase_*.py` scripts.
If a module here becomes load-bearing, move it out of `src/experimental/`
so its status is unambiguous.
"""
