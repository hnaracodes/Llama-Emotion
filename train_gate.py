"""
Train AffectiveGate on frozen Llama with encoder-derived affect vectors (M1 Track I).

Usage:
  modal run train_gate.py
  modal run train_gate.py --max-samples 50 --epochs 1
  modal run train_gate.py --no-use-snn        # T5 ablation arm (encoder -> gate)
  modal run train_gate.py --rollout --epochs 2  # T10 scheduled sampling (needs >=2 epochs)
  py -3 train_gate.py --local --fixture   # requires CUDA; CI uses tests only
"""

from __future__ import annotations

import json

from src.common import app
from src.config import (
    GATE_ROLLOUT_ENABLED,
    GATE_TRAIN_EPOCHS,
    GATE_TRAIN_MAX_SAMPLES,
    GATE_USE_SNN,
)
from src.runtime_paths import empatheticdialogues_dir, gate_ckpt_dir
from src.train import modal_jobs as _modal_jobs  # noqa: F401
from src.train.gate import train_gate_loop
from src.train.modal_jobs import train_gate_remote


@app.local_entrypoint(name="train_gate")
def main(
    max_samples: int = GATE_TRAIN_MAX_SAMPLES,
    epochs: int = GATE_TRAIN_EPOCHS,
    use_snn: bool = GATE_USE_SNN,
    rollout: bool = GATE_ROLLOUT_ENABLED,
    out_subdir: str = "",
):
    if rollout and epochs <= 1:
        raise SystemExit(
            "--rollout with --epochs 1 is pure teacher forcing: the ramp is zero "
            "for every epoch when epochs <= GATE_ROLLOUT_START_EPOCH. Use --epochs 2 "
            "or higher, or drop --rollout."
        )
    print(
        json.dumps(
            train_gate_remote.remote(
                max_samples=max_samples,
                epochs=epochs,
                use_snn=use_snn,
                rollout=rollout,
                out_subdir=out_subdir,
            ),
            indent=2,
        )
    )


def train_local(
    *,
    fixture: bool = False,
    max_samples: int = 20,
    epochs: int = 1,
    use_snn: bool = GATE_USE_SNN,
    rollout: bool = GATE_ROLLOUT_ENABLED,
) -> dict:
    from src.config import PROJECT_ROOT

    data_dir = (
        PROJECT_ROOT / "tests" / "fixtures" / "empatheticdialogues"
        if fixture
        else empatheticdialogues_dir()
    )
    return train_gate_loop(
        data_dir=data_dir,
        out_dir=gate_ckpt_dir(),
        max_samples=max_samples,
        epochs=epochs,
        backend="hash" if fixture else None,
        use_snn=use_snn,
        rollout=rollout,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--local", action="store_true")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--max-samples", type=int, default=20)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--no-use-snn", dest="use_snn", action="store_false", default=GATE_USE_SNN)
    p.add_argument("--rollout", action="store_true", default=GATE_ROLLOUT_ENABLED)
    args = p.parse_args()
    if args.local:
        print(
            json.dumps(
                train_local(
                    fixture=args.fixture,
                    max_samples=args.max_samples,
                    epochs=args.epochs,
                    use_snn=args.use_snn,
                    rollout=args.rollout,
                ),
                indent=2,
            )
        )
