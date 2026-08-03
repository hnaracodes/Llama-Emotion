"""STDP updater tests (Track C-I1 exploratory).

`STDPUpdater` lives in `src/experimental/` because it is not part of the
trained path (NEXT_STEPS T14). `test_stdp_is_not_imported_by_production_code`
pins that; delete it only if R4 lands and STDP genuinely goes live.
"""

import ast
from pathlib import Path

import torch
import torch.nn as nn

from src.experimental.stdp import STDPUpdater


def test_stdp_ltp_pre_before_post():
    updater = STDPUpdater(a_ltp=0.1, a_ltd=0.0, w_min=-1.0, w_max=1.0)
    layer = nn.Linear(2, 2, bias=False)
    layer.weight.data.zero_()
    pre = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    post = torch.tensor([[0.0, 0.0], [0.0, 1.0]])
    delta = updater.update_linear(layer, pre, post)
    assert delta[1, 0] > 0
    assert layer.weight[1, 0] > 0


def test_stdp_clamps_weights():
    updater = STDPUpdater(a_ltp=10.0, a_ltd=0.0, w_min=0.0, w_max=0.5)
    layer = nn.Linear(1, 1, bias=False)
    layer.weight.data.zero_()
    pre = torch.tensor([[1.0], [1.0]])
    post = torch.tensor([[1.0], [1.0]])
    updater.update_linear(layer, pre, post)
    assert layer.weight.max() <= 0.5


def test_stdp_is_not_imported_by_production_code():
    """The 'brain-inspired' claim must not silently become 'trained by STDP'.

    Checked against the AST rather than the raw text. A substring grep cannot
    tell an import from a docstring, so it fails on prose that exists precisely
    to state STDP is *not* in the trained path (e.g. ``src/brain/__init__.py``)
    — punishing the documentation T14 asked for. Imports, attribute access and
    bare names are what would make STDP live; those are what this checks.
    """
    repo = Path(__file__).resolve().parents[1]
    offenders = {}
    for path in repo.glob("src/**/*.py"):
        if "experimental" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                hits |= {a.name for a in node.names if "stdp" in a.name.lower()}
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if "stdp" in module.lower():
                    hits.add(module)
                hits |= {a.name for a in node.names if "stdp" in a.name.lower()}
            elif isinstance(node, ast.Name) and "stdp" in node.id.lower():
                hits.add(node.id)
            elif isinstance(node, ast.Attribute) and "stdp" in node.attr.lower():
                hits.add(node.attr)
        if hits:
            offenders[str(path.relative_to(repo))] = sorted(hits)
    assert offenders == {}, (
        f"STDP is used (not merely mentioned) outside src/experimental/: {offenders}. "
        "If this is intentional (NEXT_STEPS R4), move the module out of "
        "src/experimental/ and update this test."
    )
