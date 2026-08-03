"""Every root script must declare a uniquely-named Modal local entrypoint.

All root scripts share one `src.common.app`. Modal derives an entrypoint's tag
from the decorated function's name unless `name=` is passed, and every root
script here decorates a function called `main`. So a bare
`@app.local_entrypoint()` registers the tag "main", and importing any two such
modules into one process raises:

    modal.exception.InvalidError: Duplicate local entrypoint name: main

This is not hypothetical. It bit two separate workstreams during the T4/T5 and
T12/T13 tasks, and before those the suite only passed because pytest happened
not to import two offending modules in the same session — a property of
collection order, not of the code.

`test_every_root_entrypoint_declares_an_explicit_name` is the load-bearing one:
a *single* new bare entrypoint collides with nothing and would slip past a pure
duplicate check, then break the next one added. Requiring an explicit name
fails at the moment the mistake is made rather than one commit later.

Named entrypoints do not change how scripts are invoked: `modal run script.py`
still resolves a module's own entrypoint at top priority (Modal registers it
under the module-level attribute `main` as well as `app.<name>`).
`modal run script.py::<name>` also works.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _root_scripts_with_entrypoints() -> list[Path]:
    found = []
    for path in sorted(REPO.glob("*.py")):
        if "local_entrypoint" in path.read_text(encoding="utf-8"):
            found.append(path)
    return found


def _entrypoint_decorators(path: Path) -> list[ast.Call | ast.Attribute]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            if isinstance(target, ast.Attribute) and target.attr == "local_entrypoint":
                out.append(dec)
    return out


def test_repo_has_root_scripts_to_check():
    """Guard the guard: a glob that silently matches nothing proves nothing."""
    assert len(_root_scripts_with_entrypoints()) >= 10


def test_every_root_entrypoint_declares_an_explicit_name():
    offenders = []
    for path in _root_scripts_with_entrypoints():
        for dec in _entrypoint_decorators(path):
            named = isinstance(dec, ast.Call) and any(
                kw.arg == "name" for kw in dec.keywords
            )
            if not named:
                offenders.append(path.name)
    assert offenders == [], (
        "These root scripts use a bare @app.local_entrypoint(), which registers "
        f"the tag 'main' on the shared app: {sorted(set(offenders))}. Pass an "
        "explicit name=, e.g. @app.local_entrypoint(name='phase1a')."
    )


def test_declared_entrypoint_names_are_unique():
    names: dict[str, str] = {}
    collisions = []
    for path in _root_scripts_with_entrypoints():
        for dec in _entrypoint_decorators(path):
            if not isinstance(dec, ast.Call):
                continue
            for kw in dec.keywords:
                if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                    name = kw.value.value
                    if name in names:
                        collisions.append(f"{name}: {names[name]} and {path.name}")
                    names[name] = path.name
    assert collisions == [], f"Duplicate entrypoint names: {collisions}"


def test_all_root_scripts_import_together():
    """The real failure mode, reproduced end to end.

    The AST checks above can be satisfied by names that are unique in source but
    still collide at runtime (say, two scripts both computing a name). This
    imports every root script into one interpreter, which is exactly what pytest
    does across a session, and is what actually raised InvalidError.
    """
    modules = [p.stem for p in _root_scripts_with_entrypoints()]
    for name in modules:
        try:
            importlib.import_module(name)
        except ImportError as exc:  # optional deps (e.g. vllm) are not the point here
            pytest.skip(f"{name} has an unmet import dependency: {exc}")

    from src.common import app

    registered = set(app.registered_entrypoints)
    assert len(registered) >= len(modules), (
        f"Imported {len(modules)} root scripts but only {len(registered)} distinct "
        f"entrypoints registered: {sorted(registered)}"
    )
