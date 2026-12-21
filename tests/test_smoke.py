"""Smoke tests: confirm the package is installed and every module imports.

These catch the most basic breakage (a typo, a missing file, a bad import)
before any real logic exists. Real tests get added module by module.
"""

import importlib

import pytest

MODULES: list[str] = [
    "ladder",
    "ladder.data",
    "ladder.clean",
    "ladder.curve",
    "ladder.pricing",
    "ladder.portfolio",
    "ladder.engine",
    "ladder.metrics",
    "ladder.scenarios",
    "ladder.strategies",
    "ladder.strategies.ladder",
    "ladder.strategies.tbill_roll",
    "ladder.strategies.bullet",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name: str) -> None:
    """Each module should import without raising an error."""
    importlib.import_module(module_name)
