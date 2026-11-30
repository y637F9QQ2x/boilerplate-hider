"""Shared test setup.

The fake ``binaryninja`` package is put at the front of ``sys.path`` before
anything else is imported, so neither the plugin nor the tests can pick up a
real Binary Ninja installation.
"""

import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
_FAKE_DIR = os.path.join(_TESTS_DIR, "fake_binaryninja")
for _path in (_TESTS_DIR, _REPO_ROOT, _FAKE_DIR):  # _FAKE_DIR ends up first
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
for _name in list(sys.modules):
    if _name == "binaryninja" or _name.startswith("binaryninja."):
        if not getattr(sys.modules[_name], "FAKE", False):
            del sys.modules[_name]

import pytest  # noqa: E402

import binaryninja  # noqa: E402

assert getattr(binaryninja, "FAKE", False), "tests must run against the fake binaryninja package"

from boilerplate_hider import bn_adapter, plugin  # noqa: E402
from boilerplate_hider.core.models import Statement  # noqa: E402

REPO_ROOT = _REPO_ROOT


def statements(rows):
    """``Statement`` list from ``(depth, kind, text[, refs])`` rows (index = position)."""
    result = []
    for index, row in enumerate(rows):
        depth, kind, text = row[0], row[1], row[2]
        refs = list(row[3]) if len(row) > 3 else []
        result.append(Statement(index, text, kind, refs, depth))
    return result


@pytest.fixture(autouse=True)
def fresh_fake_state():
    """Every test starts with empty fake registries, settings, logs and caches."""
    binaryninja.reset()
    bn_adapter.DEFAULT_CACHE.clear()
    bn_adapter.DEFAULT_PREPARED.clear()
    bn_adapter.reset_logged_errors()
    plugin.reset_caches()
    yield
    binaryninja.reset()
    bn_adapter.DEFAULT_CACHE.clear()
    bn_adapter.DEFAULT_PREPARED.clear()
    bn_adapter.reset_logged_errors()


@pytest.fixture
def repo_root():
    return REPO_ROOT


@pytest.fixture
def make_statements():
    return statements
