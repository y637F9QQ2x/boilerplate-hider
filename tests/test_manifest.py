from __future__ import annotations

import ast
import json
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(REPO, "plugin.json")

REQUIRED_KEYS = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
ALLOWED_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
ALLOWED_PLATFORMS = {"Darwin", "Linux", "Windows"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "vector35", "vector 35", "plugin", "extension")
VERSION_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")

MIT_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _no_duplicates(pairs):
    keys = [key for key, _value in pairs]
    assert len(keys) == len(set(keys)), "duplicate keys in plugin.json"
    return dict(pairs)


@pytest.fixture(scope="module")
def manifest():
    with open(MANIFEST_PATH, "rb") as handle:
        raw = handle.read()
    assert not raw.startswith(b"\xef\xbb\xbf"), "plugin.json must not start with a BOM"
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates)


def test_required_keys_and_types(manifest):
    for key, expected_type in REQUIRED_KEYS.items():
        assert key in manifest, key
        value = manifest[key]
        assert isinstance(value, expected_type) and not isinstance(value, bool), (key, value)
    assert set(manifest) == set(REQUIRED_KEYS), "unexpected keys: %s" % sorted(set(manifest) - set(REQUIRED_KEYS))


def test_metadata_values(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert set(manifest["platforms"]) <= ALLOWED_PLATFORMS
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert manifest["author"] == "Kazuma Matsumoto"
    assert manifest["longdescription"] == ""
    assert manifest["name"] == "Boilerplate Hider"
    assert manifest["description"] == "Hide stack-cookie, canary, CFG-check and stack-probe lines in HLIL"
    assert 0 < len(manifest["description"]) <= 80


def test_type_list(manifest):
    types = manifest["type"]
    assert types and all(isinstance(t, str) for t in types)
    assert set(types) <= ALLOWED_TYPES
    assert len(types) == len(set(types))
    assert types == ["helper"]


def test_version(manifest):
    assert VERSION_RE.fullmatch(manifest["version"])
    assert manifest["version"] == "1.0.0"
    with open(os.path.join(REPO, "boilerplate_hider", "__init__.py"), encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    versions = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__version__" for t in node.targets)
    ]
    assert versions == [manifest["version"]]


def test_name_has_no_forbidden_words(manifest):
    name = manifest["name"].lower()
    for word in FORBIDDEN_NAME_WORDS:
        assert word not in name, word
    assert manifest["name"].strip() == manifest["name"] and 0 < len(manifest["name"]) <= 64


def test_install_instructions_and_dependencies(manifest):
    assert set(manifest["installinstructions"]) == set(manifest["platforms"])
    assert all(isinstance(v, str) for v in manifest["installinstructions"].values())
    assert manifest["dependencies"] == {}


def test_license(manifest):
    assert manifest["license"]["name"] == "MIT"
    assert set(manifest["license"]) == {"name", "text"}
    with open(os.path.join(REPO, "LICENSE"), encoding="utf-8", newline="") as handle:
        license_file = handle.read()
    assert license_file == MIT_TEXT
    assert manifest["license"]["text"] == license_file == MIT_TEXT


def test_repository_files_exist():
    for name in ("__init__.py", "plugin.json", "LICENSE", "README.md", "pyproject.toml", ".gitignore"):
        assert os.path.isfile(os.path.join(REPO, name)), name
    with open(os.path.join(REPO, ".gitignore"), encoding="utf-8") as handle:
        ignored = set(handle.read().split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage"} <= ignored
    with open(os.path.join(REPO, "pyproject.toml"), encoding="utf-8") as handle:
        pyproject = handle.read()
    assert '[tool.pytest.ini_options]\ntestpaths = ["tests"]\naddopts = "--import-mode=importlib -q"' in pyproject


def _readme():
    with open(os.path.join(REPO, "README.md"), encoding="utf-8") as handle:
        return handle.read()


def test_readme_documents_every_setting_and_command():
    from boilerplate_hider import plugin

    readme = _readme()
    for key, properties in plugin.SETTINGS:
        assert "`%s`" % key in readme, key
        row = [line for line in readme.splitlines() if line.startswith("| `%s`" % key)][0]
        assert json.dumps(properties["default"]) in row, (key, row)
    for command in plugin.COMMAND_NAMES:
        assert command.split("\\")[-1] in readme, command


def test_readme_lists_every_recognised_symbol():
    from boilerplate_hider.core import names

    readme = _readme()
    families = (
        names.COOKIE_SYMBOLS,
        names.GS_CHECK_SYMBOLS,
        names.GS_FAILURE_SYMBOLS,
        names.STACK_GUARD_SYMBOLS,
        names.STACK_FAIL_SYMBOLS,
        names.CFG_CHECK_SYMBOLS,
        names.CFG_DISPATCH_SYMBOLS,
        names.PROBE_SYMBOLS,
    )
    for family in families:
        for symbol in family:
            assert symbol in readme, symbol
    # mixed-case names are listed in their usual spelling (__SEH_epilog4_GS, _RTC_CheckEsp)
    lowered = readme.lower()
    for family in (names.GS_EPILOG_SYMBOLS, names.GS_PROLOG_SYMBOLS, names.RTC_CHECK_SYMBOLS, names.FASTFAIL_SYMBOLS):
        for symbol in family:
            assert symbol in lowered, symbol
    from boilerplate_hider.core.recognizers import ALL_PATTERNS

    for pattern in ALL_PATTERNS:
        assert "`%s`" % pattern in readme, pattern
    for register, offsets in names.TLS_GUARD_OFFSETS.items():
        for offset in offsets:
            spelling = "%s:0x%x" % (register, offset) if register in ("fs", "gs") else "%s%s0x%x" % (register, "-" if offset < 0 else "+", abs(offset))
            assert spelling in readme, spelling
