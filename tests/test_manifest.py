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
    assert manifest["version"] == "1.0.5"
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
    for platform, text in manifest["installinstructions"].items():
        assert text == "Install via the Extension Manager (Plugins > Manage Extensions).", platform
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


def _section(readme, heading):
    """The text of one ``## heading`` section (up to the next ``## `` heading)."""
    return readme.split("\n## %s\n" % heading, 1)[1].split("\n## ", 1)[0]


def test_readme_explains_installation_before_the_commands():
    readme = _readme()
    installation = " ".join(_section(readme, "Installation").split())
    assert "Extension Manager (Plugins > Manage Extensions)" in installation
    assert "user plugins folder" in installation
    assert readme.index("\n## Installation\n") < readme.index("\n## Commands\n")


def test_readme_discloses_that_names_are_trusted():
    """A binary can name its own code like a runtime routine; the README must say so."""
    limitations = " ".join(_section(_readme(), "Limitations").split())
    assert "a binary can give its own code a runtime name" in limitations
    assert "`__chkstk`" in limitations and "calls to it are then hidden" in limitations
    assert "switch the layer off" in limitations
    from boilerplate_hider.bn_adapter import MAX_RUNTIME_ROUTINE_BYTES

    assert MAX_RUNTIME_ROUTINE_BYTES == 1024 and "larger than 1 KiB" in limitations
    assert "Imports are trusted by name" in limitations


def test_readme_describes_only_released_behaviour():
    readme = _readme()
    assert "showMarkers" not in readme and "earlier versions" not in readme
    intro = " ".join(readme.split("\n## ", 1)[0].split())
    assert "Apply Runtime Prototypes..." in intro, "the one command that changes the database"


def test_readme_development_section_matches_ci():
    development = _section(_readme(), "Development")
    assert "python -m coverage run -m pytest tests/ -v" in development
    assert "python -m coverage report" in development
    assert "--cov" not in development, "CI does not use pytest-cov"
    assert "| `BN_PYTHON_DIR` |" in development
    assert "| `BOILERPLATE_HIDER_PERF` |" in development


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


# --------------------------------------------------------------------------
# Extension Manager text, prior art and third-party material
# --------------------------------------------------------------------------
# claims of priority or superiority (ordinary words such as "first line" are fine)
SUPERLATIVES = re.compile(
    r"\bthe first\b|\bfirst (?:plugin|tool|extension)\b|\bonly (?:plugin|tool|extension)\b|\bbest\b|"
    r"\bbetter than\b|\bfaster than\b|\bsuperior\b|\bstate of the art\b",
    re.IGNORECASE,
)


def test_longdescription_is_accurate_markdown(manifest):
    """A non-empty longdescription replaces the README in the Extension Manager (where relative links break)."""
    from boilerplate_hider import plugin

    long = manifest["longdescription"]
    assert 100 <= len(long) < 4000
    assert "## Features" in long and "## Usage" in long
    assert "Plugins > Boilerplate Hider" in long and "Settings > Boilerplate Hider" in long
    for command in plugin.COMMAND_NAMES:
        assert command.split("\\")[-1] in long, command
    assert "](" not in long, "no links: the README's relative links do not work in the Extension Manager"
    assert "angr" in long and "dewolf" in long and "no code from them is used" in long
    assert not SUPERLATIVES.findall(long)


def test_readme_credits_prior_art_modestly():
    prior = " ".join(_section(_readme(), "Prior art").split())
    for name in ("[angr](https://github.com/angr/angr) (BSD-2-Clause)", "StackCanarySimplifier", "WinStackCanarySimplifier",
                 "[dewolf](https://github.com/fkie-cad/dewolf) (LGPL-2.1)", "Fraunhofer FKIE", "remove_stack_canary"):
        assert name in prior, name
    assert "No code from these projects is used; this implementation follows the public documentation" in prior
    assert "not affiliated with or endorsed by" in prior
    assert not SUPERLATIVES.findall(_readme())


def test_readme_settings_mention_the_old_keys():
    settings = " ".join(_section(_readme(), "Settings").split())
    assert "`boilerplateHider.*`" in settings and "alias" in settings


def test_test_data_is_our_own_and_small():
    """No third-party binaries or their decompiled code; every data file has a recorded origin and stays small."""
    tests = os.path.join(REPO, "tests")
    with open(os.path.join(tests, "PROVENANCE.md"), encoding="utf-8") as handle:
        provenance = handle.read()
    for name in ("vectors.py", "vectors_base.py", "captured_vectors.py", "fixtures/src/*.c"):
        assert "`%s`" % name in provenance, name
    assert "tests/PROVENANCE.md" in _section(_readme(), "License")
    third_party = ("udfs" + ".sys", "ntos" + "krnl", "find" + "str", "cmd" + ".exe", "Udf" + "Is8dot3")
    for root, dirs, files in os.walk(tests):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache")]
        for file_name in files:
            path = os.path.join(root, file_name)
            assert os.path.getsize(path) <= 64 * 1024, path
            if file_name.endswith((".py", ".md", ".c")):
                with open(path, encoding="utf-8") as handle:
                    text = handle.read()
                assert not [marker for marker in third_party if marker in text], path


def test_shipped_files_carry_no_personal_paths():
    # assembled from parts so that this file does not match itself
    patterns = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in (r"[a-z]:[\\/]+" + "users" + r"[\\/]", r"[a-z]:[\\/]+" + "tools" + r"[\\/]", "/" + "home/", "/" + "Users/")
    ]
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".pytest_cache", "htmlcov")]
        for file_name in files:
            if not file_name.endswith((".py", ".md", ".json", ".toml", ".yml", ".c", ".txt", "LICENSE")):
                continue
            path = os.path.join(root, file_name)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            assert not [p.pattern for p in patterns if p.search(text)], path
