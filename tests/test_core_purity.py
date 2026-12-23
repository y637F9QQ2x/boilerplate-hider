"""Static checks of the engineering rules: imports, stdlib-only core, Python 3.10 syntax, no global state."""

from __future__ import annotations

import ast
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(REPO, "boilerplate_hider")
CORE = os.path.join(PACKAGE, "core")
PACKAGE_NAME = os.path.basename(PACKAGE)


def python_files(*roots):
    found = []
    for root in roots:
        for directory, _dirs, files in os.walk(root):
            if "__pycache__" in directory:
                continue
            found.extend(os.path.join(directory, name) for name in sorted(files) if name.endswith(".py"))
    return sorted(found)


PLUGIN_FILES = python_files(PACKAGE) + [os.path.join(REPO, "__init__.py")]
CORE_FILES = python_files(CORE)
TEST_FILES = python_files(os.path.join(REPO, "tests"))


def parse(path, feature_version=None):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    kwargs = {} if feature_version is None else {"feature_version": feature_version}
    return source, ast.parse(source, filename=path, **kwargs)


def imported_modules(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield 0, alias.name
        elif isinstance(node, ast.ImportFrom):
            yield node.level, node.module or ""


def relative(path):
    return os.path.relpath(path, REPO)


def test_file_lists_are_complete():
    names = {relative(p).replace(os.sep, "/") for p in PLUGIN_FILES}
    for expected in (
        "__init__.py",
        "boilerplate_hider/__init__.py",
        "boilerplate_hider/plugin.py",
        "boilerplate_hider/bn_adapter.py",
        "boilerplate_hider/core/__init__.py",
        "boilerplate_hider/core/models.py",
        "boilerplate_hider/core/recognizers.py",
        "boilerplate_hider/core/engine.py",
    ):
        assert expected in names


@pytest.mark.parametrize("path", CORE_FILES, ids=relative)
def test_core_is_stdlib_only(path):
    _source, tree = parse(path)
    for level, module in imported_modules(tree):
        top = module.split(".")[0]
        assert top != "binaryninja", relative(path)
        if level == 0:
            assert top in sys.stdlib_module_names or top == "__future__", (relative(path), module)
        else:
            assert level == 1, "core modules import only siblings: %s" % relative(path)


@pytest.mark.parametrize("path", PLUGIN_FILES, ids=relative)
def test_plugin_imports_are_relative(path):
    _source, tree = parse(path)
    # Binary Ninja's UI package, imported lazily and only by the registration module
    ui = {"binaryninjaui"} if relative(path).replace(os.sep, "/") == "boilerplate_hider/plugin.py" else set()
    for level, module in imported_modules(tree):
        if level == 0:
            assert module.split(".")[0] != PACKAGE_NAME, (relative(path), module)
            assert module.split(".")[0] in sys.stdlib_module_names | {"__future__", "binaryninja"} | ui, module


def test_ui_package_is_imported_only_inside_a_function():
    """Loading the plugin headless must not touch binaryninjaui (it raises outside the UI)."""
    _source, tree = parse(os.path.join(PACKAGE, "plugin.py"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert not any(name.split(".")[0] == "binaryninjaui" for name in names)


@pytest.mark.parametrize("path", PLUGIN_FILES, ids=relative)
def test_only_adapter_and_plugin_import_binaryninja(path):
    _source, tree = parse(path)
    uses_bn = any(module.split(".")[0] == "binaryninja" for level, module in imported_modules(tree) if level == 0)
    if uses_bn:
        assert relative(path).replace(os.sep, "/") in ("boilerplate_hider/bn_adapter.py", "boilerplate_hider/plugin.py")


FORBIDDEN_MODULES = {
    "tomllib", "subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "requests", "ctypes", "pickle",
    "marshal", "shelve", "multiprocessing", "webbrowser", "asyncio", "builtins",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
FORBIDDEN_OS = ("system", "popen", "startfile", "fork", "forkpty", "remove", "unlink")


def forbidden_os_name(name):
    return name in FORBIDDEN_OS or name.startswith(("spawn", "exec"))
FORBIDDEN_TYPING = {"Self", "TypeAlias", "override", "TypeVarTuple", "Unpack", "LiteralString", "Never"}
FORBIDDEN_ATTRIBUTES = {("enum", "StrEnum"), ("itertools", "batched"), ("datetime", "UTC"), ("asyncio", "TaskGroup")}


@pytest.mark.parametrize("path", PLUGIN_FILES + TEST_FILES, ids=relative)
def test_python310_compatible_syntax(path):
    source, tree = parse(path, feature_version=(3, 10))
    for node in ast.walk(tree):
        assert not isinstance(node, getattr(ast, "TryStar", ())), "except* needs Python 3.11"
        assert not isinstance(node, getattr(ast, "TypeAlias", ())), "type statements need Python 3.12"
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            assert not getattr(node, "type_params", None), "PEP 695 generics need Python 3.12"
        if isinstance(node, ast.JoinedStr):
            for value in node.values:
                if isinstance(value, ast.FormattedValue):
                    segment = ast.get_source_segment(source, value.value) or ""
                    assert "\\" not in segment, "backslash inside an f-string expression (Python 3.12+)"


@pytest.mark.parametrize("path", PLUGIN_FILES, ids=relative)
def test_no_forbidden_constructs(path):
    _source, tree = parse(path)
    for level, module in imported_modules(tree):
        if level == 0:
            assert module.split(".")[0] not in FORBIDDEN_MODULES, (relative(path), module)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in FORBIDDEN_CALLS, (relative(path), node.func.id)
        if isinstance(node, ast.ImportFrom) and node.module in ("typing", "typing_extensions"):
            assert not {a.name for a in node.names} & FORBIDDEN_TYPING, relative(path)
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                assert (node.module, alias.name) not in FORBIDDEN_ATTRIBUTES, relative(path)
                assert not (node.module == "os" and forbidden_os_name(alias.name)), (relative(path), alias.name)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in FORBIDDEN_ATTRIBUTES, relative(path)
            assert not (node.value.id == "os" and forbidden_os_name(node.attr)), (relative(path), node.attr)
        assert forbidden_builtin_access(node) is None, (relative(path), forbidden_builtin_access(node))


_BUILTINS_NAMES = ("builtins", "__builtins__")


def forbidden_builtin_access(node):
    """Name of a forbidden builtin reached through the builtins module, else None.

    Catches ``builtins.eval``, ``getattr(builtins, "exec")`` /
    ``getattr(__builtins__, "exec")``, ``__builtins__["compile"]``,
    ``__builtins__.__dict__["eval"]`` and ``vars(__builtins__)["exec"]``.
    Attributes of other objects (``re.compile``) are not flagged.  Any
    import of the ``builtins`` module is rejected through FORBIDDEN_MODULES.
    """
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id in _BUILTINS_NAMES and node.attr in FORBIDDEN_CALLS:
            return node.attr
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
        target, name = node.args[0], node.args[1]
        if (
            isinstance(target, ast.Name) and target.id in _BUILTINS_NAMES
            and isinstance(name, ast.Constant) and name.value in FORBIDDEN_CALLS
        ):
            return name.value
    if isinstance(node, ast.Subscript) and _builtins_namespace(node.value):
        key = node.slice
        if isinstance(key, ast.Constant) and key.value in FORBIDDEN_CALLS:
            return key.value
    return None


def _builtins_namespace(node):
    """``__builtins__``, ``<builtins>.__dict__`` or ``vars(<builtins>)``."""
    if isinstance(node, ast.Name):
        return node.id == "__builtins__"
    if isinstance(node, ast.Attribute) and node.attr == "__dict__":
        return isinstance(node.value, ast.Name) and node.value.id in _BUILTINS_NAMES
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "vars" and len(node.args) == 1:
        return isinstance(node.args[0], ast.Name) and node.args[0].id in _BUILTINS_NAMES
    return False


@pytest.mark.parametrize(
    "source, found",
    [
        ("builtins.eval('1')", "eval"),
        ("import builtins\nbuiltins.exec", "exec"),
        ("getattr(builtins, 'exec')('x')", "exec"),
        ("getattr(__builtins__, '__import__')", "__import__"),
        ("__builtins__['compile']", "compile"),
        ("__builtins__.input()", "input"),
        ("re.compile('x')", None),
        ("getattr(obj, 'eval')", None),
        ("getattr(builtins, name)", None),
        ("getattr(builtins)", None),
        ("builtins.len([])", None),
        ("__builtins__['len']", None),
        ("table['eval']", None),
        ("__builtins__[key]", None),
        ("__builtins__.__dict__['eval']", "eval"),
        ("builtins.__dict__['exec']", "exec"),
        ("vars(__builtins__)['compile']", "compile"),
        ("vars(builtins)['__import__']", "__import__"),
        ("__builtins__.__dict__['len']", None),
        ("vars(obj)['eval']", None),
        ("obj.__dict__['eval']", None),
        ("vars()['eval']", None),
    ],
)
def test_forbidden_builtin_access_detection(source, found):
    hits = {forbidden_builtin_access(node) for node in ast.walk(ast.parse(source))} - {None}
    assert hits == ({found} if found else set())


@pytest.mark.parametrize(
    "source",
    [
        "import builtins",
        "import builtins as b\nb.eval('1')",
        "from builtins import eval as evaluate",
        "from builtins import *",
    ],
)
def test_builtins_module_imports_are_forbidden(source):
    """Aliased and from-imports of the builtins module cannot slip past test_no_forbidden_constructs."""
    tops = {module.split(".")[0] for level, module in imported_modules(ast.parse(source)) if level == 0}
    assert tops & FORBIDDEN_MODULES == {"builtins"}


def test_forbidden_os_names():
    for name in ("system", "popen", "startfile", "fork", "forkpty", "remove", "unlink", "execv", "execvpe", "spawnv", "spawnlp"):
        assert forbidden_os_name(name), name
    for name in ("path", "environ", "sep", "walk", "getcwd"):
        assert not forbidden_os_name(name), name


@pytest.mark.parametrize("path", [p for p in PLUGIN_FILES if os.path.basename(p) != "__init__.py" or "core" in p], ids=relative)
def test_modules_use_postponed_annotations(path):
    _source, tree = parse(path)
    futures = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    assert any(a.name == "annotations" for n in futures for a in n.names), relative(path)


_MUTABLE_FACTORIES = {"list", "dict", "set", "bytearray", "defaultdict", "OrderedDict", "deque", "Counter"}


@pytest.mark.parametrize("path", CORE_FILES, ids=relative)
def test_core_has_no_module_level_mutable_state(path):
    _source, tree = parse(path)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            if names == ["__all__"]:
                continue
            value = node.value
            assert not isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)), (relative(path), names)
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
                assert value.func.id not in _MUTABLE_FACTORIES, (relative(path), names)
        if isinstance(node, ast.Global):  # pragma: no cover - would be caught below anyway
            raise AssertionError("global statement in core: %s" % relative(path))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Global), "global statement in %s" % relative(path)


def test_root_init_has_the_required_guard():
    """Only a missing ``binaryninja`` is tolerated; any other ImportError is re-raised."""
    source, tree = parse(os.path.join(REPO, "__init__.py"))
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.Try)
    assert len(tree.body[0].handlers) == 1
    handler = tree.body[0].handlers[0]
    assert isinstance(handler.type, ast.Name) and handler.type.id == "ImportError"
    assert handler.name == "_exc"
    assert len(handler.body) == 1 and isinstance(handler.body[0], ast.If)
    condition = ast.get_source_segment(source, handler.body[0].test) or ""
    assert "__package__" in condition and '"binaryninja"' in condition
    raised = handler.body[0].body
    assert len(raised) == 1 and isinstance(raised[0], ast.Raise) and raised[0].exc is None, "a bare raise"
    assert not handler.body[0].orelse
    assert "from .boilerplate_hider.plugin import register as _r" in source


def _text(name):
    with open(os.path.join(REPO, name), encoding="utf-8", newline="") as handle:
        return handle.read()


def test_gitattributes_forces_lf():
    assert _text(".gitattributes") == "* text=auto eol=lf\n"


def test_ci_runs_every_os_and_python_version():
    ci = _text(os.path.join(".github", "workflows", "ci.yml"))
    assert "fail-fast: false" in ci
    assert "os: [ubuntu-latest, windows-latest]" in ci
    assert "macos" not in ci.lower(), "CI runs on Ubuntu and Windows only"
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in ci
    assert "python -m coverage run -m pytest tests/ -v" in ci and "python -m coverage report" in ci


def test_release_workflow_uses_the_vector35_action():
    assert "Vector35/plugin_actions@v1" in _text(os.path.join(".github", "workflows", "release.yml"))


def test_pyproject_header_and_coverage_gate():
    """Parsed as text: tomllib needs Python 3.11."""
    pyproject = _text("pyproject.toml")
    assert pyproject.splitlines()[0] == "# Boilerplate Hider is a Binary Ninja plugin, not an installable Python distribution."
    report = pyproject.split("[tool.coverage.report]", 1)[1].split("\n[", 1)[0]
    assert "fail_under = 90" in report.splitlines()
    assert 'include = ["boilerplate_hider/core/*"]' in report.splitlines()


def test_no_ai_attribution_or_bylines():
    """Docs and code carry no AI attribution and no author byline (the copyright notice is enough)."""
    banned = ("co-authored-by", "generated with", "cl" + "aude", "anthro" + "pic", "chat" + "gpt", "open" + "ai")
    for path in [os.path.join(REPO, "README.md"), os.path.join(REPO, "plugin.json")] + PLUGIN_FILES:
        with open(path, encoding="utf-8") as handle:
            text = handle.read().lower()
        assert not [phrase for phrase in banned if phrase in text], relative(path)
    # the copyright holder is named in LICENSE and plugin.json only; the README ends with the license line
    readme = _text("README.md")
    assert "Kazuma Matsumoto" not in readme
    assert readme.endswith("\n\nMIT, see [LICENSE](LICENSE).\n")


def test_package_version_matches_manifest():
    import json

    from boilerplate_hider import __version__

    with open(os.path.join(REPO, "plugin.json"), encoding="utf-8") as handle:
        assert json.load(handle)["version"] == __version__
