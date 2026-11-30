"""Import the repository root the way Binary Ninja does: as a package with an arbitrary name."""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import pytest

import binaryninja

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MENU = "Boilerplate Hider"
EXPECTED_COMMANDS = {
    MENU + "\\Report Current Function": "function",
    MENU + "\\Show Cleaned HLIL": "function",
    MENU + "\\Scan All Functions": "view",
    MENU + "\\Scan All Functions and Export JSON...": "view",
    MENU + "\\Apply Runtime Prototypes...": "view",
}
EXPECTED_SETTINGS = {
    "boilerplateHider.msvcGs": ("boolean", True),
    "boilerplateHider.gccStackProtector": ("boolean", True),
    "boilerplateHider.cfg": ("boolean", True),
    "boilerplateHider.chkstk": ("boolean", True),
    "boilerplateHider.msvcEhProlog": ("boolean", False),
    "boilerplateHider.msvcRtc": ("boolean", False),
    "boilerplateHider.markers": ("string", "per function"),
    "boilerplateHider.maxStatements": ("number", 20000),
}


def load_root(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def forget(name):
    for key in list(sys.modules):
        if key == name or key.startswith(name + "."):
            del sys.modules[key]


@pytest.fixture
def package_name():
    name = "bph_%s" % uuid.uuid4().hex[:16]
    yield name
    forget(name)


def plugin_of(name):
    return sys.modules[name + ".boilerplate_hider.plugin"]


def test_import_registers_commands_settings_and_render_layer(package_name):
    assert binaryninja.PluginCommand.registered == []
    load_root(package_name)
    assert {c.name: c.kind for c in binaryninja.PluginCommand.registered} == EXPECTED_COMMANDS
    plugin = plugin_of(package_name)
    assert plugin.__name__ == package_name + ".boilerplate_hider.plugin"
    assert plugin._REGISTERED is True
    assert all(callable(c.action) and callable(c.is_valid) and c.description for c in binaryninja.PluginCommand.registered)
    assert len(binaryninja.RenderLayer.registered) == 1
    layer = binaryninja.RenderLayer.registered[0]
    assert layer.name == MENU and isinstance(layer, plugin.RENDER_LAYER)
    assert layer.default_enable_state == binaryninja.RenderLayerDefaultEnableState.EnabledByDefaultRenderLayerDefaultEnableState


def test_second_call_is_a_noop(package_name):
    load_root(package_name)
    plugin = plugin_of(package_name)
    commands = list(binaryninja.PluginCommand.registered)
    schema = dict(binaryninja.Settings._schema)
    layers = list(binaryninja.RenderLayer.registered)
    assert plugin.register() is False
    assert plugin.register() is False
    assert binaryninja.PluginCommand.registered == commands
    assert binaryninja.Settings._schema == schema
    assert binaryninja.RenderLayer.registered == layers


def test_settings_are_registered(package_name):
    load_root(package_name)
    settings = binaryninja.Settings()
    assert binaryninja.Settings._groups == {"boilerplateHider": MENU}
    for key, (kind, default) in EXPECTED_SETTINGS.items():
        assert settings.contains(key), key
        properties = binaryninja.Settings._schema[key]
        assert properties["type"] == kind and properties["default"] == default
        assert properties["title"] and properties["description"]
    assert binaryninja.Settings._schema["boilerplateHider.maxStatements"]["minValue"] == 100
    assert set(binaryninja.Settings._schema) == set(EXPECTED_SETTINGS)


def test_independent_installs_register_separately(package_name):
    second = package_name + "_b"
    try:
        load_root(package_name)
        load_root(second)
        assert len(binaryninja.PluginCommand.registered) == 2 * len(EXPECTED_COMMANDS)
        assert plugin_of(package_name) is not plugin_of(second)
    finally:
        forget(second)


def test_missing_binaryninja_is_tolerated(package_name, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)
    module = load_root(package_name)
    assert module.__name__ == package_name
    assert package_name + ".boilerplate_hider.plugin" not in sys.modules
    assert binaryninja.PluginCommand.registered == []


def test_core_imports_without_binaryninja(package_name, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)
    load_root(package_name)
    engine_module = importlib.import_module(package_name + ".boilerplate_hider.core.engine")
    assert engine_module.HiderEngine().names


def test_missing_render_layer_api_is_tolerated(package_name, monkeypatch):
    monkeypatch.delattr(binaryninja, "RenderLayer")
    load_root(package_name)
    assert len(binaryninja.PluginCommand.registered) == len(EXPECTED_COMMANDS)
    assert plugin_of(package_name).RENDER_LAYER is None
    assert any(level == "warn" and "RenderLayer" in text for level, text in binaryninja.LOG)


def test_registered_actions_work(package_name):
    from hlil_builder import from_rows

    import vectors

    load_root(package_name)
    commands = {c.name: c for c in binaryninja.PluginCommand.registered}
    bv = binaryninja.BinaryView(b"\x00" * 16, filename="C:/samples/udfs.sys")
    function = binaryninja.Function(bv, 0x14003E568, "UdfQuickGrowSession")
    from_rows(vectors.UDF_QUICK_GROW_SESSION.rows, function=function)
    bv.add_function_object(function)
    report = commands[MENU + "\\Report Current Function"]
    assert report.is_valid(bv, function) is True and report.is_valid(bv, None) is False
    report.action(bv, function)
    assert bv.reports[-1][0] == "Boilerplate Hider: udfs.sys / UdfQuickGrowSession"
    assert "3 of 20 statements hidden (MSVC_GS: 3)." in bv.reports[-1][1]
    commands[MENU + "\\Show Cleaned HLIL"].action(bv, function)
    assert "__security_cookie" not in bv.text_reports[-1][1]
    scan = commands[MENU + "\\Scan All Functions"]
    assert scan.is_valid(bv) is True and scan.is_valid(None) is False
    scan.action(bv)
    assert "Functions scanned: 1 (analysed: 1, skipped: 0, failed: 0)" in bv.reports[-1][1]
