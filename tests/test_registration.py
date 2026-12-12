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
    "boilerplate_hider.msvcGs": ("boolean", True),
    "boilerplate_hider.gccStackProtector": ("boolean", True),
    "boilerplate_hider.cfg": ("boolean", True),
    "boilerplate_hider.chkstk": ("boolean", True),
    "boilerplate_hider.msvcEhProlog": ("boolean", False),
    "boilerplate_hider.msvcRtc": ("boolean", False),
    "boilerplate_hider.markers": ("string", "per function"),
    "boilerplate_hider.maxStatements": ("number", 20000),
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
    assert binaryninja.Settings._groups == {"boilerplate_hider": MENU}
    for key, (kind, default) in EXPECTED_SETTINGS.items():
        assert settings.contains(key), key
        properties = binaryninja.Settings._schema[key]
        assert properties["type"] == kind and properties["default"] == default
        assert properties["title"] and properties["description"]
    assert binaryninja.Settings._schema["boilerplate_hider.maxStatements"]["minValue"] == 100
    assert set(binaryninja.Settings._schema) == set(EXPECTED_SETTINGS)


# --------------------------------------------------------------------------
# settings saved by release 1.0.0 (group "boilerplateHider")
# --------------------------------------------------------------------------
LEGACY = {key: "boilerplateHider." + key.partition(".")[2] for key in EXPECTED_SETTINGS}


def without_alias_support(monkeypatch):
    """A Binary Ninja that does not resolve "aliases": only the key itself is looked up."""
    monkeypatch.setattr(binaryninja.Settings, "_names", lambda self, key: [key])


def register_legacy_keys():
    """The 1.0.0 keys, still registered as keys of their own (for example by an old copy of the plugin)."""
    settings = binaryninja.Settings()
    settings.register_group("boilerplateHider", MENU)
    for key, legacy in LEGACY.items():
        kind, default = EXPECTED_SETTINGS[key]
        settings.register_setting(legacy, '{"title": "t", "type": "%s", "description": "d"}' % kind)


def test_every_key_names_its_1_0_0_key_as_an_alias(package_name):
    load_root(package_name)
    for key, legacy in LEGACY.items():
        assert binaryninja.Settings._schema[key]["aliases"] == [legacy], key
    assert plugin_of(package_name).legacy_key("boilerplate_hider.cfg") == "boilerplateHider.cfg"
    assert plugin_of(package_name).legacy_key("other.cfg") == "other.cfg"


def test_values_saved_by_1_0_0_still_apply(package_name):
    """Values in the settings file under the old keys reach the new keys through the aliases."""
    binaryninja.Settings._values["boilerplateHider.cfg"] = False
    binaryninja.Settings._values["boilerplateHider.maxStatements"] = 500
    binaryninja.Settings._values["boilerplateHider.markers"] = "off"
    load_root(package_name)
    plugin = plugin_of(package_name)
    assert "CFG" not in plugin.enabled_patterns() and plugin.max_statements() == 500 and plugin.marker_mode() == "off"


def test_registration_copies_old_user_values_once(package_name, monkeypatch):
    without_alias_support(monkeypatch)
    register_legacy_keys()
    values = binaryninja.Settings._values
    values.update({
        "boilerplateHider.cfg": False,
        "boilerplateHider.gccStackProtector": False,
        "boilerplateHider.maxStatements": 10**9,  # clamped to the maximum
        "boilerplateHider.msvcGs": False,
        "boilerplate_hider.msvcGs": True,  # already saved under the new key: kept
        "boilerplateHider.markers": "sometimes",  # not one of the choices: ignored
    })
    load_root(package_name)
    plugin = plugin_of(package_name)
    assert values["boilerplate_hider.cfg"] is False and values["boilerplate_hider.gccStackProtector"] is False
    assert values["boilerplate_hider.maxStatements"] == plugin.MAX_STATEMENTS
    assert values["boilerplate_hider.msvcGs"] is True and "boilerplate_hider.markers" not in values
    assert any(level == "info" and "carried 3 setting(s) over" in text for level, text in binaryninja.LOG)
    assert plugin._migrate_legacy_settings(binaryninja.Settings()) == 0, "running it again changes nothing"
    assert "CFG" not in plugin.enabled_patterns() and plugin.max_statements() == plugin.MAX_STATEMENTS


def test_old_per_binary_values_are_read_where_the_new_key_has_none(package_name, monkeypatch):
    without_alias_support(monkeypatch)
    register_legacy_keys()
    load_root(package_name)
    plugin = plugin_of(package_name)
    settings = binaryninja.Settings()
    view = binaryninja.BinaryView(b"")
    resource = binaryninja.SettingsScope.SettingsResourceScope
    settings.set_bool("boilerplateHider.chkstk", False, view, resource)
    assert "CHKSTK" not in plugin.enabled_patterns(view) and "CHKSTK" in plugin.enabled_patterns(None)
    settings.set_bool("boilerplate_hider.chkstk", True, view, resource)
    assert "CHKSTK" in plugin.enabled_patterns(view), "a value under the new key wins"


def test_migration_never_breaks_registration(package_name, monkeypatch):
    without_alias_support(monkeypatch)
    register_legacy_keys()
    binaryninja.Settings._values["boilerplateHider.cfg"] = False

    def broken(self, *args, **kwargs):
        raise RuntimeError("settings store unavailable")

    monkeypatch.setattr(binaryninja.Settings, "set_bool", broken)
    load_root(package_name)
    assert plugin_of(package_name)._REGISTERED is True
    assert any(level == "warn" and "could not carry the setting boilerplateHider.cfg" in text for level, text in binaryninja.LOG)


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


def test_import_errors_inside_the_plugin_are_not_hidden(package_name, monkeypatch):
    """Only a missing binaryninja is tolerated: a broken plugin module must fail loudly."""
    monkeypatch.setitem(sys.modules, package_name + ".boilerplate_hider.core.report", None)
    with pytest.raises(ImportError, match="core.report"):
        load_root(package_name)
    assert binaryninja.PluginCommand.registered == []


def test_entry_point_imported_as_a_plain_module_is_silent():
    """Without a package (``__package__`` empty) the relative import cannot work; nothing is raised."""
    spec = importlib.util.spec_from_file_location("__init__", os.path.join(REPO, "__init__.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module.__package__
    assert binaryninja.PluginCommand.registered == []


def test_readme_gives_the_full_menu_path_of_every_command():
    with open(os.path.join(REPO, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    for command in EXPECTED_COMMANDS:
        assert "Plugins > %s > %s" % (MENU, command.split("\\")[-1]) in readme, command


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
    bv = binaryninja.BinaryView(b"\x00" * 16, filename="C:/samples/driver.sys")
    function = binaryninja.Function(bv, 0x140002400, "send_packet")
    from_rows(vectors.GS_BASIC.rows, function=function)
    bv.add_function_object(function)
    report = commands[MENU + "\\Report Current Function"]
    assert report.is_valid(bv, function) is True and report.is_valid(bv, None) is False
    report.action(bv, function)
    assert bv.reports[-1][0] == "Boilerplate Hider: driver.sys / send_packet"
    assert "3 of 20 statements hidden (MSVC_GS: 3)." in bv.reports[-1][1]
    commands[MENU + "\\Show Cleaned HLIL"].action(bv, function)
    assert "__security_cookie" not in bv.text_reports[-1][1]
    scan = commands[MENU + "\\Scan All Functions"]
    assert scan.is_valid(bv) is True and scan.is_valid(None) is False
    scan.action(bv)
    assert "Functions scanned: 1 (analysed: 1, skipped: 0, failed: 0)" in bv.reports[-1][1]
