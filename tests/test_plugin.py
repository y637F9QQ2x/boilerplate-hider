from __future__ import annotations

import json
import os

import pytest

import binaryninja as bn
import vectors
from hlil_builder import from_rows, linear_lines, text_of
from boilerplate_hider import plugin
from boilerplate_hider.core.report import scan_from_json


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.setattr(plugin, "RENDER_LAYER", None)
    monkeypatch.setattr(plugin, "BACKGROUND", None)
    monkeypatch.setattr(plugin, "_UI_NOTIFICATION", None)
    assert plugin.register() is True
    return plugin


def make_view(*vector_specs, filename="C:/samples/driver.sys"):
    view = bn.BinaryView(b"\x00" * 16, filename=filename)
    functions = []
    for number, (vector, name) in enumerate(vector_specs):
        function = bn.Function(view, 0x140001000 + number * 0x1000, name)
        from_rows(vector.rows, function.start, function)
        view.add_function_object(function)
        functions.append(function)
    return view, functions


def test_settings_schema_matches_patterns():
    assert [pattern for pattern, *_rest in plugin.PATTERN_SETTINGS] == [
        "MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "CHKSTK", "MSVC_EH_PROLOG", "MSVC_RTC",
    ]
    assert [default for *_rest, default in plugin.PATTERN_SETTINGS] == [True, True, True, True, False, False]
    from boilerplate_hider.core.recognizers import ALL_PATTERNS

    assert tuple(pattern for pattern, *_rest in plugin.PATTERN_SETTINGS) == ALL_PATTERNS
    keys = [key for key, _properties in plugin.SETTINGS]
    assert len(keys) == len(set(keys)) == 8
    for key, properties in plugin.SETTINGS:
        assert key.startswith(plugin.SETTINGS_GROUP + ".")
        assert {"title", "type", "default", "description"} <= set(properties)
        json.dumps(properties)


def test_engine_defaults_without_registered_settings():
    engine, limit = plugin.engine_for_view(None)
    assert engine.enabled_names() == ("MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "CHKSTK")
    assert limit == plugin.DEFAULT_MAX_STATEMENTS == 20000 and engine.max_statements == 20000


def test_engine_reads_global_and_view_settings(registered):
    settings = bn.Settings()
    settings.set_bool("boilerplate_hider.cfg", False)
    settings.set_integer("boilerplate_hider.maxStatements", 500)
    engine, limit = plugin.engine_for_view(None)
    assert engine.enabled_names() == ("MSVC_GS", "GCC_STACK_PROTECTOR", "CHKSTK") and limit == 500
    view = bn.BinaryView(b"")
    settings.set_bool("boilerplate_hider.msvcGs", False, view, bn.SettingsScope.SettingsResourceScope)
    settings.set_bool("boilerplate_hider.cfg", True, view, bn.SettingsScope.SettingsResourceScope)
    engine, _limit = plugin.engine_for_view(view)
    assert engine.enabled_names() == ("GCC_STACK_PROTECTOR", "CFG", "CHKSTK")
    assert plugin.engine_for_view(None)[0].enabled_names() == ("MSVC_GS", "GCC_STACK_PROTECTOR", "CHKSTK")


@pytest.mark.parametrize("value, expected", [(5, 100), (10_000_000, 200_000), ("x", 20000), (None, 20000), (1234, 1234)])
def test_max_statements_is_clamped(registered, value, expected):
    # "x" and None make the settings getter raise; the plugin falls back to the default
    bn.Settings._values["boilerplate_hider.maxStatements"] = value
    assert plugin.max_statements(None) == expected


@pytest.mark.parametrize("value, expected", [(True, 7), ("8", 8), ("12", 10), ("x", 7), (None, 7), (3, 5), (99, 10), (float("inf"), 7)])
def test_clamp(value, expected):
    assert plugin._clamp(value, 5, 10, 7) == expected


def test_settings_errors_fall_back_to_defaults(registered, monkeypatch):
    class Broken:
        def contains(self, key):
            raise RuntimeError("no settings")

    monkeypatch.setattr(bn, "Settings", Broken)
    assert plugin.enabled_patterns(None) == ["MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "CHKSTK"]
    assert plugin.max_statements(None) == 20000


def test_settings_without_resource_parameter(registered, monkeypatch):
    class OldSettings:
        def contains(self, key):
            return True

        def get_bool(self, key):
            return key != "boilerplate_hider.chkstk"

        def get_integer(self, key):
            return 300

    monkeypatch.setattr(bn, "Settings", OldSettings)
    view = object()
    # the old API reports True for every key but chkstk, so the opt-in patterns are on as well
    assert plugin.enabled_patterns(view) == ["MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "MSVC_EH_PROLOG", "MSVC_RTC"]
    assert plugin.max_statements(view) == 300


def test_non_boolean_setting_counts_as_enabled(registered, monkeypatch):
    class OddSettings:
        def contains(self, key):
            return True

        def get_bool(self, key, resource=None):
            return "yes"

    monkeypatch.setattr(bn, "Settings", OddSettings)
    assert plugin.enabled_patterns(None) == ["MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "CHKSTK"]


def test_report_command(registered):
    view, (function,) = make_view((vectors.GS_BASIC, "send_packet"))
    plugin._cmd_report(view, function)
    title, markdown, plaintext = view.reports[-1]
    assert title == "Boilerplate Hider: driver.sys / send_packet"
    assert markdown == plaintext and "cookie check" in markdown
    task = bn.BackgroundTaskThread.started[-1]
    assert task.finished and task.error is None and task.result.hidden_count == 3


def test_report_command_respects_settings(registered):
    bn.Settings().set_bool("boilerplate_hider.msvcGs", False)
    view, (function,) = make_view((vectors.GS_BASIC, "send_packet"))
    plugin._cmd_report(view, function)
    assert "No boilerplate recognised." in view.reports[-1][1]


def test_listing_command(registered):
    view, (function,) = make_view((vectors.GS_NORETURN_WITH_PROBE, "raise_fatal"))
    plugin._cmd_listing(view, function)
    title, text = view.text_reports[-1]
    assert title == "Boilerplate Hider: driver.sys / raise_fatal (cleaned HLIL)"
    assert "__chkstk" not in text and "var_38" not in text and "int32_t var_e8" in text


def test_scan_command(registered):
    view, _functions = make_view(
        (vectors.GS_BASIC, "send_packet"),
        (vectors.CFG_CHECKED_CALLBACK, "find_entry"),
        (vectors.GS_RUNTIME_ROUTINE, "__GSHandlerCheckCommon"),
    )
    plugin._cmd_scan(view)
    title, markdown, _plain = view.reports[-1]
    assert title == "Boilerplate Hider: driver.sys"
    assert "Functions scanned: 3 (analysed: 2, skipped: 1, failed: 0) - with hidden statements: 2" in markdown
    assert "## Skipped" in markdown and "compiler runtime routine" in markdown
    task = bn.BackgroundTaskThread.started[-1]
    assert task.progress_history[-1] == "Boilerplate Hider: 0/3 functions"


def test_scan_command_can_be_cancelled(registered, monkeypatch):
    view, _functions = make_view((vectors.GS_BASIC, "a"), (vectors.CFG_CHECKED_CALLBACK, "b"))
    original = plugin.HiderTask.is_cancelled
    monkeypatch.setattr(plugin.HiderTask, "is_cancelled", lambda self: True)
    plugin._cmd_scan(view)
    assert "stopped early" in view.reports[-1][1]
    monkeypatch.setattr(plugin.HiderTask, "is_cancelled", original)


def test_export_command_writes_readable_json(registered, tmp_path):
    view, _functions = make_view((vectors.GS_BASIC, "send_packet"), (vectors.CFG_CHECKED_CALLBACK, "find_entry"))
    path = tmp_path / "scan.json"
    bn.INTERACTION.save_filename = str(path)
    plugin._cmd_export(view)
    assert ("save", "Scan all functions and save as JSON", "JSON (*.json)", "driver-boilerplate.json") in bn.INTERACTION.prompts
    scan = scan_from_json(path.read_bytes())
    assert [function.name for function in scan.functions] == ["send_packet", "find_entry"]
    assert scan.totals()["hidden_statements"] == 4
    assert any(level == "info" and str(path) in text for level, text in bn.LOG)
    assert view.reports == []
    title, text, buttons, icon = bn.INTERACTION.message_boxes[-1]
    assert title == "Boilerplate Hider" and icon == bn.MessageBoxIcon.InformationIcon
    assert text.startswith("Scan saved to %s." % path)
    assert "4 boilerplate statement(s) hidden in 2 of 2 function(s)." in text and "cancelled" not in text


def test_export_command_reports_a_cancelled_scan(registered, tmp_path, monkeypatch):
    view, _functions = make_view((vectors.GS_BASIC, "a"), (vectors.CFG_CHECKED_CALLBACK, "b"))
    path = tmp_path / "partial.json"
    bn.INTERACTION.save_filename = str(path)
    monkeypatch.setattr(plugin.HiderTask, "is_cancelled", lambda self: True)
    plugin._cmd_export(view)
    assert scan_from_json(path.read_text(encoding="utf-8")).truncated is True
    text = bn.INTERACTION.message_boxes[-1][1]
    assert "The scan was cancelled after 0 of 2 function(s); the file is marked truncated." in text


def test_export_command_accepts_bytes_and_cancel(registered, tmp_path):
    view, _functions = make_view((vectors.PLAIN_FORWARDER, "forward_message"))
    bn.INTERACTION.save_filename = None
    plugin._cmd_export(view)
    assert bn.BackgroundTaskThread.started == []
    path = tmp_path / "bytes.json"
    bn.INTERACTION.save_filename = os.fsencode(str(path))
    plugin._cmd_export(view)
    assert scan_from_json(path.read_text(encoding="utf-8")).functions[0].name == "forward_message"


def test_task_failures_are_logged(registered, tmp_path):
    view, _functions = make_view((vectors.PLAIN_FORWARDER, "forward_message"))
    bn.INTERACTION.save_filename = str(tmp_path / "missing-dir" / "scan.json")
    plugin._cmd_export(view)
    task = bn.BackgroundTaskThread.started[-1]
    assert task.error and task.error.startswith(("FileNotFoundError", "OSError"))
    title, text, buttons, icon = bn.INTERACTION.message_boxes[-1]
    assert icon == bn.MessageBoxIcon.ErrorIcon and buttons == bn.MessageBoxButtonSet.OKButtonSet
    assert text.startswith("Could not write %s: " % (tmp_path / "missing-dir" / "scan.json"))
    assert any(level == "error" and "Could not write" in text for level, text in bn.LOG)


def test_missing_hlil_is_reported_in_a_message_box(registered):
    view, (function,) = make_view((vectors.PLAIN_FORWARDER, "sub_401000"))
    function.set_hlil(None)
    plugin._cmd_listing(view, function)
    task = bn.BackgroundTaskThread.started[-1]
    assert task.error.startswith("HiderError")
    title, text, _buttons, icon = bn.INTERACTION.message_boxes[-1]
    assert icon == bn.MessageBoxIcon.ErrorIcon
    assert text.startswith("No HLIL is available for sub_401000") and text.endswith(".")
    assert view.text_reports == []


def test_unexpected_errors_are_reported_and_logged(registered, monkeypatch):
    view, (function,) = make_view((vectors.PLAIN_FORWARDER, "f"))

    def explode(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(plugin.bn_adapter, "build_function_report", explode)
    plugin._cmd_report(view, function)
    text = bn.INTERACTION.message_boxes[-1][1]
    assert text == "Unexpected error (RuntimeError: kaboom). Details are in the log."
    assert any(level == "debug" and "Traceback" in line for level, line in bn.LOG)


def test_message_helpers_never_raise(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no UI")

    monkeypatch.setattr(bn, "show_message_box", broken)
    plugin.message("hello")
    assert plugin.ask("question?") is False
    assert plugin._sentence("") == "Failed." and plugin._sentence("x.") == "X."


def test_task_progress_and_cancel_helpers_are_defensive():
    task = plugin.HiderTask("x", lambda task: 1)

    class NoAttributes(plugin.HiderTask):
        def __getattribute__(self, name):
            if name == "cancelled":
                raise RuntimeError("gone")
            return object.__getattribute__(self, name)

        def __setattr__(self, name, value):
            if name == "progress":
                raise RuntimeError("gone")
            object.__setattr__(self, name, value)

    task.set_progress("working")
    assert task.progress == "Boilerplate Hider: working" and task.is_cancelled() is False
    odd = NoAttributes.__new__(NoAttributes)
    odd.set_progress("x")
    assert odd.is_cancelled() is False
    task.start()
    assert task.result == 1


def test_report_title():
    view = bn.BinaryView(b"", filename="/a/b.bin")
    assert plugin.report_title(view) == "Boilerplate Hider: b.bin"

    class Named:
        name = "main"

    assert plugin.report_title(view, Named()) == "Boilerplate Hider: b.bin / main"


def test_render_layer_registration_failure_is_logged(monkeypatch):
    class Failing(bn.RenderLayer):
        name = "x"

        @classmethod
        def register(cls):
            raise RuntimeError("duplicate layer")

    monkeypatch.setattr(plugin.bn_adapter, "make_render_layer_class", lambda provider, **kwargs: Failing)
    assert plugin._register_render_layer() is None
    assert any(level == "error" and "duplicate layer" in text for level, text in bn.LOG)


def test_registered_render_layer_uses_view_settings(registered):
    view, (function,) = make_view((vectors.GS_BASIC, "send_packet"))
    layer = bn.RenderLayer.registered[-1]
    lines = linear_lines(function.hlil_if_available, function)
    shown = layer.apply_to_high_level_il_body(function, lines)
    # by default one summary line marks the function: 3 lines go, 1 comes
    assert len(shown) == len(lines) - 3 + 1
    assert text_of(shown)[0] == "/* Boilerplate Hider: 3 statements hidden (MSVC_GS) */"
    assert sum("boilerplate" in text.lower() for text in text_of(shown)) == 1
    bn.Settings().set_string("boilerplate_hider.markers", "per run", view, bn.SettingsScope.SettingsResourceScope)
    plugin.reset_caches()  # render callbacks reuse settings for SETTINGS_TTL seconds
    shown = layer.apply_to_high_level_il_body(function, lines)
    assert len(shown) == len(lines) - 3 + 2, "the two hidden runs become two comment lines"
    assert text_of(shown)[0] == "/* 2 boilerplate statements hidden (MSVC_GS) */"
    assert "/* 1 boilerplate statement hidden (MSVC_GS) */" in text_of(shown)
    bn.Settings().set_string("boilerplate_hider.markers", "off", view, bn.SettingsScope.SettingsResourceScope)
    plugin.reset_caches()
    assert len(layer.apply_to_high_level_il_body(function, lines)) == len(lines) - 3
    bn.Settings().set_bool("boilerplate_hider.msvcGs", False, view, bn.SettingsScope.SettingsResourceScope)
    plugin.reset_caches()
    assert text_of(layer.apply_to_high_level_il_body(function, lines)) == text_of(lines)


def test_render_settings_are_reused_briefly(registered, monkeypatch):
    view = bn.BinaryView(b"")
    first = plugin.render_settings(view)
    assert plugin.render_settings(view) is first, "served from the short-lived cache"
    assert first[2].markers == "per function", "the default"
    bn.Settings().set_string("boilerplate_hider.markers", "off", view, bn.SettingsScope.SettingsResourceScope)
    assert plugin.render_settings(view)[2].markers == "per function", "still cached"
    clock = [plugin.time.monotonic() + plugin.SETTINGS_TTL + 1]
    monkeypatch.setattr(plugin.time, "monotonic", lambda: clock[0])
    refreshed = plugin.render_settings(view)
    assert refreshed[2].markers == "off" and refreshed[0] is first[0], "same engine for the same patterns"
    views = [bn.BinaryView(b"", filename="v%d" % number) for number in range(40)]  # kept alive: distinct hashes
    for other in views:
        plugin.render_settings(other)
    assert len(plugin._RENDER_SETTINGS) == 32

    class Unhashable:
        __hash__ = None  # type: ignore[assignment]

    assert plugin._view_key(Unhashable()) == 0


def test_engines_are_shared_per_configuration(registered):
    engine_a, _ = plugin.engine_for_view(None)
    engine_b, _ = plugin.engine_for_view(None)
    assert engine_a is engine_b
    assert engine_a.names == ("MSVC_GS", "GCC_STACK_PROTECTOR", "CFG", "CHKSTK", "MSVC_EH_PROLOG", "MSVC_RTC")
    for limit in range(100, 100 + 20):
        plugin._engine(("CFG",), limit)
    assert len(plugin._ENGINES) == 16
    bn.Settings().set_bool("boilerplate_hider.msvcRtc", True)
    assert "MSVC_RTC" in plugin.engine_for_view(None)[0].enabled_names()


def _prototype_view():
    view, functions = make_view(
        (vectors.GS_SHARED_EPILOGUE, "__security_check_cookie"),
        (vectors.PLAIN_FORWARDER, "__stack_chk_fail"),
        (vectors.PLAIN_FORWARDER, "_guard_check_icall"),
        (vectors.PLAIN_FORWARDER, "__guard_check_icall_fptr"),
        (vectors.PLAIN_FORWARDER, "main"),
    )
    functions[2].return_type = bn.Type.void()
    functions[2].type_changes.clear()
    return view, functions


def test_prototype_command_previews_and_applies_as_one_undo_step(registered):
    view, (check, fail, cfg, pointer, main) = _prototype_view()
    bn.INTERACTION.message_box_result = bn.MessageBoxButtonResult.YesButton
    plugin._cmd_prototypes(view)
    question = bn.INTERACTION.message_boxes[0]
    assert question[2] == bn.MessageBoxButtonSet.YesNoButtonSet and "This changes the database" in question[1]
    assert "__security_check_cookie at 0x140001000: return type void" in question[1]
    assert "__stack_chk_fail at 0x140002000: return type void, does not return" in question[1]
    assert "_guard_check_icall" not in question[1], "already void"
    assert check.type_changes == [("return_type", bn.Type.void())]
    assert fail.type_changes == [("return_type", bn.Type.void()), ("can_return", False)]
    assert cfg.type_changes == [] and pointer.type_changes == [] and main.type_changes == []
    assert view.transactions == 1 and view.analysis_updates == 1
    assert bn.INTERACTION.message_boxes[-1][1].startswith("Updated 2 type(s).")
    assert bn.BackgroundTaskThread.started[-1].result == 2


def test_prototype_command_can_be_declined_and_reports_nothing_to_do(registered):
    view, (check, fail, *_rest) = _prototype_view()
    bn.INTERACTION.message_box_result = bn.MessageBoxButtonResult.NoButton
    plugin._cmd_prototypes(view)
    assert check.type_changes == [] and view.transactions == 0
    assert bn.BackgroundTaskThread.started[-1].result == 0
    clean, _functions = make_view((vectors.PLAIN_FORWARDER, "main"))
    plugin._cmd_prototypes(clean)
    assert bn.INTERACTION.message_boxes[-1][1].startswith("No runtime routine needs a new prototype")


def test_prototype_preview_is_capped(registered):
    specs = [(vectors.PLAIN_FORWARDER, "__security_check_cookie") for _ in range(plugin.MAX_PREVIEW_LINES + 3)]
    view, _functions = make_view(*specs)
    bn.INTERACTION.message_box_result = bn.MessageBoxButtonResult.NoButton
    plugin._cmd_prototypes(view)
    assert "... and 3 more" in bn.INTERACTION.message_boxes[0][1]
