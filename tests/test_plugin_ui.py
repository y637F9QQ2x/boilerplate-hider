"""UI integration: background analysis with repaint, forgetting closed files, marker setting."""

from __future__ import annotations

import sys
import types

import pytest

import binaryninja as bn
import vectors
from hlil_builder import from_rows, linear_lines, text_of
from boilerplate_hider import bn_adapter, plugin


class FakeContext:
    def __init__(self):
        self.refreshed = 0

    def refreshCurrentViewContents(self):
        self.refreshed += 1


class BrokenContext:
    def refreshCurrentViewContents(self):
        raise RuntimeError("closing")


def fake_ui(contexts=None, register_raises=False):
    module = types.ModuleType("binaryninjaui")
    registered = []

    class UIContextNotification:
        def __init__(self):
            self.base_initialised = True

    class UIContext:
        @staticmethod
        def allContexts():
            return contexts if contexts is not None else []

        @staticmethod
        def registerNotification(notification):
            if register_raises:
                raise RuntimeError("no notifications")
            registered.append(notification)

    module.UIContextNotification = UIContextNotification
    module.UIContext = UIContext
    module.registered = registered
    return module


@pytest.fixture
def with_ui(monkeypatch):
    def install(module):
        monkeypatch.setitem(sys.modules, "binaryninjaui", module)
        bn.CORE.ui_enabled = True
        monkeypatch.setattr(plugin, "_REGISTERED", False)
        monkeypatch.setattr(plugin, "RENDER_LAYER", None)
        monkeypatch.setattr(plugin, "BACKGROUND", None)
        monkeypatch.setattr(plugin, "_UI_NOTIFICATION", None)
        assert plugin.register() is True
        return module

    return install


def make_view(filename="/tmp/a.elf"):
    view = bn.BinaryView(b"\x00" * 16, filename=filename)
    function = bn.Function(view, 0x401000, "f")
    from_rows(vectors.SYNTHETIC_VECTORS[1].rows, function.start, function)
    view.add_function_object(function)
    return view, function


def test_headless_registration_has_no_background_and_no_ui(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.setattr(plugin, "BACKGROUND", None)
    assert plugin._ui_module() is None
    assert plugin.register() is True
    assert plugin.BACKGROUND is None and plugin._UI_NOTIFICATION is None


def test_ui_module_is_none_when_the_import_fails(monkeypatch):
    bn.CORE.ui_enabled = True
    monkeypatch.setitem(sys.modules, "binaryninjaui", None)  # import raises ImportError
    assert plugin._ui_module() is None
    monkeypatch.delattr(bn, "core_ui_enabled")
    assert plugin._ui_module() is None


def test_ui_registration_enables_background_analysis_with_repaint(with_ui):
    contexts = [FakeContext(), BrokenContext(), FakeContext()]
    ui = with_ui(fake_ui(contexts))
    assert isinstance(plugin.BACKGROUND, bn_adapter.BackgroundAnalyzer)
    assert ui.registered == [plugin._UI_NOTIFICATION] and plugin._UI_NOTIFICATION.base_initialised
    plugin.BACKGROUND.sync_limit = 0  # treat every function as large
    view, function = make_view()
    layer = bn.RenderLayer.registered[-1]
    lines = linear_lines(function.hlil_if_available, function)
    first = layer.apply_to_high_level_il_body(function, lines)
    assert text_of(first)[0] == bn_adapter.PENDING_TEXT, "the default marker mode shows that work is under way"
    assert plugin.BACKGROUND.wait(10)
    assert [context.refreshed for context in (contexts[0], contexts[2])] == [1, 1]
    assert len(bn.CORE.main_thread_calls) == 1, "the repaint runs on the main thread"
    shown = text_of(layer.apply_to_high_level_il_body(function, lines))
    assert shown[0] == "/* Boilerplate Hider: 5 statements hidden (GCC_STACK_PROTECTOR) */"


def test_refresher_without_contexts_or_main_thread(monkeypatch):
    class NoContexts:
        class UIContext:
            @staticmethod
            def allContexts():
                raise RuntimeError("shutting down")

    plugin._refresher(NoContexts())()  # no exception
    monkeypatch.delattr(bn, "execute_on_main_thread")
    plugin._refresher(fake_ui([FakeContext()]))()


def test_closing_a_file_forgets_its_views(with_ui):
    with_ui(fake_ui())
    view, function = make_view()
    other, other_function = make_view("/tmp/b.elf")
    for item in (function, other_function):
        bn_adapter.render_plan(item, plugin.render_settings)
    assert len(bn_adapter.DEFAULT_CACHE) == 2 and len(plugin._RENDER_SETTINGS) == 2

    class File:
        def getAllDataViews(self):
            return [view, view]

        def getRawData(self):
            raise RuntimeError("no raw view")

    class Frame:
        def getCurrentBinaryView(self):
            return None

    assert plugin._UI_NOTIFICATION.OnBeforeCloseFile(None, File(), Frame()) is True
    assert len(bn_adapter.DEFAULT_CACHE) == 1 and len(bn_adapter.DEFAULT_PREPARED) == 1
    assert len(plugin._RENDER_SETTINGS) == 1, "the other file is untouched"
    assert plugin._UI_NOTIFICATION.OnBeforeCloseFile(None, None, None) is True, "never blocks closing"


def test_close_handler_errors_never_block_closing(with_ui, monkeypatch):
    with_ui(fake_ui())

    def broken(views):
        raise RuntimeError("cache locked")

    monkeypatch.setattr(plugin, "forget_views", broken)
    assert plugin._UI_NOTIFICATION.OnBeforeCloseFile(None, None, None) is True
    assert any(level == "debug" and "could not forget a closed file" in text for level, text in bn.LOG)


def test_missing_or_failing_notification_api(with_ui):
    ui = fake_ui()
    del ui.UIContextNotification
    assert plugin._register_close_notification(ui) is None
    with_ui(fake_ui(register_raises=True))
    assert plugin._UI_NOTIFICATION is None and plugin.BACKGROUND is not None
    assert any(level == "warn" and "no file-close notification" in text for level, text in bn.LOG)


def test_marker_setting_values(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin.register()
    assert plugin.marker_mode() == "per function"
    for value in ("off", "per run", "per function"):
        bn.Settings().set_string("boilerplate_hider.markers", value)
        assert plugin.marker_mode() == value
    bn.Settings().set_string("boilerplate_hider.markers", "sometimes")
    assert plugin.marker_mode() == "per function", "an unknown value falls back to the default"
    schema = bn.Settings._schema["boilerplate_hider.markers"]
    assert schema["enum"] == ["off", "per run", "per function"] and len(schema["enumDescriptions"]) == 3


def test_prototype_message_names_every_routine(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin.register()
    plugin._cmd_prototypes(bn.BinaryView(b""))
    text = bn.INTERACTION.message_boxes[-1][1]
    for name in bn_adapter.RUNTIME_PROTOTYPE_NAMES:
        assert name in text
    assert "function or import" in text and "_guard_check_icall or _guard_check_icall_nop already" in text
    assert plugin._names_sentence(["a"]) == "a" and plugin._names_sentence(["a", "b", "c"]) == "a, b or c"


def test_prototype_failures_are_shown(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin.register()
    view = bn.BinaryView(b"")
    for number in range(plugin.MAX_PREVIEW_LINES + 2):
        address = 0x5000 + number * 8
        view.add_symbol(bn.SymbolType.ImportAddressSymbol, "__imp___stack_chk_fail", address)
        view.define_data_var(address, bn.PointerType(bn.FunctionType(bn.Type.int(4), [])))
    view.arch = None
    bn.INTERACTION.message_box_result = bn.MessageBoxButtonResult.YesButton
    plugin._cmd_prototypes(view)
    title, text, buttons, icon = bn.INTERACTION.message_boxes[-1]
    assert text.startswith("Updated 0 type(s).") and "Could not change %d type(s):" % (plugin.MAX_PREVIEW_LINES + 2) in text
    assert "... and 2 more" in text and icon == bn.MessageBoxIcon.ErrorIcon
