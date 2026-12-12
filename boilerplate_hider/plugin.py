"""Binary Ninja registration: settings, commands and the render layer."""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

import binaryninja as bn

from . import bn_adapter
from .core.engine import HiderEngine
from .core.errors import HiderError
from .core.recognizers import all_recognizers
from .core.report import render_function_markdown, render_scan_markdown, scan_to_json

MENU = "Boilerplate Hider"
SETTINGS_GROUP = "boilerplate_hider"
# Release 1.0.0 registered the same settings under this group.  Every key
# names its 1.0.0 key as an alias: Binary Ninja then applies a value saved
# under the old key to the new one and saves it under the new name.  For an
# old key that is still registered on its own, _migrate_legacy_settings()
# and _setting() read it directly.
LEGACY_SETTINGS_GROUP = "boilerplateHider"
KEY_MAX_STATEMENTS = SETTINGS_GROUP + ".maxStatements"
KEY_MARKERS = SETTINGS_GROUP + ".markers"
MIN_STATEMENTS = 100
MAX_STATEMENTS = 200_000
DEFAULT_MAX_STATEMENTS = bn_adapter.DEFAULT_MAX_STATEMENTS
SETTINGS_TTL = 1.0  # seconds a render callback reuses the settings it read
MAX_PREVIEW_LINES = 25

# (pattern, setting key, title, description, default)
PATTERN_SETTINGS: Tuple[Tuple[str, str, str, str, bool], ...] = (
    (
        "MSVC_GS",
        SETTINGS_GROUP + ".msvcGs",
        "Hide MSVC /GS stack cookies",
        "Hide the __security_cookie setup, __security_check_cookie calls (also __SEH_epilog4_GS and "
        "__EH_epilog3_GS), __report_gsfailure and __fastfail(2) paths with the comparison guarding them, "
        "and declarations used only by them.",
        True,
    ),
    (
        "GCC_STACK_PROTECTOR",
        SETTINGS_GROUP + ".gccStackProtector",
        "Hide GCC/Clang stack protector",
        "Hide canary loads (__stack_chk_guard or a TLS slot such as fs:0x28, gs:0x14, tpidr_el0+0x28, "
        "r13-0x7010), the canary comparison, __stack_chk_fail() calls with their noreturn, and "
        "declarations used only by them. A comparison that guards real code is folded: the code it "
        "guarded is shown one level up.",
        True,
    ),
    (
        "CFG",
        SETTINGS_GROUP + ".cfg",
        "Hide Control Flow Guard checks",
        "Hide calls of the CFG check routines (_guard_check_icall, __guard_check_icall_fptr, "
        "__os_arm64x_check_icall ...). Calls through the dispatch routines perform the real call and "
        "are never hidden.",
        True,
    ),
    (
        "CHKSTK",
        SETTINGS_GROUP + ".chkstk",
        "Hide stack probes",
        "Hide stand-alone stack-probe calls (__chkstk, _alloca_probe, ___chkstk_ms, ___chkstk_darwin, "
        "__probestack, __morestack) and an if that only guards one. MinGW's __alloca stays: it may be a "
        "dynamic allocation.",
        True,
    ),
    (
        "MSVC_EH_PROLOG",
        SETTINGS_GROUP + ".msvcEhProlog",
        "Hide MSVC EH/SEH prolog helpers with /GS",
        "Hide the 32-bit __SEH_prolog4_GS / __EH_prolog3_GS / __EH_prolog3_catch_GS calls. They also "
        "set up the exception-handling frame, so this is off by default.",
        False,
    ),
    (
        "MSVC_RTC",
        SETTINGS_GROUP + ".msvcRtc",
        "Hide MSVC /RTC stack-frame checks",
        "Hide the run-time checks of MSVC debug builds (_RTC_CheckEsp, _RTC_CheckStackVars, "
        "_RTC_CheckStackVars2). Off by default.",
        False,
    ),
)

def legacy_key(key: str) -> str:
    """The 1.0.0 name of a setting key (``boilerplate_hider.cfg`` -> ``boilerplateHider.cfg``)."""
    return LEGACY_SETTINGS_GROUP + key[len(SETTINGS_GROUP):] if key.startswith(SETTINGS_GROUP + ".") else key


_SETTINGS: Tuple[Tuple[str, Dict[str, Any]], ...] = tuple(
    (key, {"title": title, "type": "boolean", "default": default, "description": description})
    for _pattern, key, title, description, default in PATTERN_SETTINGS
) + (
    (
        KEY_MARKERS,
        {
            "title": "Mark hidden lines",
            "type": "string",
            "default": bn_adapter.MARKERS_PER_FUNCTION,
            "enum": list(bn_adapter.MARKER_MODES),
            "enumDescriptions": [
                "No trace of the hidden lines.",
                "One comment line such as /* 2 boilerplate statements hidden (MSVC_GS) */ in place of each "
                "run of hidden lines.",
                "One summary line such as /* Boilerplate Hider: 6 statements hidden (GCC_STACK_PROTECTOR) */ "
                "at the top of each function.",
            ],
            "description": "How hidden lines are marked in linear and graph view: not at all, one comment per "
            "run of hidden lines, or one summary per function.",
        },
    ),
    (
        KEY_MAX_STATEMENTS,
        {
            "title": "Maximum statements per function",
            "type": "number",
            "default": DEFAULT_MAX_STATEMENTS,
            "minValue": MIN_STATEMENTS,
            "maxValue": MAX_STATEMENTS,
            "description": "Functions with more HLIL statements than this are shown unchanged (the reports "
            "list them as skipped).",
        },
    ),
)
# "aliases" is Binary Ninja's documented way to keep the values of a renamed key.
SETTINGS: Tuple[Tuple[str, Dict[str, Any]], ...] = tuple(
    (key, dict(properties, aliases=[legacy_key(key)])) for key, properties in _SETTINGS
)

CMD_REPORT = MENU + "\\Report Current Function"
CMD_LISTING = MENU + "\\Show Cleaned HLIL"
CMD_SCAN = MENU + "\\Scan All Functions"
CMD_EXPORT = MENU + "\\Scan All Functions and Export JSON..."
CMD_PROTOTYPES = MENU + "\\Apply Runtime Prototypes..."
COMMAND_NAMES = (CMD_REPORT, CMD_LISTING, CMD_SCAN, CMD_EXPORT, CMD_PROTOTYPES)

_REGISTERED = False
_LOCK = threading.Lock()
RENDER_LAYER: Optional[type] = None
# Large functions are analysed on this worker when the UI can be asked to repaint.
BACKGROUND: Optional[bn_adapter.BackgroundAnalyzer] = None
_UI_NOTIFICATION: Any = None  # kept alive: the UI only holds a weak reference

log = bn_adapter.log


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------
_MISSING = object()
_GETTERS = {"boolean": "get_bool", "number": "get_integer", "string": "get_string"}
_SETTERS = {"boolean": "set_bool", "number": "set_integer", "string": "set_string"}


def _read(settings: Any, getter: str, key: str, view: Any) -> Any:
    method = getattr(settings, getter)
    if view is not None:
        try:
            return method(key, view)
        except TypeError:
            pass
    return method(key)


def _scoped(settings: Any, getter: str, key: str, view: Any, scope: Any) -> Tuple[Any, Any]:
    """``(value, scope it came from)``, or ``(None, None)`` when this Binary Ninja cannot tell."""
    method = getattr(settings, getter + "_with_scope", None)
    if not callable(method):
        return None, None
    try:
        return method(key, view, scope)
    except Exception:
        return None, None


def _legacy_value(settings: Any, getter: str, key: str, view: Any) -> Any:
    """A value saved under the 1.0.0 key where the current key has none, else ``_MISSING``.

    Binary Ninja normally resolves the old key through the alias; this covers a
    session in which the old key is still registered as a key of its own.
    """
    legacy = legacy_key(key)
    scopes = getattr(bn, "SettingsScope", None)
    if legacy == key or scopes is None or not settings.contains(legacy):
        return _MISSING
    _value, current = _scoped(settings, getter, key, view, scopes.SettingsAutoScope)
    if current is None or current != scopes.SettingsDefaultScope:
        return _MISSING  # the current key has a value of its own (or the scope is unknown)
    value, found = _scoped(settings, getter, legacy, view, scopes.SettingsAutoScope)
    if found is None or found == scopes.SettingsDefaultScope:
        return _MISSING
    return value


def _setting(getter: str, key: str, view: Any, default: Any) -> Any:
    """Read a setting (resource scope first when ``view`` is given), or ``default``."""
    try:
        settings = bn.Settings()
        if not settings.contains(key):
            return default
        legacy = _legacy_value(settings, getter, key, view)
        if legacy is not _MISSING:
            return legacy
        return _read(settings, getter, key, view)
    except Exception:
        return default


def _valid_value(properties: Dict[str, Any], value: Any) -> Any:
    """``value`` if it fits the setting's schema (numbers are clamped), else ``_MISSING``."""
    kind = properties.get("type")
    if kind == "boolean":
        return value if isinstance(value, bool) else _MISSING
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, int):
            return _MISSING
        return max(int(properties.get("minValue", value)), min(int(properties.get("maxValue", value)), value))
    if kind == "string":
        if not isinstance(value, str):
            return _MISSING
        allowed = properties.get("enum")
        return value if not allowed or value in allowed else _MISSING
    return _MISSING


def _migrate_legacy_settings(settings: Any) -> int:
    """Copy the values a user saved under the 1.0.0 keys to the current keys (user scope).

    It acts only where this Binary Ninja still knows an old key as a key of its
    own; otherwise the alias already carries the value over.  A value saved
    under a current key is never overwritten, so running it again changes
    nothing.  Returns the number of values copied.
    """
    scopes = getattr(bn, "SettingsScope", None)
    if scopes is None:
        return 0
    user = scopes.SettingsUserScope
    copied = 0
    for key, properties in SETTINGS:
        legacy = legacy_key(key)
        getter = _GETTERS.get(properties.get("type", ""))
        setter = _SETTERS.get(properties.get("type", ""))
        if getter is None or setter is None:
            continue
        try:
            if not settings.contains(legacy):
                continue
            value, found = _scoped(settings, getter, legacy, None, user)
            if found is None or found != user:
                continue  # nothing saved under the old key
            _current, current = _scoped(settings, getter, key, None, user)
            if current is None or current == user:
                continue  # already saved under the new key (or unknown): keep it
            value = _valid_value(properties, value)
            if value is not _MISSING and getattr(settings, setter)(key, value, None, user):
                copied += 1
        except Exception as exc:
            log("warn", "%s: could not carry the setting %s over to %s: %s: %s" % (MENU, legacy, key, type(exc).__name__, exc))
    return copied


def _clamp(value: Any, low: int, high: int, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(high, number))


def _flag(key: str, view: Any, default: bool) -> bool:
    value = _setting("get_bool", key, view, default)
    return value if isinstance(value, bool) else default


def enabled_patterns(view: Any = None) -> List[str]:
    """Pattern names whose setting is on (missing or invalid settings use the default)."""
    return [pattern for pattern, key, _title, _description, default in PATTERN_SETTINGS if _flag(key, view, default)]


def max_statements(view: Any = None) -> int:
    return _clamp(_setting("get_integer", KEY_MAX_STATEMENTS, view, DEFAULT_MAX_STATEMENTS), MIN_STATEMENTS, MAX_STATEMENTS, DEFAULT_MAX_STATEMENTS)


def marker_mode(view: Any = None) -> str:
    """The ``boilerplate_hider.markers`` setting (an unknown value gives the default)."""
    value = _setting("get_string", KEY_MARKERS, view, bn_adapter.MARKERS_PER_FUNCTION)
    return value if value in bn_adapter.MARKER_MODES else bn_adapter.MARKERS_PER_FUNCTION


_ENGINES: "OrderedDict[Tuple[Tuple[str, ...], int], HiderEngine]" = OrderedDict()
_ENGINE_LOCK = threading.Lock()


def _engine(patterns: Tuple[str, ...], limit: int) -> HiderEngine:
    """One shared engine per configuration (engines keep no per-call state)."""
    key = (patterns, limit)
    with _ENGINE_LOCK:
        engine = _ENGINES.get(key)
        if engine is None:
            engine = HiderEngine(all_recognizers(), enabled=patterns, max_statements=limit)
            _ENGINES[key] = engine
            while len(_ENGINES) > 16:
                _ENGINES.popitem(last=False)
        else:
            _ENGINES.move_to_end(key)
        return engine


def engine_for_view(view: Any = None) -> Tuple[HiderEngine, int]:
    """An engine configured from the settings that apply to ``view``."""
    limit = max_statements(view)
    return _engine(tuple(enabled_patterns(view)), limit), limit


_RENDER_SETTINGS: "OrderedDict[int, Tuple[float, Tuple[HiderEngine, int, bn_adapter.RenderOptions]]]" = OrderedDict()
_RENDER_LOCK = threading.Lock()


def _view_key(view: Any) -> int:
    try:
        return hash(view)
    except Exception:
        return 0


def render_settings(view: Any = None) -> Tuple[HiderEngine, int, bn_adapter.RenderOptions]:
    """``(engine, limit, options)`` for the render layer.

    Render callbacks run for every repaint, so the settings read for a view
    are reused for :data:`SETTINGS_TTL` seconds; a changed setting shows up
    at the next repaint after that.
    """
    key = _view_key(view)
    now = time.monotonic()
    with _RENDER_LOCK:
        entry = _RENDER_SETTINGS.get(key)
        if entry is not None and now - entry[0] < SETTINGS_TTL:
            return entry[1]
    engine, limit = engine_for_view(view)
    result = (engine, limit, bn_adapter.RenderOptions(markers=marker_mode(view)))
    with _RENDER_LOCK:
        _RENDER_SETTINGS[key] = (now, result)
        _RENDER_SETTINGS.move_to_end(key)
        while len(_RENDER_SETTINGS) > 32:
            _RENDER_SETTINGS.popitem(last=False)
    return result


def reset_caches() -> None:
    """Forget cached engines and settings (tests, and after registering settings)."""
    with _ENGINE_LOCK:
        _ENGINES.clear()
    with _RENDER_LOCK:
        _RENDER_SETTINGS.clear()


# --------------------------------------------------------------------------
# messages and background work
# --------------------------------------------------------------------------
def message(text: str, error: bool = False) -> None:
    """Show ``text`` in a message box (and the log), never raising."""
    log("error" if error else "info", "%s: %s" % (MENU, text))
    try:
        icon = bn.MessageBoxIcon.ErrorIcon if error else bn.MessageBoxIcon.InformationIcon
        bn.show_message_box(MENU, text, bn.MessageBoxButtonSet.OKButtonSet, icon)
    except Exception:
        pass


def ask(text: str) -> bool:
    """Yes/No question; anything but an explicit Yes counts as No."""
    try:
        answer = bn.show_message_box(MENU, text, bn.MessageBoxButtonSet.YesNoButtonSet, bn.MessageBoxIcon.QuestionIcon)
    except Exception:
        return False
    return answer == bn.MessageBoxButtonResult.YesButton


class HiderTask(bn.BackgroundTaskThread):
    """Runs ``work(task)`` in a cancellable background task and reports failures."""

    def __init__(self, label: str, work: Callable[["HiderTask"], Any]) -> None:
        bn.BackgroundTaskThread.__init__(self, MENU + ": " + label, True)
        self.work = work
        self.result: Any = None
        self.error: Optional[str] = None

    def set_progress(self, text: str) -> None:
        try:
            self.progress = MENU + ": " + text
        except Exception:
            pass

    def is_cancelled(self) -> bool:
        try:
            return bool(self.cancelled)
        except Exception:
            return False

    def run(self) -> None:
        try:
            self.result = self.work(self)
        except HiderError as exc:
            self.error = "%s: %s" % (type(exc).__name__, exc)
            message(_sentence(str(exc)), error=True)
        except OSError as exc:
            self.error = "%s: %s" % (type(exc).__name__, exc)
            where = getattr(exc, "filename", None)
            reason = getattr(exc, "strerror", None) or str(exc)
            text = "Could not write %s: %s." % (where, reason) if where else "File error: %s." % reason
            message(text, error=True)
        except Exception as exc:
            self.error = "%s: %s" % (type(exc).__name__, exc)
            log("debug", "%s failed:\n%s" % (MENU, traceback.format_exc()))
            message("Unexpected error (%s). Details are in the log." % self.error, error=True)


def _sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return "Failed."
    return text[0].upper() + text[1:] + ("" if text.endswith(".") else ".")


def report_title(bv: Any, function: Any = None) -> str:
    title = MENU + ": " + bn_adapter.view_name(bv)
    if function is not None:
        title += " / " + str(getattr(function, "name", "function"))
    return title


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def _is_valid_view(bv: Any) -> bool:
    return bv is not None


def _is_valid_function(bv: Any, function: Any) -> bool:
    return bv is not None and function is not None


def _report_work(bv: Any, function: Any) -> Callable[[HiderTask], Any]:
    def work(task: HiderTask) -> Any:
        engine, limit = engine_for_view(bv)
        report = bn_adapter.build_function_report(function, engine, limit)
        title = report_title(bv, function)
        markdown = render_function_markdown(report, title)
        bv.show_markdown_report(title, markdown, markdown)
        return report

    return work


def _listing_work(bv: Any, function: Any) -> Callable[[HiderTask], Any]:
    def work(task: HiderTask) -> Any:
        engine, limit = engine_for_view(bv)
        text = bn_adapter.build_listing(function, engine, limit)
        bv.show_plain_text_report(report_title(bv, function) + " (cleaned HLIL)", text)
        return text

    return work


def _scan_summary(scan: Any) -> str:
    totals = scan.totals()
    text = "%d boilerplate statement(s) hidden in %d of %d function(s)" % (
        totals["hidden_statements"],
        totals["functions_with_hidden"],
        totals["functions"],
    )
    extra = []
    if totals["functions_skipped"]:
        extra.append("%d skipped" % totals["functions_skipped"])
    if totals["functions_failed"]:
        extra.append("%d failed" % totals["functions_failed"])
    return text + (" (%s)" % ", ".join(extra) if extra else "") + "."


def _scan_work(bv: Any, export_path: Optional[str]) -> Callable[[HiderTask], Any]:
    def work(task: HiderTask) -> Any:
        engine, limit = engine_for_view(bv)
        scan = bn_adapter.scan_view(bv, engine, limit, task.set_progress, task.is_cancelled)
        if export_path:
            with open(export_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(scan_to_json(scan))
            text = "Scan saved to %s.\n\n%s" % (export_path, _scan_summary(scan))
            if scan.truncated:
                text += "\n\nThe scan was cancelled after %d of %d function(s); the file is marked truncated." % (
                    len(scan.functions),
                    max(scan.total, len(scan.functions)),
                )
            message(text)
        else:
            title = report_title(bv)
            markdown = render_scan_markdown(scan, title)
            bv.show_markdown_report(title, markdown, markdown)
        return scan

    return work


def _prototype_work(bv: Any) -> Callable[[HiderTask], Any]:
    def work(task: HiderTask) -> Any:
        changes = bn_adapter.runtime_prototype_changes(bv)
        if not changes:
            message(
                "No runtime routine needs a new prototype: every function or import named %s already "
                "returns void (and the failure routines are marked as not returning), or there is none. "
                "Imports are checked only when they have a function type." % _names_sentence(bn_adapter.RUNTIME_PROTOTYPE_NAMES)
            )
            return 0
        listing = [change.describe() for change in changes[:MAX_PREVIEW_LINES]]
        if len(changes) > MAX_PREVIEW_LINES:
            listing.append("... and %d more" % (len(changes) - MAX_PREVIEW_LINES))
        question = (
            "This changes the database: the types of %d function(s) are set so that Binary Ninja "
            "renders their calls in the form Boilerplate Hider can hide. It is a single undo step "
            "(Edit > Undo).\n\n%s\n\nApply these changes?" % (len(changes), "\n".join(listing))
        )
        if not ask(question):
            return 0
        failures: List[str] = []
        count = bn_adapter.apply_runtime_prototypes(bv, changes, failures)
        text = "Updated %d type(s). Binary Ninja re-analyses the callers now." % count
        if failures:
            shown = failures[:MAX_PREVIEW_LINES]
            more = "\n... and %d more" % (len(failures) - len(shown)) if len(failures) > len(shown) else ""
            text += "\n\nCould not change %d type(s):\n%s%s" % (len(failures), "\n".join(shown), more)
        message(text, error=bool(failures) and not count)
        return count

    return work


def _names_sentence(names: Any) -> str:
    """``a, b or c``."""
    items = list(names)
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " or " + items[-1]


def _cmd_report(bv: Any, function: Any) -> None:
    HiderTask("analysing function...", _report_work(bv, function)).start()


def _cmd_listing(bv: Any, function: Any) -> None:
    HiderTask("analysing function...", _listing_work(bv, function)).start()


def _cmd_scan(bv: Any) -> None:
    HiderTask("scanning functions...", _scan_work(bv, None)).start()


def _cmd_export(bv: Any) -> None:
    default = os.path.splitext(bn_adapter.view_name(bv))[0] + "-boilerplate.json"
    path = bn.get_save_filename_input("Scan all functions and save as JSON", "JSON (*.json)", default)
    if not path:
        return
    if isinstance(path, bytes):
        path = path.decode("utf-8", "replace")
    HiderTask("scanning functions...", _scan_work(bv, str(path))).start()


def _cmd_prototypes(bv: Any) -> None:
    HiderTask("checking runtime prototypes...", _prototype_work(bv)).start()


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------
def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for key, properties in SETTINGS:
        settings.register_setting(key, json.dumps(properties))
    copied = _migrate_legacy_settings(settings)
    if copied:
        log("info", "%s: carried %d setting(s) over from the %s.* keys of release 1.0.0" % (MENU, copied, LEGACY_SETTINGS_GROUP))
    reset_caches()


# --------------------------------------------------------------------------
# UI integration (only when Binary Ninja runs with its UI)
# --------------------------------------------------------------------------
def _ui_module() -> Any:
    """The ``binaryninjaui`` module, or ``None`` when running headless."""
    enabled = getattr(bn, "core_ui_enabled", None)
    try:
        if not callable(enabled) or not enabled():
            return None
        import binaryninjaui  # the UI package that ships with Binary Ninja
    except Exception:
        return None
    return binaryninjaui


def _refresher(ui: Any) -> Callable[[], None]:
    """A callback that repaints the current view of every UI context (on the main thread)."""

    def refresh() -> None:
        try:
            contexts = list(ui.UIContext.allContexts() or [])
        except Exception:
            return
        for context in contexts:
            try:
                context.refreshCurrentViewContents()
            except Exception:
                pass  # a context that is closing

    def notify() -> None:
        run = getattr(bn, "execute_on_main_thread", None)
        if callable(run):
            run(refresh)

    return notify


def forget_views(views: Any) -> int:
    """Drop the cached analysis, queued work and cached settings of closed views."""
    dropped = 0
    for view in views:
        dropped += bn_adapter.forget_view(view, background=BACKGROUND)
        key = _view_key(view)
        with _RENDER_LOCK:
            if _RENDER_SETTINGS.pop(key, None) is not None:
                dropped += 1
    return dropped


def _file_views(file: Any, frame: Any) -> List[Any]:
    """Every binary view of a UI file context (and of its frame), each once."""
    views: List[Any] = []
    for getter in (
        lambda: list(file.getAllDataViews() or []),
        lambda: [file.getRawData()],
        lambda: [frame.getCurrentBinaryView()],
    ):
        try:
            found = getter()
        except Exception:
            continue
        for view in found:
            if view is not None and all(view is not other and _view_key(view) != _view_key(other) for other in views):
                views.append(view)
    return views


def _register_close_notification(ui: Any) -> Any:
    """Forget a file's views when the UI closes it; returns the registered notification."""
    base = getattr(ui, "UIContextNotification", None)
    contexts = getattr(ui, "UIContext", None)
    if base is None or contexts is None:
        return None

    class CloseNotification(base):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            base.__init__(self)

        def OnBeforeCloseFile(self, context: Any, file: Any, frame: Any) -> bool:
            try:
                forget_views(_file_views(file, frame))
            except Exception as exc:
                log("debug", "%s: could not forget a closed file: %s: %s" % (MENU, type(exc).__name__, exc))
            return True  # never block closing

    notification = CloseNotification()
    contexts.registerNotification(notification)
    return notification


def _register_ui() -> None:
    global BACKGROUND, _UI_NOTIFICATION
    ui = _ui_module()
    if ui is None:
        return
    BACKGROUND = bn_adapter.BackgroundAnalyzer(_refresher(ui))
    try:
        _UI_NOTIFICATION = _register_close_notification(ui)
    except Exception as exc:
        log("warn", "%s: no file-close notification (%s: %s); results of closed files expire from the cache" % (
            MENU, type(exc).__name__, exc))


def _register_render_layer() -> Optional[type]:
    layer = bn_adapter.make_render_layer_class(render_settings, background=BACKGROUND)
    if layer is None:
        log("warn", "%s: this Binary Ninja has no RenderLayer API; use the report commands instead" % MENU)
        return None
    try:
        layer.register()
    except Exception as exc:
        log("error", "%s: could not register the render layer: %s: %s" % (MENU, type(exc).__name__, exc))
        return None
    return layer


def register() -> bool:
    """Register settings, commands and the render layer once.  Later calls return ``False``."""
    global _REGISTERED, RENDER_LAYER
    with _LOCK:
        if _REGISTERED:
            return False
        _register_settings()
        _register_ui()
        bn.PluginCommand.register_for_function(
            CMD_REPORT,
            "List the stack-cookie, stack-protector, CFG and stack-probe statements hidden in this function, and why the rest stayed",
            _cmd_report,
            _is_valid_function,
        )
        bn.PluginCommand.register_for_function(
            CMD_LISTING,
            "Show this function's HLIL as text with the boilerplate removed",
            _cmd_listing,
            _is_valid_function,
        )
        bn.PluginCommand.register(
            CMD_SCAN,
            "Count hidden boilerplate in every function (generates HLIL where needed)",
            _cmd_scan,
            _is_valid_view,
        )
        bn.PluginCommand.register(
            CMD_EXPORT,
            "Scan every function (generates HLIL where needed) and save the result as JSON",
            _cmd_export,
            _is_valid_view,
        )
        bn.PluginCommand.register(
            CMD_PROTOTYPES,
            "Modifies the database: give __security_check_cookie, __stack_chk_fail and similar routines "
            "their real prototypes (one undo step, asks first)",
            _cmd_prototypes,
            _is_valid_view,
        )
        RENDER_LAYER = _register_render_layer()
        _REGISTERED = True
        return True
