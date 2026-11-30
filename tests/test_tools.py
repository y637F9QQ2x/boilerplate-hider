"""The vector capture script in tools/ (run against the fake Binary Ninja)."""

from __future__ import annotations

import importlib.util
import os

import binaryninja as bn
import vectors
from hlil_builder import from_rows

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_tool():
    path = os.path.join(REPO, "tools", "capture_vectors.py")
    spec = importlib.util.spec_from_file_location("capture_vectors", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_view():
    view = bn.BinaryView(b"\x00" * 16, filename="/tmp/lin64_O2")
    function = bn.Function(view, 0x401230, "value_ret")
    rows = next(v for v in vectors.ALL_VECTORS if v.name == "gcc x86-64 -O2 value_ret").rows
    from_rows(rows, 0x401230, function)
    view.add_function_object(function)
    return view, function


def test_capture_reproduces_a_vector():
    tool = load_tool()
    view, function = make_view()
    text = tool.capture(view, ["value_ret"])
    assert text.startswith("    Vector(\n        'value_ret',\n        'lin64_O2 0x401230',\n")
    assert "(1, 'HLIL_RET', 'return result', ())," in text
    assert "(0, 'HLIL_CALL', '__stack_chk_fail()', ('__stack_chk_fail',))," in text
    assert "frozenset([0, 1, 5, 6, 8, 9])," in text and "unwrapped=frozenset([6])," in text
    assert tool.capture(view, [0x401230]) == text == tool.capture(view, [function])


def test_capture_reports_missing_functions_and_hlil():
    tool = load_tool()
    view, function = make_view()
    assert tool.capture(view, ["nope", 0x999]) == "# 'nope': no such function\n# 2457: no such function\n"
    function.set_hlil(None)
    assert tool.capture(view, [function]) == "# value_ret: no HLIL\n"
    assert tool.operation_name("else") == "else" and tool.operation_name("var_init") == "HLIL_VAR_INIT"
    assert tool.operation_name("") == ""


def test_capture_uses_get_functions_by_name_when_available():
    tool = load_tool()
    view, function = make_view()
    view.get_functions_by_name = lambda name: [function] if name == "alias" else []
    assert "value_ret" in tool.capture(view, ["alias"])
