"""Optional check of the fake API (and the plugin's API usage) against a local Binary Ninja.

The real ``binaryninja`` package is only *parsed* with :mod:`ast` (never
imported), so this works without a headless license.  The test is skipped
when no installation is found.  Set ``BN_PYTHON_DIR`` to the ``python``
directory of an installation to point it somewhere specific.
"""

from __future__ import annotations

import ast
import enum
import os
import sys

import pytest

import binaryninja as fake


def _candidates():
    explicit = os.environ.get("BN_PYTHON_DIR")
    if explicit:
        yield explicit
    home = os.path.expanduser("~")
    user_dirs = [
        os.path.join(os.environ.get("APPDATA", ""), "Binary Ninja"),
        os.path.join(home, "Library", "Application Support", "Binary Ninja"),
        os.path.join(home, ".binaryninja"),
    ]
    for user_dir in user_dirs:
        try:
            with open(os.path.join(user_dir, "lastrun"), encoding="utf-8") as handle:
                install = handle.read().strip()
        except OSError:
            continue
        yield os.path.join(install, "python")
        yield os.path.join(install, "Resources", "python")
    yield os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Vector35", "BinaryNinja", "python")
    yield os.path.join("C:\\", "Program Files", "Vector35", "BinaryNinja", "python")
    yield "/Applications/Binary Ninja.app/Contents/Resources/python"
    yield os.path.join(home, "binaryninja", "python")
    yield "/opt/binaryninja/python"


def _find_api():
    for directory in _candidates():
        package = os.path.join(directory, "binaryninja")
        if os.path.isfile(os.path.join(package, "renderlayer.py")) and os.path.isfile(os.path.join(package, "highlevelil.py")):
            return package
    return None


API_DIR = _find_api()
pytestmark = pytest.mark.skipif(API_DIR is None, reason="no Binary Ninja installation with RenderLayer support found")

_TREES = {}


def tree(module):
    if module not in _TREES:
        with open(os.path.join(API_DIR, module), encoding="utf-8") as handle:
            _TREES[module] = ast.parse(handle.read())
    return _TREES[module]


def class_node(module, class_name):
    matches = [n for n in tree(module).body if isinstance(n, ast.ClassDef) and n.name == class_name]
    assert matches, "%s has no class %s" % (module, class_name)
    return matches[0]


def members(module, class_name):
    """name -> node for methods, properties, annotated fields and assignments of a class (or module)."""
    body = tree(module).body if class_name is None else class_node(module, class_name).body
    result = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result.setdefault(node.name, node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            result.setdefault(node.target.id, node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result.setdefault(target.id, node)
    return result


def parameters(node):
    names = [a.arg for a in node.args.posonlyargs + node.args.args]
    return names[1:] if names and names[0] in ("self", "cls") else names


# (module, class, member, parameter names the plugin relies on, in order; None = attribute)
USED_API = [
    ("log.py", None, "log_info", ["text", "logger"]),
    ("log.py", None, "log_warn", ["text", "logger"]),
    ("log.py", None, "log_error", ["text", "logger"]),
    ("log.py", None, "log_debug", ["text", "logger"]),
    ("interaction.py", None, "get_save_filename_input", ["prompt", "ext", "default_name"]),
    ("interaction.py", None, "show_message_box", ["title", "text", "buttons", "icon"]),
    ("settings.py", "Settings", "register_group", ["group", "title"]),
    ("settings.py", "Settings", "register_setting", ["key", "properties"]),
    ("settings.py", "Settings", "contains", ["key"]),
    ("settings.py", "Settings", "get_bool", ["key", "resource"]),
    ("settings.py", "Settings", "get_integer", ["key", "resource"]),
    ("settings.py", "Settings", "set_bool", ["key", "value", "resource", "scope"]),
    ("settings.py", "Settings", "set_integer", ["key", "value", "resource", "scope"]),
    ("plugin.py", "PluginCommand", "register", ["name", "description", "action", "is_valid"]),
    ("plugin.py", "PluginCommand", "register_for_function", ["name", "description", "action", "is_valid"]),
    ("plugin.py", "BackgroundTask", "progress", None),
    ("plugin.py", "BackgroundTask", "cancelled", None),
    ("plugin.py", "BackgroundTask", "finish", []),
    ("plugin.py", "BackgroundTaskThread", "__init__", ["initial_progress_text", "can_cancel"]),
    ("plugin.py", "BackgroundTaskThread", "start", []),
    ("plugin.py", "BackgroundTaskThread", "run", []),
    ("binaryview.py", "BinaryView", "show_markdown_report", ["title", "contents", "plaintext"]),
    ("binaryview.py", "BinaryView", "show_plain_text_report", ["title", "contents"]),
    ("binaryview.py", "BinaryView", "functions", None),
    ("binaryview.py", "BinaryView", "file", None),
    ("filemetadata.py", "FileMetadata", "filename", None),
    ("function.py", "Function", "hlil", None),
    ("function.py", "Function", "hlil_if_available", None),
    ("function.py", "Function", "start", None),
    ("function.py", "Function", "name", None),
    ("function.py", "Function", "view", None),
    ("function.py", "Function", "return_type", None),
    ("function.py", "Function", "can_return", None),
    ("binaryview.py", "BinaryView", "undoable_transaction", []),
    ("binaryview.py", "BinaryView", "update_analysis", []),
    ("types.py", "Type", "void", []),
    ("highlevelil.py", "HighLevelILInstruction", "vars_read", None),
    ("highlevelil.py", "HighLevelILInstruction", "vars_written", None),
    ("highlevelil.py", "HighLevelILInstruction", "vars_address_taken", None),
    ("highlevelil.py", "HighLevelILBasicBlock", "il_function", None),
    ("architecture.py", "InstructionTextToken", "width", None),
    ("function.py", "DisassemblyTextLine", "__init__", ["tokens", "address", "il_instr"]),
    ("function.py", "DisassemblyTextLine", "tokens", None),
    ("function.py", "DisassemblyTextLine", "address", None),
    ("function.py", "DisassemblyTextLine", "il_instruction", None),
    ("lineardisassembly.py", "LinearDisassemblyLine", "__init__", ["line_type", "func", "block", "contents", "view"]),
    ("basicblock.py", "BasicBlock", "function", None),
    ("basicblock.py", "BasicBlock", "function_graph_type", None),
    ("basicblock.py", "BasicBlock", "is_il", None),
    ("basicblock.py", "BasicBlock", "is_high_level_il", None),
    ("architecture.py", "InstructionTextToken", "type", None),
    ("architecture.py", "InstructionTextToken", "text", None),
    ("highlevelil.py", "HighLevelILFunction", "root", None),
    ("highlevelil.py", "HighLevelILFunction", "__getitem__", ["i"]),
    ("highlevelil.py", "HighLevelILInstruction", "tokens", None),
    ("highlevelil.py", "HighLevelILInstruction", "operation", None),
    ("highlevelil.py", "HighLevelILInstruction", "address", None),
    ("highlevelil.py", "HighLevelILInstruction", "instr_index", None),
    ("highlevelil.py", "HighLevelILInstruction", "expr_index", None),
    ("highlevelil.py", "HighLevelILInstruction", "function", None),
    ("highlevelil.py", "HighLevelILBlock", "body", None),
    ("highlevelil.py", "HighLevelILIf", "condition", None),
    ("highlevelil.py", "HighLevelILIf", "true", None),
    ("highlevelil.py", "HighLevelILIf", "false", None),
    ("highlevelil.py", "HighLevelILWhile", "condition", None),
    ("highlevelil.py", "HighLevelILWhile", "body", None),
    ("highlevelil.py", "HighLevelILWhileSsa", "condition", None),
    ("highlevelil.py", "HighLevelILWhileSsa", "body", None),
    ("highlevelil.py", "HighLevelILDoWhile", "condition", None),
    ("highlevelil.py", "HighLevelILDoWhile", "body", None),
    ("highlevelil.py", "HighLevelILDoWhileSsa", "condition", None),
    ("highlevelil.py", "HighLevelILDoWhileSsa", "body", None),
    ("highlevelil.py", "HighLevelILFor", "init", None),
    ("highlevelil.py", "HighLevelILFor", "condition", None),
    ("highlevelil.py", "HighLevelILFor", "update", None),
    ("highlevelil.py", "HighLevelILFor", "body", None),
    ("highlevelil.py", "HighLevelILForSsa", "init", None),
    ("highlevelil.py", "HighLevelILForSsa", "update", None),
    ("highlevelil.py", "HighLevelILSwitch", "condition", None),
    ("highlevelil.py", "HighLevelILSwitch", "default", None),
    ("highlevelil.py", "HighLevelILSwitch", "cases", None),
    ("highlevelil.py", "HighLevelILCase", "values", None),
    ("highlevelil.py", "HighLevelILCase", "body", None),
    ("renderlayer.py", "RenderLayer", "name", None),
    ("renderlayer.py", "RenderLayer", "default_enable_state", None),
    ("renderlayer.py", "RenderLayer", "register", []),
    ("renderlayer.py", "RenderLayer", "apply_to_high_level_il_body", ["function", "lines"]),
    ("renderlayer.py", "RenderLayer", "apply_to_high_level_il_block", ["block", "lines"]),
    ("renderlayer.py", "RenderLayer", "apply_to_block", ["block", "lines"]),
    ("renderlayer.py", "RenderLayer", "apply_to_flow_graph", ["graph"]),
    ("renderlayer.py", "RenderLayer", "apply_to_linear_view_object", ["obj", "prev", "next", "lines"]),
    # settings with a choice of values
    ("settings.py", "Settings", "get_string", ["key", "resource"]),
    ("settings.py", "Settings", "set_string", ["key", "value", "resource", "scope"]),
    # carrying the values of the 1.0.0 keys over
    ("settings.py", "Settings", "get_bool_with_scope", ["key", "resource", "scope"]),
    ("settings.py", "Settings", "get_integer_with_scope", ["key", "resource", "scope"]),
    ("settings.py", "Settings", "get_string_with_scope", ["key", "resource", "scope"]),
    # calls of a large function of the binary that carries a runtime routine's name stay visible
    ("architecture.py", "InstructionTextToken", "value", None),
    ("highlevelil.py", "HighLevelILFunction", "source_function", None),
    ("function.py", "Function", "total_bytes", None),
    # graph view: rebuilding the node list without the blocks that only held boilerplate
    ("flowgraph.py", "FlowGraph", "nodes", None),
    ("flowgraph.py", "FlowGraph", "append", ["node"]),
    ("flowgraph.py", "FlowGraph", "clear", []),
    ("flowgraph.py", "FlowGraphNode", "__init__", ["graph", "handle"]),
    ("flowgraph.py", "FlowGraphNode", "lines", None),
    ("flowgraph.py", "FlowGraphNode", "basic_block", None),
    ("flowgraph.py", "FlowGraphNode", "highlight", None),
    ("flowgraph.py", "FlowGraphNode", "outgoing_edges", None),
    ("flowgraph.py", "FlowGraphNode", "add_outgoing_edge", ["edge_type", "target", "style"]),
    ("flowgraph.py", "FlowGraphNode", "__hash__", []),
    ("flowgraph.py", "FlowGraphEdge", "__init__", ["branch_type", "source", "target", "points", "back_edge", "style"]),
    # target of a function, size of an HLIL function, background analysis and UI refresh
    ("function.py", "Function", "platform", None),
    ("binaryview.py", "BinaryView", "view_type", None),
    ("binaryview.py", "BinaryView", "__hash__", []),
    ("highlevelil.py", "HighLevelILFunction", "__len__", []),
    ("mainthread.py", None, "execute_on_main_thread", ["func"]),
    ("__init__.py", None, "core_ui_enabled", []),
    # Apply Runtime Prototypes on imports
    ("binaryview.py", "BinaryView", "get_symbols_of_type", ["sym_type"]),
    ("binaryview.py", "BinaryView", "get_function_at", ["addr"]),
    ("binaryview.py", "BinaryView", "get_data_var_at", ["addr"]),
    ("binaryview.py", "BinaryView", "define_user_data_var", ["addr", "var_type"]),
    ("binaryview.py", "BinaryView", "arch", None),
    ("binaryview.py", "CoreDataVariable", "type", None),
    ("types.py", "CoreSymbol", "full_name", None),
    ("types.py", "CoreSymbol", "address", None),
    ("types.py", "Type", "pointer", ["arch", "type", "const", "volatile"]),
    ("types.py", "Type", "mutable_copy", []),
    ("types.py", "Type", "immutable_copy", []),
    ("types.py", "Type", "const", None),
    ("types.py", "Type", "volatile", None),
    ("types.py", "PointerType", "target", None),
    ("types.py", "FunctionType", "return_value", None),
    ("types.py", "FunctionType", "can_return", None),
    ("types.py", "FunctionBuilder", "return_value", None),
    ("types.py", "FunctionBuilder", "can_return", None),
]

FAKE_CLASSES = {
    "Settings": fake.Settings,
    "PluginCommand": fake.PluginCommand,
    "BackgroundTask": fake.BackgroundTask,
    "BackgroundTaskThread": fake.BackgroundTaskThread,
    "BinaryView": fake.BinaryView,
    "FileMetadata": fake.FileMetadata,
    "Function": fake.Function,
    "DisassemblyTextLine": fake.DisassemblyTextLine,
    "LinearDisassemblyLine": fake.LinearDisassemblyLine,
    "BasicBlock": fake.BasicBlock,
    "InstructionTextToken": fake.InstructionTextToken,
    "HighLevelILFunction": fake.HighLevelILFunction,
    "RenderLayer": fake.RenderLayer,
    "Type": fake.Type,
    "HighLevelILBasicBlock": fake.HighLevelILBasicBlock,
    "FlowGraph": fake.FlowGraph,
    "FlowGraphNode": fake.FlowGraphNode,
    "FlowGraphEdge": fake.FlowGraphEdge,
    "PointerType": fake.PointerType,
    "FunctionType": fake.FunctionType,
    "FunctionBuilder": fake.FunctionBuilder,
}
# attributes the fakes set per instance rather than declaring on the class
INSTANCE_ATTRIBUTES = {
    ("BackgroundTask", "progress"), ("BackgroundTask", "cancelled"), ("BinaryView", "file"), ("FileMetadata", "filename"),
    ("Function", "start"), ("Function", "name"), ("Function", "view"), ("DisassemblyTextLine", "tokens"),
    ("DisassemblyTextLine", "address"), ("DisassemblyTextLine", "il_instruction"), ("BasicBlock", "function"),
    ("BasicBlock", "function_graph_type"), ("HighLevelILFunction", "root"), ("HighLevelILBasicBlock", "il_function"),
    ("FlowGraphNode", "lines"), ("FlowGraphNode", "basic_block"), ("FlowGraphNode", "highlight"),
    ("Function", "platform"), ("BinaryView", "view_type"), ("BinaryView", "arch"), ("PointerType", "target"),
    ("FunctionType", "return_value"), ("FunctionBuilder", "return_value"), ("FunctionBuilder", "can_return"),
    ("HighLevelILFunction", "source_function"), ("Function", "total_bytes"),
}


@pytest.mark.parametrize("module, class_name, member, params", USED_API, ids=lambda v: str(v))
def test_real_api_has_member(module, class_name, member, params):
    found = members(module, class_name)
    assert member in found, "%s.%s missing in %s" % (class_name, member, module)
    if params is not None:
        node = found[member]
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        assert parameters(node)[: len(params)] == params


@pytest.mark.parametrize("module, class_name, member, params", [u for u in USED_API if u[1] in FAKE_CLASSES or u[1] is None], ids=lambda v: str(v))
def test_fake_mirrors_member(module, class_name, member, params):
    if class_name is None:
        target = getattr(fake, member)
    else:
        owner = FAKE_CLASSES[class_name]
        if member in getattr(owner, "__dataclass_fields__", {}):
            return
        if not hasattr(owner, member):
            assert (class_name, member) in INSTANCE_ATTRIBUTES, "%s.%s missing in the fake" % (class_name, member)
            return
        target = getattr(owner, member)
    if params is not None and callable(target) and not isinstance(target, property):
        code = target.__code__
        names = list(code.co_varnames[: code.co_argcount])
        names = names[1:] if names and names[0] in ("self", "cls") else names
        assert names[: len(params)] == params, (class_name, member, names)


def _real_enum(name):
    for node in tree("enums.py").body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            values = {}
            for item in node.body:
                if isinstance(item, ast.Assign) and isinstance(item.value, (ast.Constant, ast.UnaryOp)):
                    value = ast.literal_eval(item.value)
                    values[item.targets[0].id] = value
            return values
    raise AssertionError("enum %s not found" % name)


FAKE_ENUMS = [
    "SymbolType", "InstructionTextTokenType", "FunctionGraphType", "HighLevelILOperation", "LinearDisassemblyLineType",
    "RenderLayerDefaultEnableState", "HighlightStandardColor", "SettingsScope", "SegmentFlag", "SectionSemantics",
    "MessageBoxButtonSet", "MessageBoxIcon", "MessageBoxButtonResult", "BranchType",
]


@pytest.mark.parametrize("name", FAKE_ENUMS)
def test_fake_enums_match_real_values(name):
    real = _real_enum(name)
    fake_enum = getattr(fake, name)
    assert issubclass(fake_enum, enum.Enum)
    for member in fake_enum:
        assert real.get(member.name) == member.value, (name, member.name)
    if name in ("HighLevelILOperation", "FunctionGraphType", "RenderLayerDefaultEnableState", "InstructionTextTokenType"):
        assert {m.name for m in fake_enum} == set(real), "the fake lists every member"


def test_operation_names_used_by_the_adapter_exist():
    from boilerplate_hider import bn_adapter

    real = _real_enum("HighLevelILOperation")
    used = {"HLIL_BLOCK", "HLIL_IF", "HLIL_NOP", "HLIL_SWITCH", "HLIL_CASE"}
    used |= set(bn_adapter._WHILE_OPS) | set(bn_adapter._DO_WHILE_OPS) | set(bn_adapter._FOR_OPS)
    assert used <= set(real)
    assert set(bn_adapter._SYMBOL_TOKEN_TYPES) <= set(_real_enum("InstructionTextTokenType"))
    assert set(bn_adapter._HLIL_GRAPH_TYPES) <= set(_real_enum("FunctionGraphType"))
    assert "EnabledByDefaultRenderLayerDefaultEnableState" in _real_enum("RenderLayerDefaultEnableState")
    token_types = _real_enum("InstructionTextTokenType")
    assert "CommentToken" in token_types and "IndentationToken" in token_types
    assert set(bn_adapter._PREFIX_TOKEN_TYPES) <= set(token_types)
    assert {"HLIL_BP", "HLIL_TRAP", "HLIL_UNDEF", "HLIL_UNREACHABLE", "HLIL_TAILCALL", "HLIL_DEREF"} <= set(real)


def test_types_are_exported():
    with open(os.path.join(API_DIR, "__init__.py"), encoding="utf-8") as handle:
        source = handle.read()
    assert "from .types import *" in source


def test_render_layer_dispatch_matches_the_fake():
    """The real base class routes HLIL bodies and HLIL blocks the way the fake does."""
    with open(os.path.join(API_DIR, "renderlayer.py"), encoding="utf-8") as handle:
        source = handle.read()
    for body in ("HLIL Function Body", "HLIL SSA Function Body", "Language Representation Function Body"):
        assert '"%s"' % body in source
    assert "self.apply_to_high_level_il_body(lines[0].function, lines)" in source
    assert "return self.apply_to_high_level_il_block(block, lines)" in source


def test_top_level_exports_used_by_the_plugin():
    with open(os.path.join(API_DIR, "__init__.py"), encoding="utf-8") as handle:
        source = handle.read()
    for module in ("binaryview", "plugin", "settings", "interaction", "enums", "function", "basicblock",
                   "highlevelil", "lineardisassembly", "renderlayer", "architecture", "flowgraph", "mainthread", "types"):
        assert "from .%s import *" % module in source, module
    for name in ("log_info", "log_warn", "log_error", "log_debug"):
        assert name in source
    for module in ("renderlayer.py", "highlevelil.py", "lineardisassembly.py", "flowgraph.py", "mainthread.py"):
        assert not any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in n.targets) for n in tree(module).body), (
            "%s restricts its exports" % module
        )
    assert sys.modules["binaryninja"] is fake
