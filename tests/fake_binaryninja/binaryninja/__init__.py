"""Minimal stand-in for the parts of the Binary Ninja Python API the plugin uses.

For unit tests only.  Names, signatures and enum values follow the real
``binaryninja`` API (checked by tests/test_bn_api_conformance.py when an
installation is available); behaviour is simplified and deterministic, e.g.
``BackgroundTaskThread.start`` runs the task synchronously.
"""

from __future__ import annotations

import contextlib
import enum
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

FAKE = True

# --------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------
LOG: List[Tuple[str, str]] = []


def _log(level: str, text: Any) -> None:
    LOG.append((level, str(text)))


def log_debug(text: Any, logger: str = "") -> None:
    _log("debug", text)


def log_info(text: Any, logger: str = "") -> None:
    _log("info", text)


def log_warn(text: Any, logger: str = "") -> None:
    _log("warn", text)


def log_error(text: Any, logger: str = "") -> None:
    _log("error", text)


def log_alert(text: Any, logger: str = "") -> None:
    _log("alert", text)


# --------------------------------------------------------------------------
# enums (values match binaryninja.enums)
# --------------------------------------------------------------------------
class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class InstructionTextTokenType(enum.IntEnum):
    TextToken = 0
    InstructionToken = 1
    OperandSeparatorToken = 2
    RegisterToken = 3
    IntegerToken = 4
    PossibleAddressToken = 5
    BeginMemoryOperandToken = 6
    EndMemoryOperandToken = 7
    FloatingPointToken = 8
    AnnotationToken = 9
    CodeRelativeAddressToken = 10
    ArgumentNameToken = 11
    HexDumpByteValueToken = 12
    HexDumpSkippedByteToken = 13
    HexDumpInvalidByteToken = 14
    HexDumpTextToken = 15
    OpcodeToken = 16
    StringToken = 17
    CharacterConstantToken = 18
    KeywordToken = 19
    TypeNameToken = 20
    FieldNameToken = 21
    NameSpaceToken = 22
    NameSpaceSeparatorToken = 23
    TagToken = 24
    StructOffsetToken = 25
    StructOffsetByteValueToken = 26
    StructureHexDumpTextToken = 27
    GotoLabelToken = 28
    CommentToken = 29
    PossibleValueToken = 30
    PossibleValueTypeToken = 31
    ArrayIndexToken = 32
    IndentationToken = 33
    UnknownMemoryToken = 34
    EnumerationMemberToken = 35
    OperationToken = 36
    BaseStructureNameToken = 37
    BaseStructureSeparatorToken = 38
    BraceToken = 39
    ValueLocationToken = 40
    CodeSymbolToken = 64
    DataSymbolToken = 65
    LocalVariableToken = 66
    ImportToken = 67
    AddressDisplayToken = 68
    IndirectImportToken = 69
    ExternalSymbolToken = 70
    StackVariableToken = 71
    AddressSeparatorToken = 72
    CollapsedInformationToken = 73
    CollapseStateIndicatorToken = 74
    NewLineToken = 75


class FunctionGraphType(enum.IntEnum):
    InvalidILViewType = -1
    NormalFunctionGraph = 0
    LowLevelILFunctionGraph = 1
    LiftedILFunctionGraph = 2
    LowLevelILSSAFormFunctionGraph = 3
    MediumLevelILFunctionGraph = 4
    MediumLevelILSSAFormFunctionGraph = 5
    MappedMediumLevelILFunctionGraph = 6
    MappedMediumLevelILSSAFormFunctionGraph = 7
    HighLevelILFunctionGraph = 8
    HighLevelILSSAFormFunctionGraph = 9
    HighLevelLanguageRepresentationFunctionGraph = 10


class HighLevelILOperation(enum.IntEnum):
    HLIL_NOP = 0
    HLIL_BLOCK = 1
    HLIL_IF = 2
    HLIL_WHILE = 3
    HLIL_DO_WHILE = 4
    HLIL_FOR = 5
    HLIL_SWITCH = 6
    HLIL_CASE = 7
    HLIL_BREAK = 8
    HLIL_CONTINUE = 9
    HLIL_JUMP = 10
    HLIL_RET = 11
    HLIL_NORET = 12
    HLIL_GOTO = 13
    HLIL_LABEL = 14
    HLIL_VAR_DECLARE = 15
    HLIL_VAR_INIT = 16
    HLIL_ASSIGN = 17
    HLIL_ASSIGN_UNPACK = 18
    HLIL_FORCE_VER = 19
    HLIL_ASSERT = 20
    HLIL_VAR = 21
    HLIL_STRUCT_FIELD = 22
    HLIL_ARRAY_INDEX = 23
    HLIL_SPLIT = 24
    HLIL_DEREF = 25
    HLIL_DEREF_FIELD = 26
    HLIL_ADDRESS_OF = 27
    HLIL_PASS_BY_REF = 28
    HLIL_RETURN_BY_REF = 29
    HLIL_CONST = 30
    HLIL_CONST_DATA = 31
    HLIL_CONST_PTR = 32
    HLIL_EXTERN_PTR = 33
    HLIL_FLOAT_CONST = 34
    HLIL_IMPORT = 35
    HLIL_ADD = 36
    HLIL_ADC = 37
    HLIL_SUB = 38
    HLIL_SBB = 39
    HLIL_AND = 40
    HLIL_OR = 41
    HLIL_XOR = 42
    HLIL_LSL = 43
    HLIL_LSR = 44
    HLIL_ASR = 45
    HLIL_ROL = 46
    HLIL_RLC = 47
    HLIL_ROR = 48
    HLIL_RRC = 49
    HLIL_MUL = 50
    HLIL_MULU_DP = 51
    HLIL_MULS_DP = 52
    HLIL_DIVU = 53
    HLIL_DIVU_DP = 54
    HLIL_DIVS = 55
    HLIL_DIVS_DP = 56
    HLIL_MODU = 57
    HLIL_MODU_DP = 58
    HLIL_MODS = 59
    HLIL_MODS_DP = 60
    HLIL_NEG = 61
    HLIL_NOT = 62
    HLIL_SX = 63
    HLIL_ZX = 64
    HLIL_LOW_PART = 65
    HLIL_CALL = 66
    HLIL_CMP_E = 67
    HLIL_CMP_NE = 68
    HLIL_CMP_SLT = 69
    HLIL_CMP_ULT = 70
    HLIL_CMP_SLE = 71
    HLIL_CMP_ULE = 72
    HLIL_CMP_SGE = 73
    HLIL_CMP_UGE = 74
    HLIL_CMP_SGT = 75
    HLIL_CMP_UGT = 76
    HLIL_TEST_BIT = 77
    HLIL_BOOL_TO_INT = 78
    HLIL_ADD_OVERFLOW = 79
    HLIL_SYSCALL = 80
    HLIL_TAILCALL = 81
    HLIL_INTRINSIC = 82
    HLIL_BP = 83
    HLIL_TRAP = 84
    HLIL_UNDEF = 85
    HLIL_UNIMPL = 86
    HLIL_UNIMPL_MEM = 87
    HLIL_STRUCT_INIT = 88
    HLIL_STRUCT_INIT_FIELD = 89
    HLIL_FADD = 90
    HLIL_FSUB = 91
    HLIL_FMUL = 92
    HLIL_FDIV = 93
    HLIL_FSQRT = 94
    HLIL_FNEG = 95
    HLIL_FABS = 96
    HLIL_FLOAT_TO_INT = 97
    HLIL_INT_TO_FLOAT = 98
    HLIL_FLOAT_CONV = 99
    HLIL_ROUND_TO_INT = 100
    HLIL_FLOOR = 101
    HLIL_CEIL = 102
    HLIL_FTRUNC = 103
    HLIL_FCMP_E = 104
    HLIL_FCMP_NE = 105
    HLIL_FCMP_LT = 106
    HLIL_FCMP_LE = 107
    HLIL_FCMP_GE = 108
    HLIL_FCMP_GT = 109
    HLIL_FCMP_O = 110
    HLIL_FCMP_UO = 111
    HLIL_UNREACHABLE = 112
    HLIL_WHILE_SSA = 113
    HLIL_DO_WHILE_SSA = 114
    HLIL_FOR_SSA = 115
    HLIL_VAR_INIT_SSA = 116
    HLIL_ASSIGN_MEM_SSA = 117
    HLIL_ASSIGN_UNPACK_MEM_SSA = 118
    HLIL_FORCE_VER_SSA = 119
    HLIL_ASSERT_SSA = 120
    HLIL_VAR_SSA = 121
    HLIL_VAR_SSA_PARTIAL = 122
    HLIL_ARRAY_INDEX_SSA = 123
    HLIL_DEREF_SSA = 124
    HLIL_DEREF_FIELD_SSA = 125
    HLIL_CALL_SSA = 126
    HLIL_SYSCALL_SSA = 127
    HLIL_INTRINSIC_SSA = 128
    HLIL_VAR_PHI = 129
    HLIL_MEM_PHI = 130
    HLIL_BSWAP = 131
    HLIL_POPCNT = 132
    HLIL_CLZ = 133
    HLIL_CTZ = 134
    HLIL_RBIT = 135
    HLIL_CLS = 136
    HLIL_MINS = 137
    HLIL_MAXS = 138
    HLIL_MINU = 139
    HLIL_MAXU = 140
    HLIL_ABS = 141


class LinearDisassemblyLineType(enum.IntEnum):
    BlankLineType = 0
    BasicLineType = 1
    CodeDisassemblyLineType = 2
    DataVariableLineType = 3
    HexDumpLineType = 4
    FunctionHeaderLineType = 5
    FunctionHeaderStartLineType = 6
    FunctionHeaderEndLineType = 7
    FunctionContinuationLineType = 8
    LocalVariableLineType = 9
    LocalVariableListEndLineType = 10
    FunctionEndLineType = 11
    NoteStartLineType = 12
    NoteLineType = 13
    NoteEndLineType = 14
    SectionStartLineType = 15
    SectionEndLineType = 16
    SectionSeparatorLineType = 17
    NonContiguousSeparatorLineType = 18
    AnalysisWarningLineType = 19
    CollapsedFunctionEndLineType = 20


class RenderLayerDefaultEnableState(enum.IntEnum):
    DisabledByDefaultRenderLayerDefaultEnableState = 0
    EnabledByDefaultRenderLayerDefaultEnableState = 1
    AlwaysEnabledRenderLayerDefaultEnableState = 2


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


# --------------------------------------------------------------------------
# PluginCommand (records registrations)
# --------------------------------------------------------------------------
@dataclass
class RegisteredCommand:
    kind: str
    name: str
    description: str
    action: Callable[..., Any]
    is_valid: Optional[Callable[..., Any]]


class PluginCommand:
    registered: List[RegisteredCommand] = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Any, is_valid: Any) -> None:
        if not isinstance(name, str) or not name:
            raise TypeError("command name must be a non-empty string")
        if not isinstance(description, str):
            raise TypeError("command description must be a string")
        if not callable(action):
            raise TypeError("command action must be callable")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable or None")
        cls.registered.append(RegisteredCommand(kind, name, description, action, is_valid))

    @classmethod
    def register(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._add("range", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._add("function", name, description, action, is_valid)

    @classmethod
    def get(cls, name: str) -> Optional[RegisteredCommand]:
        for command in cls.registered:
            if command.name == name:
                return command
        return None


# --------------------------------------------------------------------------
# Settings (dict backed; one shared store like the real "default" instance)
# --------------------------------------------------------------------------
_SETTING_TYPES = {"array", "boolean", "number", "string", "object"}


class Settings:
    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[str, Any] = {}
    _resource_values: Dict[Tuple[int, str], Any] = {}

    def __init__(self, instance_id: Optional[str] = None, handle: Any = None) -> None:
        self._instance_id = instance_id or "default"

    @property
    def instance_id(self) -> str:
        return self._instance_id

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)  # the real API also requires valid JSON
        group, _, name = key.partition(".")
        if not name or group not in self._groups:
            return False
        if not all(item in props for item in ("title", "type", "description")):
            return False
        if props["type"] not in _SETTING_TYPES:
            return False
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def keys(self) -> List[str]:
        return sorted(self._schema)

    def _names(self, key: str) -> List[str]:
        """``key`` and its ``aliases`` (deprecated keys whose stored values still apply, as in Binary Ninja)."""
        return [key] + [alias for alias in self._schema[key].get("aliases", ()) if isinstance(alias, str)]

    def _lookup(self, key: str, resource: Any, scope: Any) -> Tuple[Any, "SettingsScope"]:
        """The value and the scope it came from; ``scope`` is the highest scope consulted.

        Values are stored even for keys nobody registered (a settings file read
        before the plugin loads), so a renamed key finds them through its aliases.
        """
        if key not in self._schema:
            raise KeyError(key)
        names = self._names(key)
        if resource is not None and scope in (SettingsScope.SettingsAutoScope, SettingsScope.SettingsResourceScope):
            for name in names:
                if (id(resource), name) in self._resource_values:
                    return self._resource_values[(id(resource), name)], SettingsScope.SettingsResourceScope
        if scope != SettingsScope.SettingsDefaultScope:
            for name in names:
                if name in self._values:
                    return self._values[name], SettingsScope.SettingsUserScope
        return self._schema[key].get("default"), SettingsScope.SettingsDefaultScope

    def _get(self, key: str, resource: Any) -> Any:
        return self._lookup(key, resource, SettingsScope.SettingsAutoScope)[0]

    def get_bool_with_scope(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> Tuple[bool, "SettingsScope"]:
        value, found = self._lookup(key, resource, scope)
        return bool(value), found

    def get_integer_with_scope(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> Tuple[int, "SettingsScope"]:
        value, found = self._lookup(key, resource, scope)
        return int(value), found

    def get_string_with_scope(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> Tuple[str, "SettingsScope"]:
        value, found = self._lookup(key, resource, scope)
        return str(value), found

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource))

    def get_double(self, key: str, resource: Any = None) -> float:
        return float(self._get(key, resource))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, resource))

    def get_string_list(self, key: str, resource: Any = None) -> List[str]:
        return list(self._get(key, resource))

    def _set(self, key: str, value: Any, resource: Any, scope: Any) -> bool:
        if key not in self._schema:
            return False
        if resource is not None:
            self._resource_values[(id(resource), key)] = value
        else:
            self._values[key] = value
        return True

    def set_bool(self, key: str, value: bool, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, scope)

    def set_integer(self, key: str, value: int, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, value, resource, scope)

    def set_string(self, key: str, value: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, value, resource, scope)

    def reset(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        self._values.pop(key, None)
        if resource is not None:
            self._resource_values.pop((id(resource), key), None)
        return True


# --------------------------------------------------------------------------
# background tasks (start() runs synchronously)
# --------------------------------------------------------------------------
class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        self.progress_history: List[str] = [initial_progress_text]

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name == "progress" and "progress_history" in self.__dict__:
            self.progress_history.append(value)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    started: List["BackgroundTaskThread"] = []

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        BackgroundTask.__init__(self, initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        try:
            self.run()
        finally:
            self.finish()

    def join(self) -> None:
        pass


# --------------------------------------------------------------------------
# tokens and lines
# --------------------------------------------------------------------------
@dataclass
class InstructionTextToken:
    type: Any
    text: str
    value: int = 0
    size: int = 0
    operand: int = 0xFFFFFFFF
    context: int = 0
    address: int = 0
    confidence: int = 255
    typeNames: List[str] = field(default_factory=list)
    width: int = 0
    il_expr_index: int = 0xFFFFFFFFFFFFFFFF

    def __post_init__(self) -> None:
        if self.width == 0:
            self.width = len(self.text)

    def __str__(self) -> str:
        return self.text


class DisassemblyTextLine:
    def __init__(
        self,
        tokens: List[InstructionTextToken],
        address: Optional[int] = None,
        il_instr: Any = None,
        color: Any = None,
        tags: Any = None,
        type_info: Any = None,
    ) -> None:
        self.tokens = tokens
        self.address = address
        self.il_instruction = il_instr
        self.highlight = color
        self.tags = tags or []
        self.type_info = type_info

    def __str__(self) -> str:
        return "".join(token.text for token in self.tokens)

    def __repr__(self) -> str:
        return "<DisassemblyTextLine %s>" % self


class LinearDisassemblyLine:
    def __init__(self, line_type: Any, func: Any, block: Any, contents: DisassemblyTextLine, view: Any = None) -> None:
        self.type = line_type
        if view is None and func is not None:
            view = func.view
        self.view = view
        self.function = func
        self.block = block
        self.contents = contents

    def __str__(self) -> str:
        return str(self.contents)


class LinearViewObjectIdentifier:
    def __init__(self, name: str) -> None:
        self.name = name


class LinearViewObject:
    def __init__(self, name: str) -> None:
        self.identifier = LinearViewObjectIdentifier(name)


class BranchType(enum.IntEnum):
    UnconditionalBranch = 0
    FalseBranch = 1
    TrueBranch = 2
    CallDestination = 3
    FunctionReturn = 4
    SystemCall = 5
    IndirectBranch = 6
    ExceptionBranch = 7
    UnresolvedBranch = 127
    UserDefinedBranch = 128


class EdgeStyle:
    def __init__(self, style: Any = None, width: Optional[int] = None, theme_color: Any = None) -> None:
        self.style = style
        self.width = width or 0
        self.color = theme_color


class FlowGraphEdge:
    def __init__(self, branch_type: Any, source: "FlowGraphNode", target: "FlowGraphNode", points: List[Any], back_edge: bool, style: EdgeStyle) -> None:
        self.type = BranchType(branch_type)
        self.source = source
        self.target = target
        self.points = points
        self.back_edge = back_edge
        self.style = style


class FlowGraphNode:
    """Like the real node: created for a graph; edges only to nodes already in it."""

    def __init__(self, graph: Optional["FlowGraph"] = None, handle: Any = None) -> None:
        if graph is None and handle is None:
            raise ValueError("flow graph node must be associated with a graph")
        self._graph = graph
        self.lines: List[DisassemblyTextLine] = []
        self.basic_block: Any = None
        self.highlight: Any = HighlightStandardColor.NoHighlightColor
        self._edges: List[FlowGraphEdge] = []

    @property
    def graph(self) -> Optional["FlowGraph"]:
        return self._graph

    @property
    def outgoing_edges(self) -> List[FlowGraphEdge]:
        return list(self._edges)

    @property
    def incoming_edges(self) -> List[FlowGraphEdge]:
        graph = self._graph
        nodes = graph.nodes if graph is not None else []
        return [edge for node in nodes for edge in node._edges if edge.target is self]

    def add_outgoing_edge(self, edge_type: Any, target: "FlowGraphNode", style: Optional[EdgeStyle] = None) -> None:
        if not target.is_valid_for_graph(self._graph):
            raise ValueError("Target of edge has not been added to the owning graph")
        if style is None:
            style = EdgeStyle()
        elif not isinstance(style, EdgeStyle):
            raise AttributeError("style must be of type EdgeStyle")
        self._edges.append(FlowGraphEdge(edge_type, self, target, [], False, style))

    def is_valid_for_graph(self, graph: Optional["FlowGraph"]) -> bool:
        return graph is not None and any(node is self for node in graph.nodes)

    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)


class FlowGraph:
    """Node list with append / replace / clear like binaryninja.FlowGraph."""

    def __init__(self, handle: Any = None) -> None:
        self._nodes: List[FlowGraphNode] = []
        self.cleared = 0

    @property
    def nodes(self) -> List[FlowGraphNode]:
        return list(self._nodes)

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    def append(self, node: FlowGraphNode) -> int:
        self._nodes.append(node)
        return len(self._nodes) - 1

    def replace(self, index: int, node: FlowGraphNode) -> None:
        old = self._nodes[index]
        self._nodes[index] = node
        for other in self._nodes:
            for edge in other._edges:
                if edge.target is old:
                    edge.target = node

    def clear(self) -> None:
        self._nodes.clear()
        self.cleared += 1


# --------------------------------------------------------------------------
# RenderLayer (mirrors the dispatch logic of binaryninja.renderlayer)
# --------------------------------------------------------------------------
class RenderLayer:
    name: Optional[str] = None
    default_enable_state = RenderLayerDefaultEnableState.DisabledByDefaultRenderLayerDefaultEnableState
    registered: List["RenderLayer"] = []

    def __init__(self, handle: Any = None) -> None:
        self.handle = handle

    @classmethod
    def register(cls) -> None:
        layer = cls()
        assert layer.__class__.name is not None
        RenderLayer.registered.append(layer)

    def apply_to_disassembly_block(self, block: Any, lines: List[DisassemblyTextLine]) -> List[DisassemblyTextLine]:
        return lines

    def apply_to_low_level_il_block(self, block: Any, lines: List[DisassemblyTextLine]) -> List[DisassemblyTextLine]:
        return lines

    def apply_to_medium_level_il_block(self, block: Any, lines: List[DisassemblyTextLine]) -> List[DisassemblyTextLine]:
        return lines

    def apply_to_high_level_il_block(self, block: Any, lines: List[DisassemblyTextLine]) -> List[DisassemblyTextLine]:
        return lines

    def apply_to_high_level_il_body(self, function: Any, lines: List[LinearDisassemblyLine]) -> List[LinearDisassemblyLine]:
        return lines

    def apply_to_misc_linear_lines(self, obj: Any, prev: Any, next: Any, lines: List[LinearDisassemblyLine]) -> List[LinearDisassemblyLine]:
        return lines

    def apply_to_block(self, block: Any, lines: List[DisassemblyTextLine]) -> List[DisassemblyTextLine]:
        if not block.is_il:
            return self.apply_to_disassembly_block(block, lines)
        if block.is_low_level_il:
            return self.apply_to_low_level_il_block(block, lines)
        if block.is_medium_level_il:
            return self.apply_to_medium_level_il_block(block, lines)
        if block.is_high_level_il:
            return self.apply_to_high_level_il_block(block, lines)
        return lines

    def apply_to_flow_graph(self, graph: FlowGraph) -> None:
        for node in graph.nodes:
            lines = node.lines
            if node.basic_block is not None:
                lines = self.apply_to_block(node.basic_block, lines)
            node.lines = lines

    def apply_to_linear_view_object(self, obj: Any, prev: Any, next: Any, lines: List[LinearDisassemblyLine]) -> List[LinearDisassemblyLine]:
        if lines and obj.identifier.name in (
            "HLIL Function Body",
            "HLIL SSA Function Body",
            "Language Representation Function Body",
        ):
            return self.apply_to_high_level_il_body(lines[0].function, lines)
        return self.apply_to_misc_linear_lines(obj, prev, next, lines)


# --------------------------------------------------------------------------
# HLIL
# --------------------------------------------------------------------------
_OPERAND_NAMES = ("body", "condition", "true", "false", "cases", "default", "values", "init", "update", "src", "dest", "params")


class HighLevelILInstruction:
    """Fake HLIL instruction.  Operands are plain attributes set by the builder."""

    def __init__(
        self,
        function: "HighLevelILFunction",
        operation: HighLevelILOperation,
        expr_index: int,
        instr_index: int,
        address: int,
        tokens: Optional[List[InstructionTextToken]] = None,
        as_ast: bool = True,
        **operands: Any,
    ) -> None:
        self.function = function
        self.operation = operation
        self.expr_index = expr_index
        self.instr_index = instr_index
        self.address = address
        self._tokens = list(tokens or [])
        self.as_ast = as_ast
        self.non_ssa_form: Optional["HighLevelILInstruction"] = None
        self.variables_read: Optional[List[Any]] = None
        self.variables_written: Optional[List[Any]] = None
        self.variables_address_taken: Optional[List[Any]] = None
        for name in _OPERAND_NAMES:
            setattr(self, name, operands.pop(name, None))
        if operands:
            raise TypeError("unknown operands %s" % sorted(operands))

    @property
    def tokens(self) -> List[InstructionTextToken]:
        if self.operation in (HighLevelILOperation.HLIL_IF, HighLevelILOperation.HLIL_WHILE, HighLevelILOperation.HLIL_SWITCH):
            # real AST tokens of a compound statement include the nested body
            nested = list(self._tokens)
            for child in (self.true, self.false, self.body):
                if child is not None:
                    nested.extend(child.tokens)
            return nested
        if self.operation == HighLevelILOperation.HLIL_BLOCK:
            return [token for child in (self.body or []) for token in child.tokens]
        return list(self._tokens)

    def __str__(self) -> str:
        return "".join(token.text for token in self.tokens)

    def __repr__(self) -> str:
        return "<%s: %s>" % (self.operation.name, self)

    @property
    def vars_read(self) -> List[Any]:
        if self.variables_read is None:
            raise AttributeError("vars_read not set on this fake instruction")
        return list(self.variables_read)

    @property
    def vars_written(self) -> List[Any]:
        return list(self.variables_written or [])

    @property
    def vars_address_taken(self) -> List[Any]:
        return list(self.variables_address_taken or [])


@dataclass
class Variable:
    name: str


class HighLevelILFunction:
    def __init__(self, source_function: Any = None, ssa: bool = False) -> None:
        self.source_function = source_function
        self.root: Optional[HighLevelILInstruction] = None
        self.instructions_by_index: Dict[int, HighLevelILInstruction] = {}
        self.il_form = (
            FunctionGraphType.HighLevelILSSAFormFunctionGraph if ssa else FunctionGraphType.HighLevelILFunctionGraph
        )
        self.ssa_form: Optional["HighLevelILFunction"] = None

    @property
    def view(self) -> Any:
        return self.source_function.view if self.source_function is not None else None

    def __len__(self) -> int:
        return len(self.instructions_by_index)

    def __getitem__(self, i: int) -> HighLevelILInstruction:
        return self.instructions_by_index[i]

    @property
    def instructions(self) -> Iterator[HighLevelILInstruction]:
        for index in sorted(self.instructions_by_index):
            yield self.instructions_by_index[index]


class BasicBlock:
    def __init__(self, function: Any, graph_type: FunctionGraphType = FunctionGraphType.NormalFunctionGraph, il_function: Any = None) -> None:
        self.function = function
        self.function_graph_type = graph_type
        self.il_function = il_function

    @property
    def is_il(self) -> bool:
        return self.function_graph_type != FunctionGraphType.NormalFunctionGraph

    @property
    def is_low_level_il(self) -> bool:
        return self.function_graph_type in (
            FunctionGraphType.LowLevelILFunctionGraph,
            FunctionGraphType.LiftedILFunctionGraph,
            FunctionGraphType.LowLevelILSSAFormFunctionGraph,
        )

    @property
    def is_medium_level_il(self) -> bool:
        return self.function_graph_type in (
            FunctionGraphType.MediumLevelILFunctionGraph,
            FunctionGraphType.MediumLevelILSSAFormFunctionGraph,
            FunctionGraphType.MappedMediumLevelILFunctionGraph,
            FunctionGraphType.MappedMediumLevelILSSAFormFunctionGraph,
        )

    @property
    def is_high_level_il(self) -> bool:
        return self.function_graph_type in (
            FunctionGraphType.HighLevelILFunctionGraph,
            FunctionGraphType.HighLevelILSSAFormFunctionGraph,
            FunctionGraphType.HighLevelLanguageRepresentationFunctionGraph,
        )


class HighLevelILBasicBlock(BasicBlock):
    pass


# --------------------------------------------------------------------------
# symbols, functions, views
# --------------------------------------------------------------------------
class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None, raw_name: Optional[str] = None) -> None:
        self.type = sym_type
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name or short_name
        self.raw_name = raw_name or short_name
        self.name = self.full_name


Symbol = CoreSymbol


class BoolWithConfidence:
    def __init__(self, value: bool, confidence: int = 255) -> None:
        self.value = bool(value)
        self.confidence = confidence

    def __bool__(self) -> bool:
        return self.value


class Type:
    """Just enough of binaryninja.types.Type: ``str()`` gives the C spelling."""

    def __init__(self, text: str) -> None:
        self.text = text

    @staticmethod
    def void() -> "Type":
        return Type("void")

    @staticmethod
    def int(width: int, sign: bool = True) -> "Type":
        return Type(("int%d_t" if sign else "uint%d_t") % (width * 8))

    @staticmethod
    def pointer(arch: Any, type: "Type", const: Any = False, volatile: Any = False, ref_type: Any = None) -> "PointerBuilder":
        return PointerBuilder(type, bool(const), bool(volatile))

    def immutable_copy(self) -> "Type":
        return self

    def mutable_copy(self) -> "Type":
        return Type(self.text)

    @property
    def const(self) -> "BoolWithConfidence":
        return BoolWithConfidence(getattr(self, "_const", False))

    @property
    def volatile(self) -> "BoolWithConfidence":
        return BoolWithConfidence(getattr(self, "_volatile", False))

    def __str__(self) -> str:
        return self.text

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Type) and other.text == self.text

    def __hash__(self) -> int:
        return hash(self.text)


class FunctionType(Type):
    """A function type: return value, parameter spellings and "can return"."""

    def __init__(self, ret: Optional[Type] = None, params: Sequence[str] = (), can_return: bool = True) -> None:
        self.return_value = ret if ret is not None else Type.void()
        self.parameters = list(params)
        self._can_return = bool(can_return)
        Type.__init__(self, "%s%s (%s)" % (self.return_value, "" if can_return else " __noreturn", ", ".join(self.parameters)))

    @property
    def can_return(self) -> "BoolWithConfidence":
        return BoolWithConfidence(self._can_return)

    def mutable_copy(self) -> "FunctionBuilder":
        return FunctionBuilder(self.return_value, self.parameters, self._can_return)


class FunctionBuilder:
    def __init__(self, ret: Type, params: Sequence[str], can_return: bool) -> None:
        self.return_value = ret
        self.parameters = list(params)
        self.can_return = can_return

    def immutable_copy(self) -> FunctionType:
        return FunctionType(self.return_value, self.parameters, bool(self.can_return))


class PointerType(Type):
    def __init__(self, target: Type, const: bool = False, volatile: bool = False) -> None:
        self.target = target
        self._const = bool(const)
        self._volatile = bool(volatile)
        Type.__init__(self, "%s*%s" % (target, " const" if const else ""))


class PointerBuilder:
    def __init__(self, target: Type, const: bool, volatile: bool) -> None:
        self.target = target
        self.const = const
        self.volatile = volatile

    def immutable_copy(self) -> PointerType:
        return PointerType(self.target, self.const, self.volatile)


@dataclass
class DataVariable:
    address: int
    type: Any
    auto_discovered: bool = True


class Platform:
    def __init__(self, name: str) -> None:
        self.name = name


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8) -> None:
        self.name = name
        self.address_size = address_size


class Function:
    def __init__(self, view: "BinaryView", start: int, name: str, hlil: Optional[HighLevelILFunction] = None, available: bool = True) -> None:
        self.view = view
        self.start = start
        self.name = name
        self.symbol = CoreSymbol(SymbolType.FunctionSymbol, start, name)
        self._hlil = hlil
        self._available = available
        self.hlil_requests = 0
        self.raise_on_hlil: Optional[BaseException] = None
        self.comments: Dict[int, str] = {}
        self._return_type: Any = Type.int(8)
        self._can_return = True
        self.type_changes: List[Tuple[str, Any]] = []
        self.platform: Optional[Platform] = getattr(view, "platform", None)
        self.total_bytes = 0x40  # bytes in the function's basic blocks
        if hlil is not None:
            hlil.source_function = self

    def set_hlil(self, hlil: Optional[HighLevelILFunction], available: bool = True) -> None:
        self._hlil = hlil
        self._available = available
        if hlil is not None:
            hlil.source_function = self

    @property
    def hlil(self) -> Optional[HighLevelILFunction]:
        self.hlil_requests += 1
        if self.raise_on_hlil is not None:
            raise self.raise_on_hlil
        self._available = True
        return self._hlil

    @property
    def high_level_il(self) -> Optional[HighLevelILFunction]:
        return self.hlil

    @property
    def hlil_if_available(self) -> Optional[HighLevelILFunction]:
        return self._hlil if self._available else None

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self.comments[addr] = comment

    @property
    def return_type(self) -> Any:
        return self._return_type

    @return_type.setter
    def return_type(self, value: Any) -> None:
        self.type_changes.append(("return_type", value))
        self._return_type = value

    @property
    def can_return(self) -> "BoolWithConfidence":
        return BoolWithConfidence(self._can_return)

    @can_return.setter
    def can_return(self, value: Any) -> None:
        self.type_changes.append(("can_return", bool(value)))
        self._can_return = bool(value)

    def __repr__(self) -> str:
        return "<func: %#x %s>" % (self.start, self.name)


@dataclass
class Segment:
    start: int
    length: int
    flags: int

    @property
    def end(self) -> int:
        return self.start + self.length

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)


@dataclass
class Section:
    name: str
    start: int
    length: int
    semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics

    @property
    def end(self) -> int:
        return self.start + self.length


class FileMetadata:
    def __init__(self, filename: str) -> None:
        self.filename = filename


class BinaryView:
    """Bytearray-backed view with functions, symbols, metadata, comments and reports."""

    def __init__(self, data: bytes = b"", start: int = 0, filename: str = "sample.bin") -> None:
        self._data = bytearray(data)
        self.start = start
        self.file = FileMetadata(filename)
        self._functions: List[Function] = []
        self._symbols: Dict[str, List[CoreSymbol]] = {}
        self._metadata: Dict[str, Any] = {}
        self.segments: List[Segment] = []
        self.sections: Dict[str, Section] = {}
        self.comments: Dict[int, str] = {}
        self.reports: List[Tuple[str, str, str]] = []
        self.text_reports: List[Tuple[str, str]] = []
        self.transactions = 0
        self.analysis_updates = 0
        self.view_type = "ELF"
        self.platform: Optional[Platform] = Platform("linux-x86_64")
        self.arch: Optional[Architecture] = Architecture()
        self._data_vars: Dict[int, DataVariable] = {}
        self.user_data_vars: List[Tuple[int, Any]] = []

    @property
    def end(self) -> int:
        return self.start + len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)

    # data ---------------------------------------------------------------
    def read(self, addr: int, length: int) -> bytes:
        if length <= 0 or addr < self.start:
            return b""
        offset = addr - self.start
        return bytes(self._data[offset:offset + length])

    def write(self, addr: int, data: bytes, except_on_relocation: bool = True) -> int:
        offset = addr - self.start
        if offset < 0 or offset > len(self._data):
            return 0
        count = min(len(data), len(self._data) - offset)
        self._data[offset:offset + count] = data[:count]
        return count

    def add_segment(self, start: int, length: int, flags: int) -> Segment:
        segment = Segment(start, length, flags)
        self.segments.append(segment)
        return segment

    def add_section(self, name: str, start: int, length: int, semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> Section:
        section = Section(name, start, length, semantics)
        self.sections[name] = section
        return section

    # functions and symbols ----------------------------------------------
    @property
    def functions(self) -> List[Function]:
        return list(self._functions)

    def add_function_object(self, function: Function) -> Function:
        self._functions.append(function)
        self.add_symbol(SymbolType.FunctionSymbol, function.name, function.start)
        return function

    def get_function_at(self, addr: int) -> Optional[Function]:
        for function in self._functions:
            if function.start == addr:
                return function
        return None

    def add_symbol(self, sym_type: SymbolType, name: str, addr: int) -> CoreSymbol:
        symbol = CoreSymbol(sym_type, addr, name)
        self._symbols.setdefault(name, []).append(symbol)
        return symbol

    def get_symbols_of_type(self, sym_type: SymbolType, start: Optional[int] = None, length: Optional[int] = None, namespace: Any = None) -> List[CoreSymbol]:
        return [symbol for items in self._symbols.values() for symbol in items if symbol.type == sym_type]

    # data variables -------------------------------------------------------
    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self._data_vars.get(addr)

    def define_data_var(self, addr: int, var_type: Any, name: Any = None) -> DataVariable:
        variable = DataVariable(addr, var_type)
        self._data_vars[addr] = variable
        return variable

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        if not isinstance(var_type, Type):
            raise TypeError("var_type must be a Type")
        self.user_data_vars.append((addr, var_type))
        return self.define_data_var(addr, var_type)

    @property
    def symbols(self) -> Dict[str, List[CoreSymbol]]:
        return {name: list(items) for name, items in self._symbols.items()}

    def get_symbol_at(self, addr: int) -> Optional[CoreSymbol]:
        for items in self._symbols.values():
            for symbol in items:
                if symbol.address == addr:
                    return symbol
        return None

    # metadata, comments, undo -------------------------------------------
    def store_metadata(self, key: str, md: Any, isAuto: bool = False) -> None:
        self._metadata[key] = json.loads(json.dumps(md))

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    def remove_metadata(self, key: str) -> None:
        self._metadata.pop(key, None)

    def set_comment_at(self, addr: int, comment: str) -> None:
        self.comments[addr] = comment

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    @contextlib.contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        self.transactions += 1
        yield

    def update_analysis(self) -> None:
        self.analysis_updates += 1

    # reports ------------------------------------------------------------
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        self.reports.append((title, contents, plaintext))

    def show_plain_text_report(self, title: str, contents: str) -> None:
        self.text_reports.append((title, contents))


# --------------------------------------------------------------------------
# UI state and the main thread
# --------------------------------------------------------------------------
class _Core:
    ui_enabled = False
    main_thread_calls: List[Callable[[], Any]] = []


CORE = _Core()


def core_ui_enabled() -> bool:
    return CORE.ui_enabled


def execute_on_main_thread(func: Callable[[], Any]) -> None:
    CORE.main_thread_calls.append(func)
    func()


# --------------------------------------------------------------------------
# interaction stubs
# --------------------------------------------------------------------------
class _Interaction:
    save_filename: Any = None
    open_filename: Any = None
    text_line: Any = None
    message_box_result: MessageBoxButtonResult = MessageBoxButtonResult.OKButton
    prompts: List[Tuple[str, ...]] = []
    message_boxes: List[Tuple[Any, ...]] = []


INTERACTION = _Interaction()


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> Any:
    INTERACTION.prompts.append(("save", prompt, ext, default_name))
    return INTERACTION.save_filename


def get_open_filename_input(prompt: str, ext: str = "") -> Any:
    INTERACTION.prompts.append(("open", prompt, ext))
    return INTERACTION.open_filename


def get_text_line_input(prompt: str, title: str) -> Any:
    INTERACTION.prompts.append(("text", prompt, title))
    return INTERACTION.text_line


def show_message_box(title: str, text: str, buttons: Any = MessageBoxButtonSet.OKButtonSet, icon: Any = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    INTERACTION.prompts.append(("message", title, text))
    INTERACTION.message_boxes.append((title, text, buttons, icon))
    return INTERACTION.message_box_result


# --------------------------------------------------------------------------
# test support
# --------------------------------------------------------------------------
def reset() -> None:
    """Forget every registration, setting, log line, task and prompt."""
    LOG.clear()
    PluginCommand.registered.clear()
    Settings._groups.clear()
    Settings._schema.clear()
    Settings._values.clear()
    Settings._resource_values.clear()
    BackgroundTaskThread.started.clear()
    RenderLayer.registered.clear()
    CORE.ui_enabled = False
    CORE.main_thread_calls.clear()
    INTERACTION.save_filename = None
    INTERACTION.open_filename = None
    INTERACTION.text_line = None
    INTERACTION.message_box_result = MessageBoxButtonResult.OKButton
    INTERACTION.prompts.clear()
    INTERACTION.message_boxes.clear()
