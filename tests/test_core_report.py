from __future__ import annotations

import json

import pytest

import vectors
from conftest import statements
from boilerplate_hider.core.engine import HiderEngine
from boilerplate_hider.core.errors import ParseError
from boilerplate_hider.core.models import Statement
from boilerplate_hider.core.report import (
    FORMAT_NAME,
    FORMAT_VERSION,
    FunctionReport,
    ReportItem,
    ScanReport,
    _cell,
    function_report,
    render_function_markdown,
    render_listing,
    render_scan_markdown,
    scan_from_json,
    scan_to_json,
)


def report_for(vector, name=None, address=0x140001000):
    stmts = statements(vector.rows)
    for statement in stmts:
        statement.address = address + statement.index * 4
    analysis = HiderEngine().analyze_detailed(stmts, vector.function_name)
    return function_report(name or vector.name, address, stmts, analysis), stmts, analysis


def sample_scan():
    quick, _s, _a = report_for(vectors.UDF_QUICK_GROW_SESSION, "UdfQuickGrowSession", 0x14003E568)
    mixed, _s, _a = report_for(vectors.RTL_RAISE_STATUS, "RtlRaiseStatus", 0x1402A7210)
    kept, _s, _a = report_for(vectors.UDF_IS_8DOT3_NAME, "UdfIs8dot3Name", 0x140050A60)
    runtime, _s, _a = report_for(vectors.GS_HANDLER_CHECK_COMMON, "__GSHandlerCheckCommon", 0x14001C034)
    failed = FunctionReport("broken", 0x140009000, 0, (), error="HiderError: no HLIL available")
    clean = FunctionReport("clean", None, 12, ())
    return ScanReport("udfs.sys", HiderEngine().enabled_names(), (quick, mixed, kept, runtime, failed, clean), False, ("note | one",))


def test_function_report_items():
    report, stmts, analysis = report_for(vectors.UDF_QUICK_GROW_SESSION, "UdfQuickGrowSession", 0x14003E568)
    assert report.name == "UdfQuickGrowSession" and report.address == 0x14003E568
    assert report.statements == len(stmts)
    assert [(item.index, item.pattern, item.role, item.hidden) for item in report.items] == [
        (0, "MSVC_GS", "declaration", True),
        (1, "MSVC_GS", "cookie setup", True),
        (18, "MSVC_GS", "cookie check", True),
    ]
    assert report.items[1].text == "int64_t rax_1 = __security_cookie ^ &var_88"
    assert report.items[1].address == 0x14003E568 + 4
    assert report.hidden_count == 3 and report.counts() == {"MSVC_GS": 3}
    assert report.kept_items == ()


def test_function_report_kept_items_follow_hidden_ones():
    report, _stmts, _analysis = report_for(vectors.UDF_IS_8DOT3_NAME)
    assert [(item.index, item.hidden) for item in report.items] == [(2, True), (44, True), (0, False), (1, False)]
    assert [item.index for item in report.kept_items] == [0, 1]


def test_function_report_rejects_unknown_indices():
    _report, stmts, analysis = report_for(vectors.UDF_QUICK_GROW_SESSION)
    with pytest.raises(ParseError):
        function_report("f", None, stmts[:5], analysis)


def test_markdown_for_one_function():
    report, _stmts, _analysis = report_for(vectors.UDF_QUICK_GROW_SESSION, "UdfQuickGrowSession", 0x14003E568)
    markdown = render_function_markdown(report)
    assert markdown.startswith("# Boilerplate Hider: UdfQuickGrowSession\n")
    assert "3 of 20 statements hidden (MSVC_GS: 3)." in markdown
    assert (
        "| [0x14003e56c](binaryninja://?expr=0x14003e56c) | MSVC_GS | cookie setup | `int64_t rax_1 = __security_cookie ^ &var_88` |"
        in markdown
    )
    assert "Function `UdfQuickGrowSession` at [0x14003e568](binaryninja://?expr=0x14003e568)." in markdown
    assert "Patterns: MSVC_GS, GCC_STACK_PROTECTOR, CFG, CHKSTK." in markdown
    assert "## Recognised but kept visible" not in markdown
    kept, _s, _a = report_for(vectors.UDF_IS_8DOT3_NAME, "UdfIs8dot3Name")
    assert "## Recognised but kept visible" in render_function_markdown(kept, "Title")
    nothing, _s, _a = report_for(vectors.WPP_SF_D, "WPP_SF_D")
    assert "No boilerplate recognised." in render_function_markdown(nothing)
    skipped, _s, _a = report_for(vectors.GS_HANDLER_CHECK_COMMON, "__GSHandlerCheckCommon")
    assert "Not analysed: this function is itself a compiler runtime routine" in render_function_markdown(skipped)
    failed = FunctionReport("broken|name`x", None, 0, (), error="no HLIL")
    text = render_function_markdown(failed)
    assert "Not analysed: no HLIL" in text and " at -." in text and "broken\\|name'x" in text


def test_cells_are_table_safe():
    assert _cell("a | b") == "`a \\| b`"
    assert _cell("x `y` z") == "`` x `y` z ``"
    assert _cell("``") == "``` `` ```"
    assert _cell("") == ""
    assert _cell("line\nbreak") == "`line break`"
    long = _cell("x" * 500)
    assert len(long) < 200 and long.endswith("...`")


def test_listing_removes_hidden_statements_and_indents():
    report, stmts, analysis = report_for(vectors.UDF_QUICK_GROW_SESSION)
    listing = render_listing(stmts, analysis.hidden, "Boilerplate Hider: 3 hidden\nsecond line")
    lines = listing.splitlines()
    assert lines[0] == "// Boilerplate Hider: 3 hidden" and lines[1] == "// second line"
    assert "__security_cookie" not in listing and "__security_check_cookie" not in listing
    assert "    KeDelayExecutionThread(0, 0, &Interval)" in lines
    assert lines[-1] == "return result"
    assert listing.endswith("\n")
    multi = render_listing([Statement(0, "a {\nb\n}", depth=1), Statement(1, "", depth=0)], set())
    assert multi == "    a {\n    b\n    }\n\n"
    assert render_listing([], set()) == "\n"


def test_scan_totals_and_markdown():
    scan = sample_scan()
    totals = scan.totals()
    assert totals == {
        "functions": 6,
        "functions_analysed": 4,
        "functions_with_hidden": 3,
        "functions_skipped": 1,
        "functions_skipped_runtime": 1,
        "functions_failed": 1,
        "hidden_statements": 3 + 2 + 2,
        "hidden_per_pattern": {"CHKSTK": 1, "MSVC_GS": 6},
        "functions_per_pattern": {"CHKSTK": 1, "MSVC_GS": 3},
    }
    markdown = render_scan_markdown(scan)
    assert markdown.startswith("# Boilerplate Hider scan: udfs.sys")
    assert "| MSVC_GS | 6 | 3 |" in markdown and "| CHKSTK | 1 | 1 |" in markdown
    link = "[UdfQuickGrowSession](binaryninja://?expr=0x14003e568) | [0x14003e568](binaryninja://?expr=0x14003e568)"
    assert "| %s | 3 | 1 | 0 |" % link not in markdown  # column order is CHKSTK, MSVC_GS
    assert "| %s | 3 | 0 | 3 |" % link in markdown
    assert "Functions scanned: 6 (analysed: 4, skipped: 1, failed: 1) - with hidden statements: 3" in markdown
    assert "## Skipped" in markdown
    assert "- [\\_\\_GSHandlerCheckCommon](binaryninja://?expr=0x14001c034): this function is itself" in markdown
    assert "- note \\| one" in markdown
    assert "## Not analysed" in markdown and "no HLIL available" in markdown
    short = render_scan_markdown(scan, "T", max_rows=1)
    assert "2 more function(s) not listed." in short and "- 0 more" not in short
    truncated = ScanReport("x", (), (), True)
    text = render_scan_markdown(truncated)
    assert "stopped early" in text and "none enabled" in text


def test_scan_json_round_trip():
    scan = sample_scan()
    text = scan_to_json(scan)
    data = json.loads(text)
    assert data["format"] == FORMAT_NAME and data["version"] == FORMAT_VERSION
    assert data["totals"] == scan.totals()
    assert scan_from_json(text) == scan
    assert scan_from_json(text.encode("utf-8")) == scan
    assert scan_to_json(scan_from_json(text)) == text
    assert text.isascii()


def test_scan_json_without_optional_keys():
    minimal = {"format": FORMAT_NAME, "version": 1, "binary": "b", "patterns": [], "functions": []}
    assert scan_from_json(json.dumps(minimal)) == ScanReport("b", (), ())


def _mutate(data, path, value):
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


@pytest.mark.parametrize(
    "path, value",
    [
        (("format",), "other"),
        (("version",), 3),
        (("version",), True),
        (("binary",), 5),
        (("patterns",), "MSVC_GS"),
        (("patterns",), [1]),
        (("truncated",), "no"),
        (("notes",), [1]),
        (("notes",), "x"),
        (("totals",), {"functions": 99}),
        (("totals",), []),
        (("functions",), {}),
        (("functions", 0, "name"), None),
        (("functions", 0, "address"), -5),
        (("functions", 0, "statements"), "3"),
        (("functions", 0, "items"), {}),
        (("functions", 0, "extra"), 1),
        (("functions", 0, "items", 0, "hidden"), "yes"),
        (("functions", 0, "items", 0, "depth"), -1),
        (("functions", 0, "items", 0, "text"), None),
        (("functions", 0, "items", 0, "pattern"), 7),
        (("functions", 0, "items", 0, "index"), KeyError),
        (("functions", 0, "skipped"), 3),
        (("extra",), 1),
    ],
)
def test_scan_json_rejects_invalid_documents(path, value):
    data = json.loads(scan_to_json(sample_scan()))
    if path[0] == "totals" or path == ("extra",):
        _mutate(data, path, value)
    else:
        data.pop("totals")
        _mutate(data, path, value)
    with pytest.raises(ParseError):
        scan_from_json(json.dumps(data))


@pytest.mark.parametrize("raw", [b"", b"[]", b"{", b"null", b"\xff\xfe", b'{"format": NaN}', "[" * 100 + "]" * 100])
def test_scan_json_rejects_garbage(raw):
    with pytest.raises(ParseError):
        scan_from_json(raw)


def test_scan_json_size_limit():
    with pytest.raises(ParseError):
        scan_from_json(scan_to_json(sample_scan()), max_bytes=100)


def test_model_validation():
    with pytest.raises(ParseError):
        ReportItem(-1, None, 0, "P", "r", "t")
    with pytest.raises(ParseError):
        ReportItem(0, None, 0, "P", "r", "t", hidden=1)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        FunctionReport("f", None, 0, [ReportItem(0, None, 0, "P", "r", "t")])  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        FunctionReport("f", None, 0, ("x",))  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        ScanReport("b", ["P"], ())  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        ScanReport("b", (), [])  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        ScanReport("b", (), (), "no")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        ScanReport("b", (), (), False, ["n"])  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        ScanReport("b", (5,), ())  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# reasons, hints, skips, links and version 1 documents
# --------------------------------------------------------------------------
from boilerplate_hider.core.report import NOTHING_FOUND_HINT, address_link, explain_skip  # noqa: E402


def test_kept_items_say_why():
    report, _s, _a = report_for(vectors.UDF_IS_8DOT3_NAME, "UdfIs8dot3Name")
    reasons = {item.index: item.reason for item in report.kept_items}
    assert reasons == {0: "declares a variable that visible code uses", 1: "its value is read by visible code"}
    assert all(item.reason == "" for item in report.hidden_items)
    markdown = render_function_markdown(report)
    assert "| Address | Pattern | Role | Statement | Why kept |" in markdown
    assert "| its value is read by visible code |" in markdown
    dispatch, _s, _a = report_for(next(v for v in vectors.ALL_VECTORS if v.name == "cfg dispatch"), "f")
    assert "it performs the program's real indirect call" in render_function_markdown(dispatch)
    bare = FunctionReport("f", 1, 3, (ReportItem(0, None, 0, "CFG", "dispatch call", "x()", hidden=False),))
    assert "| - | CFG | dispatch call | `x()` | - |" in render_function_markdown(bare)


def test_folded_checks_and_hints_are_reported():
    stripped = next(v for v in vectors.ALL_VECTORS if v.name == "gcc x86-64 static stripped")
    report, _s, _a = report_for(stripped, "sub_4018f0")
    assert report.folded == 1 and len(report.notes) == 1
    markdown = render_function_markdown(report)
    assert "1 canary check is folded" in markdown
    assert "## Hints" in markdown and "sub_41b740 is called where __stack_chk_fail is expected" in markdown
    two = FunctionReport("f", None, 3, (), folded=2)
    assert "2 canary checks are folded" in render_function_markdown(two)
    scan = ScanReport("b", ("GCC_STACK_PROTECTOR",), (report,), total=7)
    text = render_scan_markdown(scan)
    assert "## Hints" in text and r"- [sub\_4018f0](binaryninja://?expr=0x140001000): sub_41b740" in text
    assert "more" not in render_scan_markdown(scan, max_rows=5)
    assert "- 1 more" in render_scan_markdown(ScanReport("b", (), (report, report)), max_rows=1)
    round_trip = scan_from_json(scan_to_json(scan))
    assert round_trip == scan and round_trip.total == 7 and round_trip.functions[0].notes == report.notes


def test_nothing_found_explains_the_usual_causes():
    nothing, _s, _a = report_for(vectors.WPP_SF_D, "WPP_SF_D")
    markdown = render_function_markdown(nothing)
    assert "No boilerplate recognised." in markdown and NOTHING_FOUND_HINT in markdown
    none_enabled = FunctionReport("f", None, 2, (), patterns=())
    assert "Patterns:" not in render_function_markdown(none_enabled)
    scan = ScanReport("b", (), (nothing,))
    text = render_scan_markdown(scan)
    assert "none enabled (see Settings > Boilerplate Hider)" in text and NOTHING_FOUND_HINT in text
    assert NOTHING_FOUND_HINT not in render_scan_markdown(ScanReport("b", (), (nothing,), True)), "a cancelled scan says so instead"


def test_skip_reasons_are_explained():
    assert explain_skip("runtime routine").startswith("this function is itself a compiler runtime routine")
    assert explain_skip("too many statements") == (
        "it has too many HLIL statements; raise the limit with the setting boilerplateHider.maxStatements "
        "(Settings > Boilerplate Hider)"
    )
    assert explain_skip("more than 20000 statements").startswith("it has more than 20000 HLIL statements;")
    assert explain_skip("more than x").startswith("it has too many HLIL statements")
    assert explain_skip("something else") == "something else"
    big = FunctionReport("big", 0x401000, 30000, (), skipped="more than 20000 statements")
    assert "Not analysed: it has more than 20000 HLIL statements; raise the limit" in render_function_markdown(big)
    many = ScanReport("b", (), tuple(FunctionReport("f%d" % n, n, 1, (), skipped="runtime routine") for n in range(3)))
    assert "- 2 more" in render_scan_markdown(many, max_rows=1)
    broken = ScanReport("b", (), tuple(FunctionReport("g%d" % n, None, 0, (), error="boom") for n in range(3)))
    assert "- 2 more" in render_scan_markdown(broken, max_rows=1) and "- `g0` -: boom" in render_scan_markdown(broken)


def test_links():
    assert address_link(None) == "-"
    assert address_link(0x401000) == "[0x401000](binaryninja://?expr=0x401000)"
    from boilerplate_hider.core.report import _function_cell, _link_text

    assert _function_cell("a|b", None) == r"`a\|b`"
    assert _function_cell("", 0x10) == "[0x10](binaryninja://?expr=0x10)"
    assert _link_text("x_[y]*" + "z" * 100).startswith(r"x\_\[y\]\*") and _link_text("q" * 100).endswith("...")


def test_version_1_documents_still_load():
    scan = sample_scan()
    data = json.loads(scan_to_json(scan))
    data["version"] = 1
    for key in ("functions_analysed", "functions_skipped_runtime"):
        data["totals"].pop(key)
    for function in data["functions"]:
        function.pop("patterns", None)
    loaded = scan_from_json(json.dumps(data))
    assert [function.name for function in loaded.functions] == [function.name for function in scan.functions]
    assert loaded.functions[0].patterns == scan.patterns, "functions inherit the scan's patterns"
    data["totals"]["functions_analysed"] = 4
    with pytest.raises(ParseError):
        scan_from_json(json.dumps(data))


def test_function_patterns_are_written_only_when_they_differ():
    report, _s, _a = report_for(vectors.UDF_QUICK_GROW_SESSION, "q")
    scan = ScanReport("b", report.patterns, (report,))
    assert "patterns" not in json.loads(scan_to_json(scan))["functions"][0]
    other = ScanReport("b", ("CFG",), (report,))
    assert json.loads(scan_to_json(other))["functions"][0]["patterns"] == list(report.patterns)
    assert scan_from_json(scan_to_json(other)) == other
    assert report.to_dict(include_patterns=False).get("patterns") is None


@pytest.mark.parametrize(
    "kwargs",
    [dict(patterns=["P"]), dict(patterns=(5,)), dict(notes=("x" * 70000,)), dict(folded=-1), dict(patterns=("P",) * 1025)],
)
def test_function_report_validates_new_fields(kwargs):
    with pytest.raises(ParseError):
        FunctionReport("f", None, 0, (), **kwargs)


def test_report_item_reason_round_trip_and_validation():
    item = ReportItem(1, 0x10, 0, "CFG", "dispatch call", "x()", False, "why")
    assert ReportItem.from_dict(item.to_dict()) == item
    assert "reason" not in ReportItem(1, 0x10, 0, "CFG", "r", "x()").to_dict()
    with pytest.raises(ParseError):
        ReportItem(1, 0x10, 0, "CFG", "r", "x()", True, "r" * 300)
    with pytest.raises(ParseError):
        ScanReport("b", (), (), total=-2)
