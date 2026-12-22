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
    quick, _s, _a = report_for(vectors.GS_BASIC, "send_packet", 0x140002400)
    mixed, _s, _a = report_for(vectors.GS_NORETURN_WITH_PROBE, "raise_fatal", 0x140006210)
    kept, _s, _a = report_for(vectors.GS_COOKIE_REUSED, "check_short_name", 0x140003A60)
    runtime, _s, _a = report_for(vectors.GS_RUNTIME_ROUTINE, "__GSHandlerCheckCommon", 0x140005034)
    failed = FunctionReport("broken", 0x140009000, 0, (), error="HiderError: no HLIL available")
    clean = FunctionReport("clean", None, 12, ())
    return ScanReport("driver.sys", HiderEngine().enabled_names(), (quick, mixed, kept, runtime, failed, clean), False, ("note | one",))


def test_function_report_items():
    report, stmts, analysis = report_for(vectors.GS_BASIC, "send_packet", 0x140002400)
    assert report.name == "send_packet" and report.address == 0x140002400
    assert report.statements == len(stmts)
    assert [(item.index, item.pattern, item.role, item.hidden) for item in report.items] == [
        (0, "MSVC_GS", "declaration", True),
        (1, "MSVC_GS", "cookie setup", True),
        (18, "MSVC_GS", "cookie check", True),
    ]
    assert report.items[1].text == "int64_t rax_1 = __security_cookie ^ &var_88"
    assert report.items[1].address == 0x140002400 + 4
    assert report.hidden_count == 3 and report.counts() == {"MSVC_GS": 3}
    assert report.kept_items == ()


def test_function_report_kept_items_follow_hidden_ones():
    report, _stmts, _analysis = report_for(vectors.GS_COOKIE_REUSED)
    assert [(item.index, item.hidden) for item in report.items] == [(2, True), (20, True), (0, False), (1, False)]
    assert [item.index for item in report.kept_items] == [0, 1]


def test_function_report_rejects_unknown_indices():
    _report, stmts, analysis = report_for(vectors.GS_BASIC)
    with pytest.raises(ParseError):
        function_report("f", None, stmts[:5], analysis)


def test_markdown_for_one_function():
    report, _stmts, _analysis = report_for(vectors.GS_BASIC, "send_packet", 0x140002400)
    markdown = render_function_markdown(report)
    assert markdown.startswith("# Boilerplate Hider: send\\_packet\n"), "the name is escaped in the heading"
    assert "3 of 20 statements hidden (MSVC_GS: 3)." in markdown
    assert (
        "| [0x140002404](binaryninja://?expr=0x140002404) | MSVC_GS | cookie setup | `int64_t rax_1 = __security_cookie ^ &var_88` |"
        in markdown
    )
    assert "Function `send_packet` at [0x140002400](binaryninja://?expr=0x140002400)." in markdown
    assert "Patterns: MSVC_GS, GCC_STACK_PROTECTOR, CFG, CHKSTK." in markdown
    assert "## Recognised but kept visible" not in markdown
    kept, _s, _a = report_for(vectors.GS_COOKIE_REUSED, "check_short_name")
    assert "## Recognised but kept visible" in render_function_markdown(kept, "Title")
    nothing, _s, _a = report_for(vectors.PLAIN_FORWARDER, "forward_message")
    assert "No boilerplate recognised." in render_function_markdown(nothing)
    skipped, _s, _a = report_for(vectors.GS_RUNTIME_ROUTINE, "__GSHandlerCheckCommon")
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
    report, stmts, analysis = report_for(vectors.GS_BASIC)
    listing = render_listing(stmts, analysis.hidden, "Boilerplate Hider: 3 hidden\nsecond line")
    lines = listing.splitlines()
    assert lines[0] == "// Boilerplate Hider: 3 hidden" and lines[1] == "// second line"
    assert "__security_cookie" not in listing and "__security_check_cookie" not in listing
    assert "    wait_for_reply(arg1, 0x3e8, &header)" in lines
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
    assert markdown.startswith("# Boilerplate Hider scan: driver.sys")
    assert "| MSVC_GS | 6 | 3 |" in markdown and "| CHKSTK | 1 | 1 |" in markdown
    link = "[send\\_packet](binaryninja://?expr=0x140002400) | [0x140002400](binaryninja://?expr=0x140002400)"
    assert "| %s | 3 | 1 | 0 |" % link not in markdown  # column order is CHKSTK, MSVC_GS
    assert "| %s | 3 | 0 | 3 |" % link in markdown
    assert "Functions scanned: 6 (analysed: 4, skipped: 1, failed: 1) - with hidden statements: 3" in markdown
    assert "## Skipped" in markdown
    assert "- [\\_\\_GSHandlerCheckCommon](binaryninja://?expr=0x140005034): this function is itself" in markdown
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
    report, _s, _a = report_for(vectors.GS_COOKIE_REUSED, "check_short_name")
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
    nothing, _s, _a = report_for(vectors.PLAIN_FORWARDER, "forward_message")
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
        "it has too many HLIL statements; raise the limit with the setting boilerplate_hider.maxStatements "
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
    report, _s, _a = report_for(vectors.GS_BASIC, "q")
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


def _outside_code_spans(text):
    """``text`` without its inline code spans (their content is shown literally)."""
    import re

    return re.sub(r"`[^`\n]*`", "", text)


def test_names_and_errors_from_the_binary_cannot_inject_markdown():
    name = "[x](https://evil.example) <b>y</b>"
    error = "HiderError: no HLIL is available for [x](https://evil.example) <b>y</b>"
    failed = FunctionReport(name, 0x401000, 0, (), error=error)
    markdown = render_function_markdown(failed, "Boilerplate Hider: a.exe / [x](https://evil.example)")
    for text in (markdown, render_function_markdown(failed)):
        outside = _outside_code_spans(text)
        assert "[x](" not in outside and "<b>" not in outside, text
        assert r"\[x\]" in text
    assert markdown.startswith("# Boilerplate Hider: a.exe / \\[x\\](https://evil.example)\n")
    assert r"Not analysed: HiderError: no HLIL is available for \[x\](https://evil.example) \<b\>y\</b\>" in markdown
    scan = ScanReport("[x](https://evil.example).exe", (), (failed, FunctionReport(name, None, 0, (), error=error)))
    for text in (render_scan_markdown(scan), render_scan_markdown(scan, "Boilerplate Hider scan: <b>a.exe</b>")):
        outside = _outside_code_spans(text)
        assert "[x](" not in outside and "<b>" not in outside, text
        assert r"\[x\]" in text
    assert "## Not analysed" in render_scan_markdown(scan)


def test_too_complex_functions_are_explained():
    from boilerplate_hider.core.engine import SKIP_TOO_COMPLEX

    assert explain_skip(SKIP_TOO_COMPLEX) == "it is too complex to analyse within the plugin's work limit, so nothing is hidden"
    report = FunctionReport("f", 0x401000, 9, (), skipped=SKIP_TOO_COMPLEX)
    assert "Not analysed: it is too complex to analyse" in render_function_markdown(report)


def test_notes_naming_binary_symbols_cannot_inject_links_or_html():
    from boilerplate_hider.core.report import ScanReport

    name = "[click](http://evil.example/x)<b>bold</b>`x`|!__chkstk"
    stmts = statements([(0, "HLIL_CALL", "%s(0x1000)" % name, [name]), (0, "HLIL_RET", "return 0")])
    analysis = HiderEngine().analyze_detailed(stmts, "f", distrusted=[name])
    report = function_report("f", 0x401000, stmts, analysis)
    assert report.notes and name in report.notes[0], "the stored note keeps the raw name"
    for markdown in (
        render_function_markdown(report),
        render_scan_markdown(ScanReport("a.bin", HiderEngine().enabled_names(), (report,), False, report.notes)),
    ):
        assert "[click](http" not in markdown and "<b>" not in markdown and "`x`" not in markdown
        assert r"\[click\](http://evil.example/x)\<b\>bold\</b\>\`x\`\|!__chkstk is a routine" in markdown


def test_function_report_keeps_the_whole_statement_text():
    from boilerplate_hider.core.engine import Analysis
    from boilerplate_hider.core.models import MAX_STATEMENT_TEXT, MatchResult

    text = "__chkstk(" + "a" * 100_000 + ")"
    stmts = [Statement(0, text, "HLIL_CALL", ["__chkstk"], 0), Statement(1, "return 0", "HLIL_RET", [], 0)]
    analysis = Analysis(2, frozenset({0}), (MatchResult([0], "CHKSTK", "probe call", True),), ("CHKSTK",))
    report = function_report("f", 0x1000, stmts, analysis)
    assert report.items[0].text == text, "the export does not change the statement"
    scan = ScanReport("a.bin", ("CHKSTK",), (report,), False)
    assert scan_from_json(scan_to_json(scan)).functions[0].items[0].text == text
    longest = "x" * MAX_STATEMENT_TEXT
    assert ReportItem(0, None, 0, "CHKSTK", "probe call", longest).text == longest
    with pytest.raises(ParseError):
        ReportItem(0, None, 0, "CHKSTK", "probe call", longest + "x")
