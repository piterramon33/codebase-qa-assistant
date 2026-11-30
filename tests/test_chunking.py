from __future__ import annotations

from codeqa.chunking import ChunkOptions, chunk_file, skip_reason, split_lines

from conftest import STORE_PY


def by_symbol(chunks):
    return {(chunk.kind, chunk.symbol): chunk for chunk in chunks}


def assert_exact_cover(data: bytes, chunks) -> None:
    """Every chunk's text is exactly its lines, and no non-blank line is lost or duplicated."""
    lines = split_lines(data)
    owners = [0] * len(lines)
    for chunk in chunks:
        assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
        for row in range(chunk.start_line - 1, chunk.end_line):
            owners[row] += 1
    for row, line in enumerate(lines):
        assert owners[row] == (1 if line.strip() else owners[row]), f"line {row + 1}: {line!r}"
        assert owners[row] <= 1


def test_python_splits_by_function_and_class():
    data = STORE_PY.encode()
    chunks = chunk_file("app/store.py", data)
    found = by_symbol(chunks)
    assert set(found) == {
        ("module", ""),
        ("class", "Inventory"),
        ("method", "Inventory.__init__"),
        ("method", "Inventory.add_item"),
        ("method", "Inventory.save"),
        ("function", "load_inventory"),
    }
    add_item = found[("method", "Inventory.add_item")]
    assert (add_item.start_line, add_item.end_line) == (14, 16)
    assert add_item.text.startswith("    def add_item(self, name, count=1):")
    assert "import json" in found[("module", "")].text
    assert found[("class", "Inventory")].text.startswith("class Inventory:")
    assert "def __init__" not in found[("class", "Inventory")].text
    assert_exact_cover(data, chunks)


def test_decorators_and_leading_comments_stay_with_the_function():
    data = b"import functools\n\n# Cached lookup.\n@functools.cache\ndef lookup(key):\n    return key\n"
    lookup = by_symbol(chunk_file("m.py", data))[("function", "lookup")]
    assert (lookup.start_line, lookup.end_line) == (3, 6)
    assert_exact_cover(data, chunk_file("m.py", data))


def test_crlf_files_keep_git_line_numbers():
    data = STORE_PY.replace("\n", "\r\n").encode()
    chunks = chunk_file("app/store.py", data)
    add_item = by_symbol(chunks)[("method", "Inventory.add_item")]
    assert (add_item.start_line, add_item.end_line) == (14, 16)
    assert "\r" not in add_item.text


def test_oversized_function_is_windowed_with_honest_ranges():
    body = "".join(f"    total += {i}\n" for i in range(300))
    data = f"def big():\n    total = 0\n{body}    return total\n\n\ndef small():\n    return 1\n".encode()
    chunks = chunk_file("big.py", data)
    parts = [chunk for chunk in chunks if chunk.symbol == "big"]
    assert len(parts) > 3
    assert [chunk.part for chunk in parts] == list(range(len(parts)))
    assert parts[0].start_line == 1 and parts[-1].end_line == 303
    assert all(chunk.end_line - chunk.start_line + 1 <= 80 for chunk in parts)
    for earlier, later in zip(parts, parts[1:]):
        assert later.start_line <= earlier.end_line + 1  # no gap between windows
    lines = split_lines(data)
    for chunk in chunks:
        assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
    assert by_symbol(chunks)[("function", "small")].start_line == 306


def test_javascript_functions_classes_and_arrow_constants():
    data = (
        b"import fs from 'fs';\n\n"
        b"export function readConfig(path) {\n  return fs.readFileSync(path);\n}\n\n"
        b"const parseLine = (line) => {\n  return line.split('=');\n};\n\n"
        b"export class Loader {\n  constructor(path) {\n    this.path = path;\n  }\n\n"
        b"  load() {\n    return readConfig(this.path);\n  }\n}\n"
    )
    found = by_symbol(chunk_file("src/config.js", data))
    assert ("function", "readConfig") in found
    assert ("function", "parseLine") in found
    assert ("method", "Loader.load") in found
    assert ("method", "Loader.constructor") in found
    assert found[("function", "readConfig")].text.startswith("export function readConfig")
    assert_exact_cover(data, chunk_file("src/config.js", data))


def test_other_languages_name_their_definitions():
    go = b"package main\n\ntype Server struct {\n\tport int\n}\n\nfunc (s *Server) Run() error {\n\treturn nil\n}\n\nfunc main() {\n}\n"
    assert {("class", "Server"), ("function", "Server.Run"), ("function", "main")} <= set(by_symbol(chunk_file("main.go", go)))
    rust = b"struct Point {\n    x: i32,\n}\n\nimpl Point {\n    fn norm(&self) -> i32 {\n        self.x\n    }\n}\n"
    assert {("class", "Point"), ("method", "Point.norm")} <= set(by_symbol(chunk_file("p.rs", rust)))
    java = b"class Greeter {\n    private String name;\n\n    String greet() {\n        return name;\n    }\n}\n"
    assert {("class", "Greeter"), ("method", "Greeter.greet")} <= set(by_symbol(chunk_file("Greeter.java", java)))
    ts = b"export interface User {\n  id: number;\n}\n\nexport const toUser = (id: number): User => ({ id });\n"
    assert {("class", "User"), ("function", "toUser")} <= set(by_symbol(chunk_file("user.ts", ts)))


def test_fixed_strategy_is_plain_line_windows():
    data = "".join(f"line {i}\n" for i in range(100)).encode()
    chunks = chunk_file("notes.py", data, strategy="fixed", options=ChunkOptions(fixed_lines=40, fixed_overlap=8))
    assert [(chunk.start_line, chunk.end_line) for chunk in chunks] == [(1, 40), (33, 72), (65, 100)]
    assert all(chunk.kind == "window" and chunk.symbol == "" for chunk in chunks)


def test_markdown_splits_on_headings_but_not_inside_code_fences():
    data = b"# Title\n\nIntro.\n\n## Install\n\n```\n# not a heading\npip install x\n```\n\n## Use\n\nRun it.\n"
    chunks = chunk_file("README.md", data)
    assert [(chunk.symbol, chunk.start_line) for chunk in chunks] == [("Title", 1), ("Install", 5), ("Use", 12)]


def test_unsupported_language_falls_back_to_line_windows():
    chunks = chunk_file("query.sql", b"SELECT 1;\nSELECT 2;\n")
    assert [(chunk.kind, chunk.start_line, chunk.end_line) for chunk in chunks] == [("text", 1, 2)]


def test_skip_reasons():
    assert skip_reason("app.min.js", b"x") == "lock or build output"
    assert skip_reason("uv.lock", b"x") == "lock or build output"
    assert skip_reason("logo.png", b"x") == "unsupported file type"
    assert skip_reason("data.py", b"a\0b") == "binary"
    assert "minified" in skip_reason("bundle.js", b"var a=1;" * 2000)
    assert skip_reason("api.py", b"# Code generated by protoc. DO NOT EDIT.\nx = 1\n") == "generated"
    assert skip_reason("app/store.py", STORE_PY.encode()) is None
