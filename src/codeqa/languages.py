"""Which files are parsed with tree-sitter, and which node types count as definitions."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

from tree_sitter import Language, Parser


@dataclass(frozen=True)
class LanguageSpec:
    name: str
    module: str  # grammar package
    functions: frozenset[str]
    classes: frozenset[str]
    wrappers: frozenset[str] = frozenset()  # nodes that wrap a definition (decorators, exports)
    leading: frozenset[str] = frozenset({"comment"})  # siblings attached to the definition below
    factory: str = "language"


_JS_FUNCTIONS = frozenset(
    {"function_declaration", "generator_function_declaration", "method_definition"}
)
_JS_CLASSES = frozenset({"class_declaration"})
_TS_CLASSES = _JS_CLASSES | {
    "abstract_class_declaration",
    "interface_declaration",
    "type_alias_declaration",
    "enum_declaration",
}

SPECS: dict[str, LanguageSpec] = {
    "python": LanguageSpec(
        "python",
        "tree_sitter_python",
        functions=frozenset({"function_definition"}),
        classes=frozenset({"class_definition"}),
        wrappers=frozenset({"decorated_definition"}),
    ),
    "javascript": LanguageSpec(
        "javascript",
        "tree_sitter_javascript",
        functions=_JS_FUNCTIONS,
        classes=_JS_CLASSES,
        wrappers=frozenset({"export_statement"}),
    ),
    "typescript": LanguageSpec(
        "typescript",
        "tree_sitter_typescript",
        functions=_JS_FUNCTIONS,
        classes=_TS_CLASSES,
        wrappers=frozenset({"export_statement"}),
        factory="language_typescript",
    ),
    "tsx": LanguageSpec(
        "tsx",
        "tree_sitter_typescript",
        functions=_JS_FUNCTIONS,
        classes=_TS_CLASSES,
        wrappers=frozenset({"export_statement"}),
        factory="language_tsx",
    ),
    "go": LanguageSpec(
        "go",
        "tree_sitter_go",
        functions=frozenset({"function_declaration", "method_declaration"}),
        classes=frozenset({"type_declaration"}),
    ),
    "java": LanguageSpec(
        "java",
        "tree_sitter_java",
        functions=frozenset({"method_declaration", "constructor_declaration"}),
        classes=frozenset(
            {
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "record_declaration",
            }
        ),
        leading=frozenset({"line_comment", "block_comment"}),
    ),
    "rust": LanguageSpec(
        "rust",
        "tree_sitter_rust",
        functions=frozenset({"function_item"}),
        classes=frozenset({"struct_item", "enum_item", "trait_item", "impl_item", "mod_item"}),
        leading=frozenset({"line_comment", "block_comment", "attribute_item"}),
    ),
}

# Extension -> language name. Languages without a spec are chunked by line windows.
EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".java": "java",
    ".rs": "rust",
    ".md": "markdown",
    ".markdown": "markdown",
    ".rst": "text",
    ".txt": "text",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".ini": "ini",
    ".cfg": "ini",
    ".sh": "shell",
    ".bash": "shell",
    ".ps1": "powershell",
    ".sql": "sql",
    ".html": "html",
    ".css": "css",
    ".scss": "css",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".kt": "kotlin",
    ".swift": "swift",
    ".scala": "scala",
    ".lua": "lua",
    ".r": "r",
    ".vue": "vue",
    ".svelte": "svelte",
}

FILENAMES: dict[str, str] = {
    "dockerfile": "docker",
    "makefile": "make",
    ".gitignore": "text",
    ".env.example": "text",
}


def language_for(path: str) -> str | None:
    """Language name for a repo-relative path, or None when the file is not indexed."""
    p = PurePosixPath(path)
    return FILENAMES.get(p.name.lower()) or EXTENSIONS.get(p.suffix.lower())


@lru_cache(maxsize=None)
def get_parser(language: str) -> Parser:
    spec = SPECS[language]
    grammar = getattr(importlib.import_module(spec.module), spec.factory)()
    return Parser(Language(grammar))
