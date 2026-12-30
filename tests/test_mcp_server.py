"""The MCP server: the operations behind the tools, then the tools over the protocol."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from codeqa.mcp_server import Workspace, WorkspaceError, build_server


def workspace(repo, **options) -> Workspace:
    options.setdefault("embedder", "hash")  # the offline stand-in: no model download
    return Workspace(repo.root, **options)


# --- the operations ---


def test_search_returns_labelled_code(repo):
    text = workspace(repo).search("add_item")
    assert "matching chunks" in text.splitlines()[0]
    assert "app/store.py:" in text
    assert "def add_item" in text


def test_search_says_when_nothing_matches(repo):
    text = workspace(repo, embedder="none").search("zzzqqqxxx")  # without embeddings nothing is "nearest"
    assert text.startswith("No code in shop matched")


@pytest.mark.parametrize("bad", ["", "   ", "x" * 3000])
def test_search_rejects_empty_and_oversized_input(repo, bad):
    with pytest.raises(WorkspaceError):
        workspace(repo).search(bad)


def test_search_clamps_k(repo):
    ws = workspace(repo)
    assert ws.search("inventory", k=-5, neighbours=False).startswith("1 matching chunks")
    assert "matching chunks" in ws.search("inventory", k=10_000, neighbours=False)  # capped, not an error


def test_definition_returns_the_whole_method_and_its_callers(repo):
    text = workspace(repo).definition("Inventory.add_item")
    assert "raise ValueError" in text  # the version after the third commit
    assert "calls Inventory.add_item" in text
    assert "app/cli.py" in text  # restock() calls it


def test_definition_suggests_a_close_name(repo):
    text = workspace(repo).definition("add_itme")
    assert text.startswith("No definition named")
    assert "add_item" in text


def test_changes_lists_commits_and_hunks(repo):
    text = workspace(repo).changes("what changed in add_item")
    assert "Reject negative counts in add_item" in text
    assert "app/store.py" in text


def test_changes_need_a_git_repository(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="git"):
        Workspace(plain, embedder="hash").changes("what changed")


def test_index_is_refreshed_when_files_change(repo):
    ws = workspace(repo, refresh_seconds=1e-9)
    ws.search("add_item")
    repo.write("app/extra.py", "def brand_new_helper():\n    return 1\n")  # not committed
    assert "def brand_new_helper" in ws.search("brand_new_helper")


def test_without_refresh_only_reindex_updates(repo):
    ws = workspace(repo, refresh_seconds=0)
    with pytest.raises(WorkspaceError, match="no index yet"):
        ws.search("add_item")
    assert ws.reindex().startswith("Full index")
    assert "app/store.py:" in ws.search("add_item")
    repo.write("app/extra.py", "def brand_new_helper():\n    return 1\n")
    assert "def brand_new_helper" not in ws.search("brand_new_helper")  # still the old index
    ws.reindex()
    assert "def brand_new_helper" in ws.search("brand_new_helper")


def test_status_before_and_after_indexing(repo):
    ws = workspace(repo)
    assert ws.status().startswith("No index yet")
    ws.search("add_item")
    status = ws.status()
    assert "(index is current)" in status
    assert "chunks" in status


def test_full_reindex_rebuilds(repo):
    ws = workspace(repo)
    ws.search("add_item")
    assert ws.reindex(full=True).startswith("Full index")


def test_two_servers_can_share_one_index(repo):
    """Each call closes the index, so a second server on the same repository is not locked out."""
    first, second = workspace(repo), workspace(repo)
    assert "app/store.py:" in first.search("add_item")
    assert "app/store.py:" in second.search("add_item")
    assert "app/store.py:" in first.search("add_item")


def test_tools_work_from_worker_threads(repo):
    """The SDK runs plain functions in worker threads, and SQLite handles belong to one thread."""
    ws = workspace(repo)
    ws.search("add_item")
    queries = ["add_item", "load_inventory", "low_stock_report", "restock"]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(ws.search, queries))
    assert all("app/" in text for text in results)


# --- over the protocol (needs the mcp extra) ---

try:
    from mcp import Client, StdioServerParameters
except ImportError:  # the operations above do not need it, only the protocol tests below
    Client = StdioServerParameters = None

needs_mcp = pytest.mark.skipif(Client is None, reason="the mcp extra is not installed")


def run(coro):
    return asyncio.run(coro)


@needs_mcp
def test_tools_are_listed_with_read_only_hints(repo):
    async def main():
        async with Client(build_server(workspace(repo))) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool for tool in run(main())}
    assert set(tools) == {"search_code", "find_definition", "what_changed", "index_status", "reindex"}
    assert tools["search_code"].annotations.read_only_hint is True
    assert tools["reindex"].annotations.read_only_hint is False
    assert "query" in tools["search_code"].input_schema["properties"]


@needs_mcp
def test_a_tool_call_returns_text_evidence(repo):
    async def main():
        async with Client(build_server(workspace(repo))) as client:
            return await client.call_tool("search_code", {"query": "add_item", "k": 3})

    result = run(main())
    assert not result.is_error
    assert "app/store.py:" in result.content[0].text


@needs_mcp
def test_a_user_error_reaches_the_model_as_an_error_result(repo):
    async def main():
        async with Client(build_server(workspace(repo))) as client:
            return await client.call_tool("search_code", {"query": "   "})

    result = run(main())
    assert result.is_error
    assert "query must be a non-empty string" in result.content[0].text


@needs_mcp
def test_starting_the_server_does_not_load_the_vector_libraries(repo):
    """They take long to import, and a client gives up on a server that is slow to start."""
    code = (
        "import sys\n"
        "import codeqa.cli\n"
        "from codeqa.mcp_server import Workspace, build_server\n"
        f"build_server(Workspace({str(repo.root)!r}, embedder='hash'))\n"
        "print([m for m in ('qdrant_client', 'fastembed', 'onnxruntime', 'grpc') if m in sys.modules])\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


@needs_mcp
def test_stdio_server_speaks_the_protocol(repo, tmp_path):
    """A real subprocess: anything it printed to stdout besides protocol messages would break this."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "codeqa.cli", "serve", "--repo", str(repo.root), "--embedder", "hash"],
        env={"CODEQA_HOME": str(tmp_path / "server-home"), "PYTHONIOENCODING": "utf-8"},
    )

    async def main():
        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            found = await client.call_tool("find_definition", {"symbol": "load_inventory"})
            return tools, found

    tools, found = run(main())
    assert len(tools) == 5
    assert not found.is_error
    assert "def load_inventory" in found.content[0].text
