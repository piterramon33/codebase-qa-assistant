from __future__ import annotations

from codeqa.bm25 import BM25, split_identifier, tokenize
from codeqa.indexer import CodeIndex
from codeqa.retrieval import Retriever


def test_tokenizer_keeps_identifiers_whole_and_split():
    assert split_identifier("parseHTTPResponse_v2") == ["parse", "http", "response", "v", "2"]
    tokens = tokenize("def load_inventory(path): return InventoryStore(path)")
    assert {"load_inventory", "load", "inventory", "inventorystor", "stor", "path"} <= set(tokens)
    # Endings are folded the same way for code and for questions.
    assert tokenize("reported reporting reports saved saves classes embedding") == [
        "report", "report", "report", "sav", "sav", "class", "embed",
    ]  # fmt: skip


def test_bm25_prefers_the_document_with_the_rare_term():
    index = BM25([("a", tokenize("save the items to disk")), ("b", tokenize("save save save")), ("c", tokenize("load items"))])
    assert index.search(tokenize("disk"))[0][0] == "a"
    assert [doc for doc, _ in index.search(tokenize("load"))] == ["c"]
    assert set(index.containing("save")) == {"a", "b"}


def test_exact_symbol_name_wins(index):
    hits = Retriever(index).search("what does add_item do?")
    assert hits[0].chunk.symbol == "Inventory.add_item"
    assert hits[0].sources["symbol"] == 1
    assert hits[0].commit.subject == "Reject negative counts in add_item"


def test_natural_language_question_finds_the_function(index):
    hits = Retriever(index).search("where are items with a low count reported?", k=3)
    assert hits[0].chunk.symbol == "low_stock_report"
    assert hits[0].chunk.ref == "app/report.py:1-3"


def test_implementation_outranks_its_tests_unless_the_question_is_about_tests(repo, tmp_path):
    repo.write(
        "tests/test_report.py",
        "from app.report import low_stock_report\n\n\n"
        "def test_low_stock_report_lists_items_with_a_low_count():\n"
        "    # items with a low count are reported, low stock report, low count items\n"
        "    assert low_stock_report is not None\n",
    )
    repo.commit("Test the low stock report")
    with CodeIndex(repo.root, embedder=None, index_dir=tmp_path / "idx") as index:
        index.update()
        retriever = Retriever(index)
        assert retriever.search("where are items with a low count reported?")[0].chunk.path == "app/report.py"
        hits = retriever.search("which test covers items with a low count being reported?")
        assert hits[0].chunk.path == "tests/test_report.py"


def test_a_bare_class_line_does_not_outrank_code_unless_the_class_is_named(repo, tmp_path):
    repo.write("app/pricing.py", "class Pricing:\n    def total_price(self, amount):\n        return amount * 2\n")
    repo.commit("Add pricing")
    with CodeIndex(repo.root, embedder=None, index_dir=tmp_path / "idx") as index:
        index.update()
        retriever = Retriever(index)
        assert retriever.search("how is pricing computed?")[0].chunk.symbol == "Pricing.total_price"
        top = retriever.search("where is `Pricing` defined?")[0].chunk
        assert (top.kind, top.symbol, top.ref) == ("class", "Pricing", "app/pricing.py:1-1")


def test_file_name_in_the_question_pulls_that_file(index):
    hits = Retriever(index).search("what is in cli.py?", k=3)
    assert {hit.chunk.path for hit in hits[:2]} == {"app/cli.py"}


def test_keyword_only_search_works_without_an_embedder(repo, tmp_path):
    with CodeIndex(repo.root, embedder=None, index_dir=tmp_path / "idx") as index:
        index.update()
        hits = Retriever(index).search("load_inventory")
        assert hits[0].chunk.symbol == "load_inventory"
        assert "dense" not in hits[0].sources


def test_neighbours_add_the_files_imports_and_callers(index):
    retriever = Retriever(index)
    hits = retriever.search("load_inventory", k=1)
    neighbours = retriever.neighbours(hits)
    relations = {hit.relation: hit.chunk for hit in neighbours}
    imports = relations["imports of app/store.py"]
    assert imports.kind == "module" and "import json" in imports.text
    caller = relations["calls load_inventory (name match)"]
    assert (caller.path, caller.symbol) == ("app/cli.py", "restock")
    assert all(hit.chunk.id != hits[0].chunk.id for hit in neighbours)


def test_callers_exclude_the_definition_itself(index):
    retriever = Retriever(index)
    definition = index.store.find_symbol("restock")[0]
    callers = retriever.callers_of(definition)
    assert [caller.symbol for caller in callers] == ["main"]
    assert retriever.callers_of(index.store.find_symbol("__init__")[0]) == []
