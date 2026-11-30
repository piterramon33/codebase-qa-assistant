from __future__ import annotations

import pytest

from codeqa.indexer import CodeIndex

from conftest import CountingEmbedder


def snapshot(index: CodeIndex) -> set[tuple]:
    """Everything a query can observe: chunk ids with the commit attached to their file."""
    store = index.store
    chunks = store.get_chunks(sorted(store.chunk_ids()))
    return {(cid, chunk.path, chunk.symbol, store.commit_for(chunk.path).sha) for cid, chunk in chunks.items()}


def fresh_snapshot(repo, tmp_path, name: str) -> set[tuple]:
    with CodeIndex(repo.root, embedder=CountingEmbedder(), index_dir=tmp_path / name) as fresh:
        report = fresh.update()
        assert report.mode == "full"
        assert fresh.vectors.count() == report.total_chunks
        return snapshot(fresh)


def test_full_index_records_symbols_and_last_commit(index, repo):
    store = index.store
    assert store.stats()["files"] == 4
    assert [chunk.symbol for chunk in store.find_symbol("add_item")] == ["Inventory.add_item"]
    assert store.commit_for("app/store.py").subject == "Reject negative counts in add_item"
    assert store.commit_for("app/report.py").subject == "Add low stock report"
    assert store.commit_for("app/cli.py").subject == "Initial inventory store and CLI"
    assert index.vectors.count() == store.stats()["chunks"]
    assert store.get_meta("indexed_sha") == repo.git("rev-parse", "HEAD").strip()


def test_second_run_is_a_noop(index, embedder):
    embedded = embedder.embedded
    report = index.update()
    assert report.mode == "up-to-date"
    assert report.files_checked == 0
    assert embedder.embedded == embedded


def test_incremental_update_touches_only_changed_files_and_matches_a_full_index(index, repo, embedder, tmp_path):
    embedded_before = embedder.embedded
    # Modify one function, rename a file, delete a file, add a file.
    store_py = (repo.root / "app/store.py").read_text(encoding="utf-8")
    repo.write("app/store.py", store_py.replace("def save(self):", "def save(self, indent=None):"))
    repo.git("mv", "app/report.py", "app/summary.py")
    (repo.root / "README.md").unlink()
    repo.write("app/pricing.py", "def price_with_tax(amount, rate=0.2):\n    return amount * (1 + rate)\n")
    repo.commit("Rework save, rename report, add pricing")

    report = index.update()
    assert report.mode == "incremental"
    assert report.files_checked == 5  # store.py, report.py, summary.py, README.md, pricing.py
    assert report.files_indexed == 3
    assert report.files_removed == 2
    # Only the rewritten method, the renamed file's chunk and the new file are embedded.
    assert embedder.embedded - embedded_before == 3
    assert index.vectors.count() == report.total_chunks
    assert index.store.find_symbol("low_stock_report")[0].path == "app/summary.py"
    assert not index.store.chunks_for_file("README.md")
    assert index.store.commit_for("app/cli.py").subject == "Initial inventory store and CLI"

    assert snapshot(index) == fresh_snapshot(repo, tmp_path, "fresh")


def test_uncommitted_edits_are_indexed_and_then_reconciled_on_commit(index, repo, tmp_path):
    repo.write("app/cli.py", (repo.root / "app/cli.py").read_text(encoding="utf-8") + "\n\ndef version():\n    return '1.0'\n")
    repo.write("app/notes.py", "def scratch():\n    return None\n")  # untracked
    report = index.update()
    assert report.files_indexed == 2
    assert index.store.find_symbol("version") and index.store.find_symbol("scratch")
    assert index.store.dirty_files() == {"app/cli.py", "app/notes.py"}

    repo.git("checkout", "--", "app/cli.py")  # throw the edit away
    (repo.root / "app/notes.py").unlink()
    report = index.update()
    assert report.files_indexed == 1 and report.files_removed == 1
    assert not index.store.find_symbol("version") and not index.store.find_symbol("scratch")
    assert index.store.dirty_files() == set()
    assert snapshot(index) == fresh_snapshot(repo, tmp_path, "fresh")


def test_changing_the_embedder_or_strategy_forces_a_full_rebuild(repo, tmp_path):
    index_dir = tmp_path / "idx"
    with CodeIndex(repo.root, embedder=CountingEmbedder(), index_dir=index_dir) as first:
        assert first.update().mode == "full"
    with CodeIndex(repo.root, embedder=None, index_dir=index_dir) as second:
        report = second.update()
        assert report.mode == "full" and "embedder changed" in report.reason
        assert second.vectors is None
    with CodeIndex(repo.root, embedder=None, strategy="fixed", index_dir=index_dir) as third:
        report = third.update()
        assert report.mode == "full" and "strategy" in report.reason
        assert {chunk.kind for chunk in third.store.chunks_for_file("app/store.py")} == {"window"}


def test_a_rebuild_never_deletes_other_files_in_the_index_directory(repo, tmp_path):
    shared = tmp_path / "my-documents"
    (shared / "qdrant").mkdir(parents=True)
    (shared / "thesis.txt").write_text("do not delete", encoding="utf-8")
    (shared / "qdrant" / "mine.bin").write_bytes(b"keep")
    with CodeIndex(repo.root, embedder=CountingEmbedder(), index_dir=shared) as index:
        index.update()
        report = index.update(full=True)
        assert report.mode == "full" and index.vectors.count() == report.total_chunks
    assert (shared / "thesis.txt").read_text(encoding="utf-8") == "do not delete"
    assert (shared / "qdrant" / "mine.bin").read_bytes() == b"keep"


def test_a_failed_embedding_run_leaves_the_previous_index_intact(index, repo, embedder, monkeypatch):
    before = snapshot(index)
    original = (repo.root / "app/store.py").read_text(encoding="utf-8")
    repo.write("app/store.py", original.replace("def save(self):", "def save(self, indent=None):"))

    def fail(texts):
        raise RuntimeError("embedding backend down")

    monkeypatch.setattr(embedder, "embed_passages", fail)
    with pytest.raises(RuntimeError):
        index.update()
    index.close()
    with CodeIndex(repo.root, embedder=CountingEmbedder()) as reopened:
        assert snapshot(reopened) == before
        assert reopened.vectors.count() == len(before)
        assert reopened.update().chunks_embedded == 1


def test_plain_directory_without_git_is_indexed_by_content_hash(tmp_path):
    root = tmp_path / "plain"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "dep.js").write_text("function dep() {}\n", encoding="utf-8")
    with CodeIndex(root, embedder=None) as index:
        assert not index.is_git
        assert index.update().total_files == 1
        (root / "pkg" / "a.py").write_text("def alpha():\n    return 2\n", encoding="utf-8")
        (root / "pkg" / "b.py").write_text("def beta():\n    return 3\n", encoding="utf-8")
        report = index.update()
        assert (report.mode, report.files_indexed) == ("incremental", 2)
        assert index.update().mode == "up-to-date"


def test_skipped_files_are_recorded_with_a_reason(repo, tmp_path):
    repo.write("web/app.min.js", "var a=1;")
    repo.write("web/bundle.js", "var a=1;" * 2000)
    repo.commit("Add build output")
    with CodeIndex(repo.root, embedder=None, index_dir=tmp_path / "idx") as index:
        index.update()
        skipped = index.store.skipped()
        assert skipped["web/app.min.js"] == "lock or build output"
        assert "minified" in skipped["web/bundle.js"]
        assert not index.store.chunks_for_file("web/bundle.js")
