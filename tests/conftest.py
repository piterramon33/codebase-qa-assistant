from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from codeqa.embeddings import HashEmbedder
from codeqa.indexer import CodeIndex

STORE_PY = '''\
import json
from pathlib import Path

DEFAULT_PATH = Path("data.json")


class Inventory:
    """Keeps item counts on disk."""

    def __init__(self, path=DEFAULT_PATH):
        self.path = path
        self.items = {}

    def add_item(self, name, count=1):
        self.items[name] = self.items.get(name, 0) + count
        return self.items[name]

    def save(self):
        self.path.write_text(json.dumps(self.items))


def load_inventory(path=DEFAULT_PATH):
    inventory = Inventory(path)
    if path.exists():
        inventory.items = json.loads(path.read_text())
    return inventory
'''

CLI_PY = '''\
import sys

from app.store import load_inventory


def restock(name, count):
    inventory = load_inventory()
    total = inventory.add_item(name, count)
    inventory.save()
    return total


def main():
    print(restock(sys.argv[1], int(sys.argv[2])))
'''

REPORT_PY = '''\
def low_stock_report(inventory, threshold=3):
    """Names of items whose count is at or below the threshold."""
    return sorted(name for name, count in inventory.items.items() if count <= threshold)
'''


class Repo:
    """A throwaway git repository driven by scripted commits."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        command = ["git", "-C", str(self.root), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                   "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *args]  # fmt: skip
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout

    def write(self, path: str, content: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))

    def commit(self, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD").strip()


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEQA_HOME", str(tmp_path / "codeqa-home"))


@pytest.fixture
def repo(tmp_path) -> Repo:
    """Three commits: initial code, a new report module, then a change to ``add_item``."""
    repo = Repo(tmp_path / "shop")
    repo.write("app/store.py", STORE_PY)
    repo.write("app/cli.py", CLI_PY)
    repo.write("README.md", "# Shop\n\nTracks inventory.\n\n## Usage\n\nRun the restock command.\n")
    repo.commit("Initial inventory store and CLI")
    repo.write("app/report.py", REPORT_PY)
    repo.commit("Add low stock report")
    repo.write(
        "app/store.py",
        STORE_PY.replace(
            "        self.items[name] = self.items.get(name, 0) + count\n",
            "        if count < 0:\n            raise ValueError(\"count must not be negative\")\n"
            "        self.items[name] = self.items.get(name, 0) + count\n",
        ),
    )
    repo.commit("Reject negative counts in add_item")
    return repo


class CountingEmbedder(HashEmbedder):
    """Hash embedder that records how many passages it was asked to embed."""

    def __init__(self) -> None:
        super().__init__(64)
        self.embedded = 0

    def embed_passages(self, texts):
        self.embedded += len(texts)
        return super().embed_passages(texts)


@pytest.fixture
def embedder() -> CountingEmbedder:
    return CountingEmbedder()


@pytest.fixture
def index(repo, embedder):
    with CodeIndex(repo.root, embedder=embedder) as opened:
        opened.update()
        yield opened
