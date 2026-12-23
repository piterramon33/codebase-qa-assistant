from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from codeqa import gitmeta
from codeqa.answer import (
    GEMINI_BASE_URL,
    GEMINI_MODEL,
    AnswerUnavailable,
    ClaudeAnswerer,
    ExtractiveAnswerer,
    OpenAICompatibleAnswerer,
    check_citations,
    compatible_settings,
    default_answerer,
    evidence_from_hits,
)
from codeqa.changes import collect_changes, is_change_question, parse_scope
from codeqa.cli import load_env_file
from codeqa.evaluate import Question, gold_spans, run_eval
from codeqa.pipeline import Assistant
from codeqa.retrieval import Retriever


class ScriptedAnswerer:
    name = "scripted"

    def __init__(self, text: str) -> None:
        self.text = text

    def answer(self, question, evidence, kind):
        return self.text


class BrokenAnswerer:
    name = "broken"

    def answer(self, question, evidence, kind):
        raise AnswerUnavailable("no credentials")


def test_citations_are_checked_against_files_and_evidence(index):
    hits = Retriever(index).search("add_item", k=1)
    evidence = evidence_from_hits(hits)
    assert hits[0].chunk.ref == "app/store.py:14-18"
    text = (
        "Counts are validated in `app/store.py:15-16` and stored at app/store.py:17."
        "Saving happens in app/store.py:20-21, see also app/store.py:900 and app/missing.py:1-2. "
        "The file app/cli.py calls it."
    )
    found = {c.ref: c for c in check_citations(text, evidence, index.store)}
    assert set(found) == {
        "app/store.py:15-16", "app/store.py:17-17", "app/store.py:20-21",
        "app/store.py:900-900", "app/missing.py:1-2",
    }  # fmt: skip
    assert found["app/store.py:15-16"].grounded and found["app/store.py:17-17"].grounded
    assert found["app/store.py:20-21"].valid and not found["app/store.py:20-21"].grounded
    assert not found["app/store.py:900-900"].valid and "only" in found["app/store.py:900-900"].problem
    assert found["app/missing.py:1-2"].problem == "file is not in the index"


def test_references_to_dot_files_and_dot_directories_are_resolved(index, repo):
    repo.write(".github/workflows/ci.yml", "name: ci\non: push\n")
    repo.commit("Add CI")
    index.update()
    hits = Retriever(index).search("what is in .github/workflows/ci.yml?", k=1)
    assert hits[0].chunk.path == ".github/workflows/ci.yml"
    text = "See `.github/workflows/ci.yml:1-2` and ./app/store.py:1-2."
    found = check_citations(text, evidence_from_hits(hits), index.store)
    assert [(c.path, c.valid) for c in found] == [(".github/workflows/ci.yml", True), ("app/store.py", True)]


def test_extractive_answer_cites_only_what_it_was_given(index):
    answer = Assistant(index, ExtractiveAnswerer()).ask("how does restock work?", k=1)
    assert answer.kind == "code" and answer.answerer == "extractive"
    assert answer.citations and all(c.grounded for c in answer.citations)
    assert "app/cli.py:6-10" in answer.text
    assert [hit.relation for hit in answer.hits] == ["", "imports of app/cli.py", "calls restock (name match)"]


def test_invented_reference_from_a_model_is_flagged(index):
    scripted = ScriptedAnswerer("It lives in app/store.py:14-18, and also in app/store.py:300-310.")
    answer = Assistant(index, scripted).ask("where is add_item?")
    by_ref = {c.ref: c for c in answer.citations}
    assert by_ref["app/store.py:14-18"].grounded
    assert not by_ref["app/store.py:300-310"].valid


def test_falls_back_to_extractive_when_the_model_is_unavailable(index):
    answer = Assistant(index, BrokenAnswerer()).ask("where is add_item?")
    assert answer.answerer == "extractive"
    assert "Language model unavailable (no credentials)" in answer.text


@pytest.fixture
def no_credentials(monkeypatch, tmp_path):
    """No key, no token, no profile on disk, and an address nothing listens on."""
    for name in ("API_KEY", "AUTH_TOKEN", "PROFILE", "FEDERATION_RULE_ID", "CONFIG_DIR"):
        monkeypatch.delenv(f"ANTHROPIC_{name}", raising=False)
    for name in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, str(tmp_path / "empty-home"))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    for name in ("GEMINI_API_KEY", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)


def test_default_answerer_without_credentials_falls_back_instead_of_crashing(index, no_credentials):
    pytest.importorskip("anthropic")
    answer = Assistant(index, default_answerer()).ask("where is add_item?")
    assert answer.answerer == "extractive"
    assert "Language model unavailable (no Claude credentials" in answer.text
    assert "app/store.py:14-18" in answer.text
    summary = run_eval(Assistant(index, default_answerer()), [Question("q", "where is add_item?", "where", ["app/store.py"])])
    assert summary["summary"]["answerer"] == "extractive"


class FakeMessages:
    def __init__(self, stop_reason, text):
        self.reply = SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])
        self.request = {}

    def create(self, **request):
        self.request = request
        return self.reply


def claude_with(messages):
    pytest.importorskip("anthropic")
    answerer = ClaudeAnswerer()
    answerer._client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return answerer


def test_claude_request_carries_numbered_evidence_and_the_reply_is_checked(index, no_credentials):
    messages = FakeMessages("end_turn", "Defined at `app/store.py:14-18`.")
    answer = Assistant(index, claude_with(messages)).ask("where is add_item?")
    assert answer.answerer == "claude:claude-opus-5-5"
    assert [(c.ref, c.grounded) for c in answer.citations] == [("app/store.py:14-18", True)]
    content = messages.request["messages"][0]["content"]
    assert "app/store.py:14-18 - method Inventory.add_item" in content
    assert "   14 |     def add_item(self, name, count=1):" in content
    assert messages.request["fallbacks"] == "default"


@pytest.mark.parametrize(("stop_reason", "text"), [("refusal", "no"), ("max_tokens", "")])
def test_unusable_model_replies_fall_back(index, no_credentials, stop_reason, text):
    answer = Assistant(index, claude_with(FakeMessages(stop_reason, text))).ask("where is add_item?")
    assert answer.answerer == "extractive"


class FakeCompletions:
    def __init__(self, finish_reason="stop", text="Defined at `app/store.py:14-18`."):
        choice = SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=text))
        self.reply = SimpleNamespace(choices=[choice])
        self.request = {}

    def create(self, **request):
        self.request = request
        return self.reply


def gemini_with(completions):
    pytest.importorskip("openai")
    answerer = OpenAICompatibleAnswerer(compatible_settings({"GEMINI_API_KEY": "test-key"}))
    answerer._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return answerer


def test_model_settings_come_only_from_variables_meant_for_this_tool():
    assert compatible_settings({"OPENAI_API_KEY": "someone-elses"}) is None
    gemini = compatible_settings({"GEMINI_API_KEY": "k"})
    assert (gemini.base_url, gemini.model) == (GEMINI_BASE_URL, GEMINI_MODEL)
    named = compatible_settings({"LLM_API_KEY": "k", "LLM_BASE_URL": "http://127.0.0.1:9/v1", "LLM_MODEL": "local"})
    assert (named.base_url, named.model) == ("http://127.0.0.1:9/v1", "local")
    assert "secret" not in repr(compatible_settings({"GEMINI_API_KEY": "secret"}))
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        compatible_settings({"LLM_API_KEY": "k"})


def test_a_named_provider_is_never_replaced_by_another(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    assert default_answerer().name.startswith("claude:")  # auto: Claude wins when its key is set
    assert default_answerer(provider="compatible").name == f"gemini:{GEMINI_MODEL}"
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        default_answerer(provider="compatible")  # no quiet switch to Claude


def test_gemini_request_carries_the_evidence_and_the_reply_is_checked(index):
    completions = FakeCompletions()
    answer = Assistant(index, gemini_with(completions)).ask("where is add_item?")
    assert answer.answerer == f"gemini:{GEMINI_MODEL}"
    assert [(c.ref, c.grounded) for c in answer.citations] == [("app/store.py:14-18", True)]
    system, user = completions.request["messages"]
    assert system["role"] == "system" and "path:start-end" in system["content"]
    assert "app/store.py:14-18 - method Inventory.add_item" in user["content"]


@pytest.mark.parametrize(("finish_reason", "text"), [("content_filter", "no"), ("length", None)])
def test_unusable_replies_from_a_compatible_endpoint_fall_back(index, finish_reason, text):
    answer = Assistant(index, gemini_with(FakeCompletions(finish_reason, text))).ask("where is add_item?")
    assert answer.answerer == "extractive"


def test_an_unreachable_endpoint_falls_back(index):
    pytest.importorskip("openai")
    settings = compatible_settings({"LLM_API_KEY": "k", "LLM_BASE_URL": "http://127.0.0.1:9/v1", "LLM_MODEL": "m"})
    answerer = OpenAICompatibleAnswerer(settings)
    answerer._client = answerer._client.with_options(max_retries=0, timeout=5)
    answer = Assistant(index, answerer).ask("where is add_item?")
    assert answer.answerer == "extractive" and "could not reach the API" in answer.text


def test_env_file_sets_only_model_settings_and_never_overrides(tmp_path, monkeypatch):
    for name in ("GEMINI_API_KEY", "LLM_API_KEY", "LLM_MODEL", "UNRELATED_SECRET"):
        monkeypatch.setenv(name, "")  # registers the variable, so the test restores it
        monkeypatch.delenv(name)
    monkeypatch.setenv("LLM_MODEL", "already-set")
    env_file = tmp_path / ".env"
    env_file.write_text('# keys\nGEMINI_API_KEY="abc"\nLLM_MODEL=other\nUNRELATED_SECRET=x\nLLM_API_KEY=\n', encoding="utf-8")
    load_env_file(str(env_file))
    assert os.environ["GEMINI_API_KEY"] == "abc" and os.environ["LLM_MODEL"] == "already-set"
    assert "UNRELATED_SECRET" not in os.environ and "LLM_API_KEY" not in os.environ


@pytest.mark.parametrize(
    "question",
    [
        "What changed recently?",
        "what changed in app/store.py in the last 2 commits?",
        "Who last modified add_item?",
        "When was the low stock report added?",
        "Show me the latest commit",
        "¿Qué cambió en los últimos 3 commits?",
    ],
)
def test_history_questions_are_recognised(question):
    assert is_change_question(question)


@pytest.mark.parametrize(
    "question",
    [
        "Where is add_item defined?",
        "How does restock use the inventory?",
        "Where is the most recent commit for each file read from git?",
    ],
)
def test_code_questions_are_not_history_questions(question):
    assert not is_change_question(question)


def test_where_question_that_mentions_a_change_is_still_history():
    assert is_change_question("Where did the last commit change things?")


def test_scope_parsing(index):
    scope = parse_scope("what changed in app/store.py in the last 2 commits?", index.store)
    assert (scope.max_count, scope.paths) == (2, ["app/store.py"])
    scope = parse_scope("what changed in the last 3 weeks in the report module?", index.store)
    assert (scope.since, scope.paths) == ("3 weeks ago", ["app/report.py"])
    scope = parse_scope("who last changed `add_item`?", index.store)
    assert scope.symbol == "Inventory.add_item" and scope.line_range == ("app/store.py", 14, 18)


def test_what_changed_reports_commits_with_line_ranges(index, repo):
    report = collect_changes(repo.root, index.store, "what changed in the last commit?")
    assert [commit.info.subject for commit in report.commits] == ["Reject negative counts in add_item"]
    changed = report.files[0]
    assert (changed.path, changed.added, changed.deleted) == ("app/store.py", 2, 0)
    assert [(hunk.start_line, hunk.end_line) for hunk in changed.hunks] == [(15, 16)]
    assert "+        if count < 0:" in changed.hunks[0].text


def test_one_git_show_yields_hunks_for_every_file_of_a_commit(repo):
    repo.write("docs/release notes.txt", "first\n")
    repo.write("app/query.sql", "-- old comment\nSELECT 1;\n")
    repo.commit("Add notes and a query")
    repo.write("docs/release notes.txt", "first\n++ looks like a diff header\n")
    repo.write("app/query.sql", "SELECT 1;\n")
    (repo.root / "app/report.py").unlink()
    sha = repo.commit("Edit both and delete the report")

    found = gitmeta.hunks(repo.root, sha)
    assert set(found) == {"docs/release notes.txt"}  # the others only lost lines
    (added,) = found["docs/release notes.txt"]
    assert (added.start_line, added.end_line, added.text) == (2, 2, "+++ looks like a diff header")

    repo.write("app/query.sql", "SELECT 2;\n")
    repo.write("app/cli.py", "print('hi')\n")
    sha = repo.commit("Rewrite two files")
    assert set(gitmeta.hunks(repo.root, sha)) == {"app/query.sql", "app/cli.py"}
    assert set(gitmeta.hunks(repo.root, sha, ["app/cli.py"])) == {"app/cli.py"}


def test_symbol_history_follows_the_function_not_the_file(index, repo):
    report = collect_changes(repo.root, index.store, "what is the commit history of `load_inventory`?")
    assert [commit.info.subject for commit in report.commits] == ["Initial inventory store and CLI"]
    report = collect_changes(repo.root, index.store, "what is the commit history of `add_item`?")
    assert [commit.info.subject for commit in report.commits] == [
        "Reject negative counts in add_item",
        "Initial inventory store and CLI",
    ]


def test_symbol_history_cites_the_symbols_lines_in_each_commit(index, repo):
    store_py = (repo.root / "app/store.py").read_text(encoding="utf-8")
    # One commit that changes add_item and, far from it, load_inventory.
    repo.write("app/store.py", store_py.replace("count=1):", "count=2):").replace("return inventory", "return  inventory"))
    repo.commit("Change two functions")
    index.update()
    report = collect_changes(repo.root, index.store, "what is the commit history of `add_item`?")
    found = [(f.added, f.deleted, [(h.start_line, h.end_line) for h in f.hunks]) for f in report.files]
    assert found == [(1, 1, [(14, 18)]), (2, 0, [(14, 18)]), (3, 0, [(14, 16)])]
    assert "return  inventory" not in report.files[0].hunks[0].text
    answer = Assistant(index, ExtractiveAnswerer()).ask("what is the commit history of `add_item`?")
    assert len(answer.citations) == 3 and all(c.valid and c.grounded for c in answer.citations)


def test_history_answer_cites_commits_that_verify(index, repo):
    answer = Assistant(index, ExtractiveAnswerer()).ask("What changed in the last 2 commits?")
    assert answer.kind == "changes"
    assert answer.changed_files == ["app/store.py", "app/report.py"]
    head = repo.git("rev-parse", "HEAD").strip()[:8]
    refs = {c.ref: c for c in answer.citations}
    assert refs[f"app/store.py:15-16@{head}"].grounded
    assert len(refs) == 2 and all(c.valid and c.grounded for c in refs.values())
    bogus = Assistant(index, ScriptedAnswerer(f"See app/store.py:500-501@{head} and app/store.py:1-2@deadbeef"))
    problems = [c.problem for c in bogus.ask("what changed recently?").citations]
    assert "only" in problems[0] and "does not exist" in problems[1]


def test_eval_scores_retrieval_and_rejects_stale_gold(index, repo):
    questions = [
        Question("q1", "Where is an item added to the inventory?", "where", ["app/store.py"], ["Inventory.add_item"], ["add_item"]),
        Question("q2", "What changed in the last commit?", "changes", ["app/store.py"]),
        Question("q3", "Where is tax computed?", "where", ["app/store.py"], ["compute_tax"]),
    ]
    assert gold_spans(repo.root, questions[0]) == ([("app/store.py", 14, 18)], "")
    result = run_eval(Assistant(index, ExtractiveAnswerer()), questions, k=5)
    summary = result["summary"]
    assert summary["scored"] == 2 and "compute_tax" in summary["invalid_gold"]["q3"]
    assert summary["file_hit_at_k"] == 1.0 and summary["routing_accuracy"] == 1.0
    assert summary["definition_hit_at_k"] == 1.0 and summary["whole_definition_at_k"] == 1.0
    assert summary["reference_grounded"] == 1.0 and summary["keyword_proxy"] == 1.0
