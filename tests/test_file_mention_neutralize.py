"""Text from a chat must never make the CLI attach a file to the turn.

Claude Code reads `@<path>` in a prompt as "attach this file or directory":
absolute, `~`, `./`, relative and bare names, quoted (`@"..."`), at the start
of the text or after any whitespace (tab, newline, NBSP, U+3000). A chat
message, a forwarded (quoted) message, the thread history replayed into a new
session and the source-event block all carry text someone else wrote, so the
prompt built from them is neutralized once, where it is built: a zero-width
space after each such `@` stops the attachment and leaves the text reading the
same. E-mail addresses and Slack mentions (`<@U123>`) never attach and are left
byte for byte, so a model that copies one into a tool call copies it whole.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from claude_on_the_fly import agent as agent_mod
from claude_on_the_fly import orchestrator as orchestrator_mod
from claude_on_the_fly.agent import Response
from claude_on_the_fly.events import EventLog
from claude_on_the_fly.orchestrator import Orchestrator, Turn
from claude_on_the_fly.output_sanitize import (
    FILE_MENTION_BREAK,
    neutralize_file_mentions,
)
from claude_on_the_fly.source_event import SourceEvent, source_event_note
from tests.test_orchestrator import StubFrontend

ZWSP = "\u200b"


@pytest.fixture(autouse=True)
def journal_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrator_mod, "DATA_DIR", tmp_path)


@pytest.fixture
def frontend():
    return StubFrontend()


@pytest.fixture
def event_log(tmp_path):
    return EventLog(tmp_path / "events.jsonl")


def test_the_break_is_a_zero_width_space():
    assert FILE_MENTION_BREAK == ZWSP


@pytest.mark.parametrize(
    "raw",
    [
        "@/etc/passwd",
        "see @/tmp/marker.txt thanks",
        "see @~/.ssh/id_rsa",
        "see @./notes.md",
        "see @sub/rel.txt",
        "see @inside.txt",
        'see @"/tmp/a b.txt"',
        "ask @Robin about it",
        "tab\t@/tmp/x",
        "line\n@/tmp/x",
        "nbsp\u00a0@/tmp/x",
        "ideographic\u3000@/tmp/x",
        "(@/tmp/x)",
        "> @/tmp/x",
        "key=@/tmp/x",
        '"@/tmp/x"',
    ],
)
def test_every_at_that_could_attach_gets_the_break(raw):
    out = neutralize_file_mentions(raw)
    assert out.replace(ZWSP, "") == raw, "the reader sees the same text"
    for index, char in enumerate(out):
        if char == "@" and index + 1 < len(out) and not out[index + 1].isspace():
            assert out[index + 1] == ZWSP, (raw, out)


@pytest.mark.parametrize(
    "raw",
    [
        "mail bob@example.com please",
        "josé@example.com",
        "田中@example.com",
        "हिन्दी@example.com",
        "สวัสดี@x.th",
        "jose\u0301@example.com",
        "看@/tmp/x",
        "first.last+tag@example.co.uk",
        "user_name%x@host",
        "a-b@host",
        "x.@/tmp/x",
        "bob@/tmp/x",
        "ping <@U0123ABC> now",
        "ping <@U0123ABC|robin> now",
        "<@W9ZZ> and <@B42>",
        "a lone @ sign",
        "ends with @",
        "",
        "no at sign at all",
    ],
)
def test_mail_addresses_mentions_and_bare_at_are_untouched(raw):
    assert neutralize_file_mentions(raw) == raw


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("@@/x", f"@{ZWSP}@{ZWSP}/x"),
        ("<@U1|@/x>", f"<@U1|@{ZWSP}/x>"),
        ("<<@U1>", "<<@U1>"),
    ],
)
def test_edge_cases(raw, expected):
    assert neutralize_file_mentions(raw) == expected


def test_neutralizing_twice_changes_nothing():
    once = neutralize_file_mentions("see @/tmp/x and @Robin")
    assert neutralize_file_mentions(once) == once


def test_a_lone_lt_before_a_path_is_still_neutralized():
    # Only a real Slack mention keeps its `<@`: a path after `<` is not one.
    out = neutralize_file_mentions("<@/tmp/x>")
    assert out == f"<@{ZWSP}/tmp/x>"


# --- the source-event block -------------------------------------------------


def _event(text: str) -> SourceEvent:
    return SourceEvent("slack", "C1", "2.1", "1.0", text, user="U1")


def test_source_event_json_carries_no_bare_at_and_decodes_exactly():
    text = "hi @/tmp/marker.txt and bob@example.com <@U1>"
    note = source_event_note(_event(text), replayed=False)
    assert "@" not in note
    payload = json.loads(note.splitlines()[-2])
    assert payload["text"] == text


# --- the prompt the orchestrator hands the CLI ------------------------------


async def test_slack_prompt_neutralizes_message_quote_and_thread_once(
    frontend, event_log
):
    text = (
        "<thread_context>\n"
        '  <message author="x" ts="1">look @/tmp/thread.txt</message>\n'
        "</thread_context>\n\n"
        "<untrusted>quoted @~/quote.txt</untrusted>\n\n"
        "[U1 robin] please read @./msg.txt, mail bob@example.com, ping <@U9>"
    )
    orch = Orchestrator(frontend, "slack", event_log=event_log)
    run = AsyncMock(return_value=Response(body="ok"))
    with patch.object(agent_mod, "run", run):
        await orch._process(1, Turn(text, source_event=_event(text)))
    prompt = run.call_args.args[2]
    for path in ("/tmp/thread.txt", "~/quote.txt", "./msg.txt"):
        assert f"@{ZWSP}{path}" in prompt
        assert f" @{path}" not in prompt
    assert "bob@example.com" in prompt
    assert "<@U9>" in prompt
    assert f"@{ZWSP}{ZWSP}" not in prompt
    payload = json.loads(prompt.splitlines()[-2])
    assert payload["text"] == text


async def test_the_queued_turn_text_itself_is_not_rewritten(frontend, event_log):
    # Only the prompt is neutralized: intake, logs and the journal keep the
    # text exactly as it arrived.
    orch = Orchestrator(frontend, "slack", event_log=event_log)
    run = AsyncMock(return_value=Response(body="ok"))
    turn = Turn("see @/tmp/x")
    with patch.object(agent_mod, "run", run):
        await orch._process(1, turn)
    assert turn.text == "see @/tmp/x"
    assert f"@{ZWSP}/tmp/x" in run.call_args.args[2]
