"""An upload is never stored under a name a tool loads as instructions.

The reserved-name list cannot be complete: every agent CLI adds its own
instruction and settings files (`CLAUDE.local.md`, `GEMINI.md`, ...), and a
nested one in the inbox is loaded as soon as the agent reads a file there. So
every stored upload carries `ATTACHMENT_NAME_PREFIX`, and the turn is told the
name it was sent under, cleaned by the same whitelist.
"""

from __future__ import annotations

import pytest

from claude_on_the_fly import agent

PREFIX = agent.ATTACHMENT_NAME_PREFIX


@pytest.mark.parametrize(
    "raw",
    [
        "CLAUDE.md",
        "CLAUDE.local.md",
        "GEMINI.md",
        "AGENTS.override.md",
        "copilot-instructions.md",
        ".cursorrules",
        "settings.json",
        "report.pdf",
        "看板.png",
    ],
)
def test_every_stored_name_carries_the_prefix(raw):
    stored = agent.normalize_attachment_name(raw)
    assert stored.startswith(PREFIX)
    assert agent.normalize_attachment_name(stored) == stored


def test_an_already_prefixed_name_is_not_prefixed_twice():
    assert agent.normalize_attachment_name(PREFIX + "x.txt") == PREFIX + "x.txt"


def test_sent_name_is_the_whitelist_cleaned_original():
    assert agent.sent_attachment_name("a\nb]c.txt") == "a_b_c.txt"
    assert agent.sent_attachment_name("../../CLAUDE.md") == "CLAUDE.md"
    assert agent.sent_attachment_name("@/etc/passwd") == "passwd"
    assert agent.sent_attachment_name("mail@host.txt") == "mail_host.txt"
    assert agent.sent_attachment_name("") == "attachment"


def test_inbox_path_stores_claude_local_md_prefixed(tmp_path):
    dest = agent.inbox_path(tmp_path, "CLAUDE.local.md")
    assert dest == tmp_path / "inbox" / (PREFIX + "CLAUDE.local.md")
