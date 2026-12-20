"""Tests for `slack.thread_delivery_command`: an owner's reply in a held DM thread
goes to the operator's command, and a turn starts only when it was not delivered.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_on_the_fly import thread_delivery
from claude_on_the_fly.slack import SlackFrontend

OWNER = "U_OWNER"
OTHER = "U_OTHER"
ROOT = "1000000000.000100"
DONE = """echo '{"receipt": "got it"}'"""


def _make() -> SlackFrontend:
    with patch("claude_on_the_fly.slack.AsyncApp") as app_cls:
        app = MagicMock()
        app.client = MagicMock()
        app.client.users_info = AsyncMock(return_value={"user": {"name": "owner"}})
        app.client.users_conversations = AsyncMock(return_value={"channels": []})
        app.client.conversations_history = AsyncMock(return_value={"messages": []})
        app.client.conversations_info = AsyncMock(
            return_value={"channel": {"is_im": True}}
        )
        app.client.conversations_replies = AsyncMock(
            return_value={"messages": [{"ts": ROOT, "user": OWNER, "text": "root"}]}
        )
        app.client.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "9.9"})
        app.client.chat_postEphemeral = AsyncMock()
        app.client.reactions_add = AsyncMock()
        app.client.reactions_remove = AsyncMock()
        app_cls.return_value = app
        frontend = SlackFrontend(
            "xapp-tok", "xoxb-tok", "U_SELF", allowed_user_ids={OWNER, OTHER}
        )
    frontend._on_message = AsyncMock()
    return frontend


@pytest.fixture
def fe(monkeypatch, tmp_path) -> SlackFrontend:
    _hold(tmp_path, ROOT)
    monkeypatch.setenv("SLACK_OWNER_SENDER_IDS", OWNER)
    monkeypatch.setenv(thread_delivery.CLAIMS_SETTING, str(tmp_path))
    return _make()


def _hold(folder, thread_ts: str) -> None:
    (folder / f"dm-owner-{thread_ts.replace('.', '-')}.md").write_text("held")


@pytest.fixture
def command(monkeypatch, tmp_path):
    """Set the command to a shell body that first keeps what it was given."""

    def use(body: str) -> None:
        monkeypatch.setenv(
            thread_delivery.COMMAND_SETTING, f"cat >> {tmp_path}/stdin; {body}"
        )

    return use


def _event(**fields) -> dict:
    return {
        "channel": "D1",
        "channel_type": "im",
        "ts": "1000000100.000100",
        "thread_ts": ROOT,
        "user": OWNER,
        "text": "secret words",
        **fields,
    }


async def _ingest(fe: SlackFrontend, *events: dict) -> None:
    for event in events:
        await fe._ingest_event(event)
    while fe._deliveries:
        await asyncio.gather(*fe._deliveries.values(), return_exceptions=True)
        await asyncio.sleep(0)


def _posts(fe: SlackFrontend) -> list[str]:
    return [c.kwargs["text"] for c in fe._app.client.chat_postMessage.call_args_list]


async def test_delivered_posts_the_receipt_and_starts_no_turn(fe, command, tmp_path):
    command(DONE)
    event = _event()
    await _ingest(fe, event, event)
    assert _posts(fe) == ["got it"]
    fe._on_message.assert_not_called()
    assert json.loads((tmp_path / "stdin").read_text()) == {
        "channel": "D1",
        "thread_ts": ROOT,
        "ts": event["ts"],
        "eyes_can_stay": True,
    }
    await _ingest(fe, event)  # a catch-up copy, later
    assert _posts(fe) == ["got it"]


async def test_two_in_a_row_are_both_delivered(fe, command):
    command(DONE)
    await _ingest(fe, _event(), _event(ts="1000000101.000100"))
    assert _posts(fe) == ["got it", "got it"]
    fe._on_message.assert_not_called()


@pytest.mark.parametrize(
    "body",
    [
        "exit 1",
        "echo not-json",
        """echo '{"receipt":""}'""",
        """echo '{"eyes_stay":false}'""",
        """echo '{"eyes_stay":true}'; exit 1""",
    ],
)
async def test_not_delivered_starts_the_turn_past_the_reply_limit(
    fe, command, monkeypatch, body
):
    monkeypatch.setattr("claude_on_the_fly.slack.reply_soft_limit", lambda: 0)
    command(body)
    await _ingest(fe, _event())
    assert _posts(fe) == []
    fe._on_message.assert_awaited_once()
    # The relay finds the thread's holder from this block.
    assert f'ts="{ROOT}"' in fe._on_message.call_args.args[1]


async def test_a_failure_after_a_delivery_still_carries_the_thread(fe, command):
    command(DONE)
    await _ingest(fe, _event())
    command("exit 1")
    await _ingest(fe, _event(ts="1000000101.000100"))
    assert f'ts="{ROOT}"' in fe._on_message.call_args.args[1]


async def test_not_for_the_command_keeps_the_reply_limit(fe, command, monkeypatch):
    command("exit 3")
    await _ingest(fe, _event())
    fe._on_message.assert_awaited_once()
    monkeypatch.setattr("claude_on_the_fly.slack.reply_soft_limit", lambda: 0)
    await _ingest(fe, _event(ts="1000000101.000100"))
    fe._on_message.assert_awaited_once()


async def test_a_hung_command_holds_up_nothing_and_then_the_turn_starts(
    fe, command, monkeypatch
):
    monkeypatch.setattr(thread_delivery, "TIMEOUT_S", 0.3)
    command("sleep 30")
    began = time.monotonic()
    await fe._ingest_event(_event())
    await fe._ingest_event(_event(ts="1000000102.000100", thread_ts="1.5"))
    assert time.monotonic() - began < 0.3
    fe._on_message.assert_awaited_once()  # the other thread's message
    await _ingest(fe)
    assert fe._on_message.await_count == 2


@pytest.mark.parametrize(
    "fields",
    [
        {"user": OTHER},
        {"app_id": "A1"},
        {"thread_ts": "1000000050.000100"},  # no claim file
        {"thread_ts": None},  # a top-level message
        {"channel": "C1", "channel_type": "channel", "text": "<@U_SELF> hi"},
    ],
)
async def test_everything_else_keeps_todays_path(fe, command, tmp_path, fields):
    command(DONE)
    await _ingest(fe, _event(**fields))
    fe._on_message.assert_awaited_once()
    assert not (tmp_path / "stdin").exists()


@pytest.mark.parametrize(
    "off", [thread_delivery.COMMAND_SETTING, thread_delivery.CLAIMS_SETTING]
)
async def test_the_off_switch(fe, command, monkeypatch, tmp_path, off):
    command(DONE)
    monkeypatch.setenv(off, "")
    await _ingest(fe, _event())
    fe._on_message.assert_awaited_once()
    assert not (tmp_path / "stdin").exists()


async def test_an_unreadable_claims_folder_or_a_failed_start_is_the_turn(
    fe, command, monkeypatch
):
    command(DONE)
    with patch.object(thread_delivery.Path, "glob", side_effect=PermissionError):
        await _ingest(fe, _event())
    with patch("asyncio.create_subprocess_shell", side_effect=OSError(os.strerror(35))):
        await _ingest(fe, _event(ts="1000000101.000100"))
    assert fe._on_message.await_count == 2
    assert _posts(fe) == []


def _restarted(reply: dict) -> SlackFrontend:
    """A new process on the same state files; Slack returns `reply` in its thread."""
    frontend = _make()

    async def replies(*, ts: str, oldest: str = "0", **_kwargs) -> dict:
        found = ts == reply["thread_ts"] and float(reply["ts"]) > float(oldest)
        return {"messages": [dict(reply)] if found else []}

    frontend._app.client.conversations_replies = AsyncMock(side_effect=replies)
    return frontend


async def _scanned_then(fe: SlackFrontend, tmp_path) -> dict:
    """One finished catch-up, then a live reply in a held thread it never saw."""
    await fe._ingest_event(
        _event(user=OTHER, thread_ts=None, ts=f"{time.time() - 60:.6f}")
    )
    await fe._catchup()
    fe._on_message.reset_mock()
    root = f"{time.time() - 7200:.6f}"
    _hold(tmp_path, root)
    return _event(thread_ts=root, ts=f"{time.time():.6f}")


async def test_catch_up_after_a_restart_does_not_deliver_again(fe, command, tmp_path):
    command(DONE)
    event = await _scanned_then(fe, tmp_path)
    await _ingest(fe, event)
    assert _posts(fe) == ["got it"]
    again = _restarted(event)
    again._restore_watermarks()
    await again._catchup()
    await _ingest(again)
    again._app.client.conversations_replies.assert_awaited()  # it was read back
    assert _posts(again) == []
    again._on_message.assert_not_called()


async def test_a_restart_during_the_command_runs_it_again(fe, command, tmp_path):
    command("sleep 30")
    event = await _scanned_then(fe, tmp_path)
    await fe._ingest_event(event)
    await asyncio.sleep(0.1)
    for task in list(fe._deliveries.values()):  # the process stops here
        task.cancel()
    command(DONE)
    again = _restarted(event)
    again._restore_watermarks()
    await again._catchup()
    await _ingest(again)
    assert _posts(again) == ["got it"]


async def test_catch_up_during_the_command_neither_repeats_nor_drops_it(
    fe, command, tmp_path
):
    command("sleep 0.5; exit 1")
    event = await _scanned_then(fe, tmp_path)
    await fe._ingest_event(event)
    fe._app.client.conversations_replies = _restarted(
        event
    )._app.client.conversations_replies
    await fe._catchup()
    await _ingest(fe)
    assert (tmp_path / "stdin").read_text().count("thread_ts") == 1
    fe._on_message.assert_awaited_once()


def _eyes(fe: SlackFrontend) -> tuple[int, int]:
    """(times :eyes: were added, times they were removed) on the reply."""
    client = fe._app.client
    return tuple(
        sum(
            c.kwargs["name"] == "eyes" and c.kwargs["timestamp"] == _event()["ts"]
            for c in call.call_args_list
        )
        for call in (client.reactions_add, client.reactions_remove)
    )


async def test_eyes_go_on_at_once_and_come_off_with_the_receipt(fe, command):
    command(f"sleep 0.3; {DONE}")
    await fe._ingest_event(_event())
    await asyncio.sleep(0.1)
    assert _eyes(fe) == (1, 0)
    assert _posts(fe) == []
    await _ingest(fe)
    assert _eyes(fe) == (1, 1)
    assert _posts(fe) == ["got it"]


async def test_delivered_with_the_eyes_to_stay_posts_nothing(fe, command):
    command("""echo '{"eyes_stay": true}'""")
    await _ingest(fe, _event())
    await _ingest(fe, _event())  # a catch-up copy, later
    assert _eyes(fe) == (1, 0)
    assert _posts(fe) == []
    fe._on_message.assert_not_called()


@pytest.mark.parametrize("body", ["exit 1", "sleep 30", "exit 3"])
async def test_the_turn_takes_the_eyes_over_and_removes_them(
    fe, command, monkeypatch, body
):
    monkeypatch.setattr(thread_delivery, "TIMEOUT_S", 0.3)
    command(body)
    await _ingest(fe, _event())
    assert _eyes(fe) == (1, 0)  # still on while the turn waits to start
    call = fe._on_message.call_args
    await fe.notify_start(call.args[0], message=call.kwargs["message"])
    await fe.notify_complete(call.args[0])
    assert _eyes(fe)[1] == 1


async def test_a_reply_held_by_the_limit_keeps_no_eyes(fe, command, monkeypatch):
    monkeypatch.setattr("claude_on_the_fly.slack.reply_soft_limit", lambda: 0)
    command("exit 3")
    await _ingest(fe, _event())
    fe._on_message.assert_not_called()
    assert _eyes(fe) == (1, 1)


async def test_failed_or_hung_reaction_calls_stop_nothing(fe, command, monkeypatch):
    command(DONE)
    fe._app.client.reactions_add.side_effect = RuntimeError("ratelimited")
    fe._app.client.reactions_remove.side_effect = RuntimeError("ratelimited")
    await _ingest(fe, _event())
    assert _posts(fe) == ["got it"]

    async def hang(**_kwargs) -> None:
        await asyncio.sleep(30)

    monkeypatch.setattr(thread_delivery, "EYES_WAIT_S", 0.05)
    fe._app.client.reactions_add.side_effect = hang
    command("exit 1")
    began = time.monotonic()
    await _ingest(fe, _event(ts="1000000101.000100"))
    assert time.monotonic() - began < 2
    fe._on_message.assert_awaited_once()


async def test_a_turn_that_could_not_start_keeps_no_eyes(fe, command):
    command("exit 1")
    fe._on_message.side_effect = RuntimeError("no")
    await _ingest(fe, _event())
    assert _eyes(fe) == (1, 1)


async def test_a_stop_after_the_delivery_does_not_run_it_again(fe, command):
    async def hang(**_kwargs) -> None:
        await asyncio.sleep(30)

    fe._app.client.reactions_add.side_effect = hang
    command(DONE)
    await fe._ingest_event(_event())
    await asyncio.sleep(0.3)  # delivered; still waiting for the reaction call
    for task in list(fe._deliveries.values()):  # the process stops here
        task.cancel()
    again = _make()
    await _ingest(again, _event())
    assert _posts(again) == []
    again._on_message.assert_not_called()


async def test_off_the_owner_list_is_not_asked_about(fe, monkeypatch, caplog):
    monkeypatch.setenv(thread_delivery.COMMAND_SETTING, "")
    monkeypatch.setenv("SLACK_OWNER_SENDER_IDS", "")
    await _ingest(fe, _event())
    fe._on_message.assert_awaited_once()
    assert "nobody is owner" not in caplog.text
