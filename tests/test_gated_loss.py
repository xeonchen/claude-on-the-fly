"""Ways the reply gate's held messages used to be lost or misread (ticket bef4).

- A Continue replay that raised on one message lost every later one
  (1db4 Critic r3 LOW-4).
- Evicting a thread past the session cap dropped the owner's held messages
  without a trace (1db4 Critic r3 LOW-3).
- A held `$job …` typed while the job trigger was off ran as a job once it was
  replayed under a trigger that was on (1db4 Critic r2/r3 LOW-D).
"""

from __future__ import annotations

import contextlib
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_on_the_fly import slack as slack_mod
from claude_on_the_fly.slack import SlackFrontend, _session_key

OWNER = "UOWNER"
OTHER = "UOTHER"
# Recent, so the failed-event store (24-hour window) keeps them.
_NOW = int(time.time())
ROOT = f"{_NOW}.000000"


def _ts(n: int) -> str:
    return f"{_NOW}.{n:06d}"


@pytest.fixture
def frontend():
    with patch("claude_on_the_fly.slack.AsyncApp") as mock_app_cls:
        mock_app = MagicMock()
        mock_app.client = MagicMock()
        mock_app.client.chat_postMessage = AsyncMock()
        mock_app.client.chat_postEphemeral = AsyncMock(return_value={"ok": True})
        mock_app.client.reactions_add = AsyncMock()
        mock_app.client.reactions_remove = AsyncMock()
        mock_app.client.users_info = AsyncMock(
            return_value={"user": {"name": "testuser"}}
        )
        mock_app.client.conversations_info = AsyncMock(
            return_value={
                "channel": {"name": "general", "is_mpim": False, "is_private": False}
            }
        )
        mock_app.client.conversations_members = AsyncMock()
        mock_app.client.conversations_replies = AsyncMock(
            return_value={"messages": []}
        )
        mock_app.client.conversations_history = AsyncMock(
            return_value={"messages": []}
        )
        mock_app_cls.return_value = mock_app
        fe = SlackFrontend(
            "xapp-tok",
            "xoxp-tok",
            "U_SELF",
            allowed_user_ids={OWNER, OTHER},
            owner_sender_ids={OWNER},
            job_command="",
        )
        fe._on_message = AsyncMock()
        fe._delete_ephemeral = AsyncMock()
        yield fe


def _dm(ts: str, text: str, user: str = OWNER, thread_ts: str = ROOT) -> dict:
    return {
        "ts": ts,
        "text": text,
        "channel": "D1",
        "channel_type": "im",
        "user": user,
        "thread_ts": thread_ts,
    }


def _tap(value: str = f"D1|{ROOT}", user: str = OWNER) -> dict:
    return {
        "user": {"id": user, "name": "hoss"},
        "channel": {"id": "D1"},
        "response_url": "https://hooks.slack.test/actions/1",
        "actions": [{"action_id": slack_mod.CONTINUE_ACTION_ID, "value": value}],
    }


def _raising_on(frontend, bad_ts: str):
    """Patch `_process_event` so one ts raises and the rest run for real."""
    real = frontend._process_event
    seen: list[str] = []

    async def process(event, **kwargs):
        seen.append(str(event.get("ts")))
        if event.get("ts") == bad_ts:
            raise RuntimeError("handler bug")
        await real(event, **kwargs)

    frontend._process_event = process
    return seen


# --- criterion 1: one raising replay loses nothing after it -----------------


async def test_a_raising_replay_does_not_lose_the_later_messages(frontend):
    session_id = _session_key("D1", ROOT)
    events = [_dm(_ts(1), "one"), _dm(_ts(2), "two"), _dm(_ts(3), "three")]
    seen = _raising_on(frontend, _ts(2))

    await frontend._replay_gated(session_id, "D1", events)

    # Every popped event was handled: the third still reached the handler.
    assert seen == [_ts(1), _ts(2), _ts(3)]
    assert frontend._on_message.await_count == 2
    # The one that raised is in the bridge's failed-event store, for the next
    # catch-up, and the ones that ran are not.
    stored = [e["ts"] for e in frontend._failed_events.pending()]
    assert stored == [_ts(2)]


async def test_a_raising_replay_via_the_button_still_finishes_the_tap(frontend):
    session_id = _session_key("D1", ROOT)
    frontend._gated_msgs[session_id] = [_dm(_ts(1), "one"), _dm(_ts(2), "two")]
    seen = _raising_on(frontend, _ts(1))

    await frontend._on_continue_action(_tap())

    assert seen == [_ts(1), _ts(2)]
    frontend._on_message.assert_awaited_once()
    assert [e["ts"] for e in frontend._failed_events.pending()] == [_ts(1)]
    frontend._delete_ephemeral.assert_awaited_once()


async def test_a_raising_replay_is_logged(frontend, caplog):
    session_id = _session_key("D1", ROOT)
    _raising_on(frontend, _ts(1))

    with caplog.at_level(logging.ERROR, logger="claude_on_the_fly.slack"):
        await frontend._replay_gated(session_id, "D1", [_dm(_ts(1), "one")])

    assert any(
        _ts(1) in r.getMessage() and r.levelno >= logging.ERROR
        for r in caplog.records
    )


# --- criterion 2: eviction keeps the owner's held messages --------------------


def _evict(frontend, session_id: int) -> None:
    """Push `session_id` out of the LRU with a cap of one."""
    frontend._sessions[session_id] = ("D1", ROOT)
    with patch("claude_on_the_fly.slack.session_cap", lambda: 1):
        frontend._remember_session(_session_key("D1", "900.0"), "D1", "900.0")
    assert session_id not in frontend._sessions


async def test_eviction_carries_the_owners_held_messages_to_the_button(frontend):
    session_id = _session_key("D1", ROOT)
    held = [_dm(_ts(1), "owner one"), _dm(_ts(2), "owner two")]
    frontend._gated_msgs[session_id] = list(held)

    _evict(frontend, session_id)

    assert frontend._gated_msgs[session_id] == held
    # The card's button routes by channel and thread, so the press after the
    # eviction still finds the backlog and runs it.
    frontend._ingest_event = AsyncMock()
    await frontend._on_continue_action(_tap())
    replayed = [c.args[0]["ts"] for c in frontend._ingest_event.await_args_list]
    assert replayed == [_ts(1), _ts(2)]


async def test_eviction_keeps_only_the_owners_messages_and_says_what_went(
    frontend, caplog
):
    session_id = _session_key("D1", ROOT)
    frontend._gated_msgs[session_id] = [
        _dm(_ts(1), "owner", user=OWNER),
        _dm(_ts(2), "someone else", user=OTHER),
    ]

    with caplog.at_level(logging.WARNING, logger="claude_on_the_fly.slack"):
        _evict(frontend, session_id)

    assert [e["ts"] for e in frontend._gated_msgs[session_id]] == [_ts(1)]
    assert any(_ts(2) in r.getMessage() for r in caplog.records)


async def test_eviction_keeps_the_owners_pending_notice(frontend, monkeypatch):
    """The card is how the owner learns the thread stopped. Cancelling it with
    the session would leave the carried messages with no button to run them."""
    monkeypatch.setattr(slack_mod, "reply_limit_notice_seconds", lambda: 0)
    session_id = _session_key("D1", ROOT)
    frontend._reply_counts[session_id] = slack_mod.DEFAULT_REPLY_SOFT_LIMIT

    await frontend._ingest_event(_dm(_ts(1), "held"))
    pending = frontend._gate_notices[session_id]
    _evict(frontend, session_id)
    await pending

    assert not pending.cancelled()
    assert frontend._app.client.chat_postEphemeral.await_args.kwargs["user"] == OWNER
    assert [e["ts"] for e in frontend._gated_msgs[session_id]] == [_ts(1)]


# --- criterion 4 (LOW-D): a held message never starts a job ------------------


def _job_on(frontend) -> MagicMock:
    frontend._job_command = "$job"
    frontend._job_queue = MagicMock()
    return frontend._job_queue


async def test_a_held_job_trigger_replays_as_text_not_a_job(frontend):
    queue = _job_on(frontend)
    session_id = _session_key("D1", ROOT)

    await frontend._replay_gated(session_id, "D1", [_dm(_ts(1), "$job do it")])

    queue.enqueue.assert_not_called()
    frontend._on_message.assert_awaited_once()


async def test_a_held_job_trigger_kept_after_a_failure_never_runs_as_a_job(
    frontend,
):
    """The in-memory backlog dies with the process, and the trigger is fixed
    at construction, so the reachable route is the failed-event store: a
    replay that raised is kept on disk and replayed after a restart that may
    have switched the trigger on."""
    session_id = _session_key("D1", ROOT)
    real = frontend._process_event
    _raising_on(frontend, _ts(1))
    with contextlib.suppress(RuntimeError):
        await frontend._replay_gated(session_id, "D1", [_dm(_ts(1), "$job do it")])
    assert [e["ts"] for e in frontend._failed_events.pending()] == [_ts(1)]

    frontend._process_event = real
    queue = _job_on(frontend)
    await frontend._replay_failed_events()

    queue.enqueue.assert_not_called()
    frontend._on_message.assert_awaited_once()


# --- Critic r1 MED: after eviction, new owner messages queue behind the kept --


async def test_after_eviction_a_new_owner_message_waits_behind_the_held_one(
    frontend, monkeypatch
):
    """The owner's "deploy X" is held, the thread is evicted, and the owner
    types again. The new message must not run ahead of the held one: it is
    held too, and Continue replays both in the order they were typed."""
    monkeypatch.setattr(slack_mod, "reply_limit_notice_seconds", lambda: 0)
    session_id = _session_key("D1", ROOT)
    frontend._reply_counts[session_id] = slack_mod.reply_soft_limit()

    await frontend._ingest_event(_dm(_ts(1), "deploy X"))
    assert [e["ts"] for e in frontend._gated_msgs[session_id]] == [_ts(1)]
    _evict(frontend, session_id)

    await frontend._ingest_event(_dm(_ts(2), "and then Y"))

    frontend._on_message.assert_not_awaited()
    assert [e["ts"] for e in frontend._gated_msgs[session_id]] == [_ts(1), _ts(2)]

    await frontend._on_continue_action(_tap())

    texts = [c.args[1] for c in frontend._on_message.await_args_list]
    assert len(texts) == 2
    assert "deploy X" in texts[0] and "and then Y" in texts[1]


# --- Critic r1 LOW-2: a held message kept as failed is not aged out ---------


def test_a_stored_held_message_outlives_the_age_window(tmp_path):
    from claude_on_the_fly.slack_failed_events import FailedSlackEvents

    store = FailedSlackEvents(tmp_path / "f.json")
    held = {
        "channel": "D1",
        "ts": "1000.000100",
        "text": "deploy X",
        slack_mod.GATED_REPLAY_MARK: True,
    }
    plain = {"channel": "D1", "ts": "1000.000200", "text": "other"}
    store.record_failure(held)
    store.record_failure(plain)

    two_days = 1000 + 2 * 24 * 3600
    assert [e["ts"] for e in store.pending(now=two_days)] == ["1000.000100"]
    # Still there after a restart reads the file back.
    again = FailedSlackEvents(tmp_path / "f.json")
    assert [e["ts"] for e in again.pending(now=two_days)] == ["1000.000100"]
