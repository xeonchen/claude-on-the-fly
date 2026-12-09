"""Catch-up finds a message addressed to the bot in a conversation it never saw.

A sender the allowlist skips returned before any catch-up position was
recorded, and catch-up only walks the positions it holds. So when such a
sender DMed or mentioned the bot while the bridge was down, in a conversation
the bridge had no position for, the message was never fetched, and the direct
forward to the operator, which runs before the sender filters, never ran for
it.

Two parts close that, and each has tests here:

- a message the direct forward hands over records a catch-up position, whoever
  sent it, so a later outage in that conversation or thread is read back;
- catch-up also lists the DMs and group DMs the bot is in and reads the ones it
  holds no position for from their read-through.

A DM's read-through is where catch-up last read it through, and only a span
catch-up read whole moves it; a live message moves only the position. Every DM
and DM thread is read from the earlier of the two (never older than the 24 h
window), so a read that did not happen is not hidden by a live message after
it. Before any read, the read-through is the newest position on record.

In a DM or group DM, catch-up also reads the replies under each top-level
message it reads that has replies, so a reply sent while the bridge was down
under such a message is read back even when no thread position was recorded.
Not read back, known gaps: a reply in a DM thread with no thread position
under a root older than where catch-up reads that DM from; a reply in a room
thread with no thread position; a first mention in a room the bridge holds no
position for; each sent while the bridge is down.

Every read stops at the moment the scan began; what comes later arrives live.
A message already handed to the forward is not handed over again.

Neither admits the sender: the replayed message still meets the sender filters,
so a skipped sender gets no turn, no reply and no post.

Every id and timestamp here is a placeholder.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from slack_sdk.errors import SlackApiError

from claude_on_the_fly import direct_forward
from claude_on_the_fly import slack as slack_mod
from claude_on_the_fly.slack import SlackFrontend
from claude_on_the_fly.slack_watermarks import DmReadThrough, SlackWatermarks

OWN = "U0SELF"
STRANGER = "U0STRANGER"  # on no list at all
ALLOWED = "U0ALLOWED"
SILENT = "U0SILENT"  # allowed, replies withheld
OWNER = "U0OWNER"
KNOWN_DM = "D0KNOWN"
NEW_DM = "D0NEWDM"
NEW_MPIM = "G0NEWMPIM"
OTHER_DM = "D0OTHERDM"
BUSY_DM = "D0BUSYDM"
ROOM = "C0ROOM"
POSTING_METHODS = ("chat_postMessage", "chat_postEphemeral", "files_upload_v2")


def _ts(seconds_ago: float) -> str:
    return f"{time.time() - seconds_ago:.6f}"


def _make() -> SlackFrontend:
    with patch("claude_on_the_fly.slack.AsyncApp") as mock_app_cls:
        app = MagicMock()
        app.client = MagicMock()
        app.client.users_info = AsyncMock(return_value={"user": {"name": "someone"}})
        app.client.conversations_info = AsyncMock(
            return_value={"channel": {"is_im": True}}
        )
        app.client.conversations_history = AsyncMock(return_value={"messages": []})
        app.client.conversations_replies = AsyncMock(return_value={"messages": []})
        app.client.users_conversations = AsyncMock(return_value={"channels": []})
        for name in POSTING_METHODS:
            setattr(app.client, name, AsyncMock(return_value={"ok": True, "ts": "9.9"}))
        mock_app_cls.return_value = app
        fe = SlackFrontend(
            "xapp-placeholder",
            "xoxb-placeholder",
            OWN,
            allowed_user_ids={ALLOWED, SILENT, OWNER},
            silent_sender_ids={SILENT},
        )
    fe._on_message = AsyncMock()
    return fe


@pytest.fixture
def fe() -> SlackFrontend:
    return _make()


@pytest.fixture
def forwarded(monkeypatch) -> list[dict]:
    """Forwarding on, with the command replaced by a recorder."""
    monkeypatch.setenv(direct_forward.COMMAND_SETTING, "forward-cmd")
    monkeypatch.setenv(direct_forward.SKIP_SENDERS_SETTING, OWNER)
    calls: list[dict] = []

    async def record(command: str, payload: dict) -> int:
        calls.append(payload)
        return 0

    monkeypatch.setattr(direct_forward, "run", record)
    return calls


async def _drain(fe: SlackFrontend) -> None:
    while fe._forward_tasks:
        await asyncio.gather(*list(fe._forward_tasks), return_exceptions=True)
        # A finished task leaves the set by its done callback, which the loop
        # runs on a later pass; without this the loop can spin on it.
        await asyncio.sleep(0)


def _watermark_file() -> SlackWatermarks:
    return SlackWatermarks(slack_mod.DATA_DIR / "state" / "slack.watermarks.json")


def _history(by_channel: dict[str, list[dict]]):
    async def history(*, channel: str, **_kwargs) -> dict:
        return {"messages": list(by_channel.get(channel, []))}

    return history


def _slack_history(
    by_channel: dict[str, list[dict]], *, fail_once: frozenset[str] = frozenset()
):
    """`conversations.history` as Slack answers it: only messages after
    `oldest`, newest first, yielding to the loop as a real call does. A channel
    in `fail_once` raises on its first call only."""
    failed: set[str] = set()

    async def history(*, channel: str, oldest: str = "0", **_kwargs) -> dict:
        await asyncio.sleep(0)
        if channel in fail_once and channel not in failed:
            failed.add(channel)
            raise Exception("network")
        newer = [
            m for m in by_channel.get(channel, []) if float(m["ts"]) > float(oldest)
        ]
        return {"messages": sorted(newer, key=lambda m: float(m["ts"]), reverse=True)}

    return history


def _oldest_read(fe: SlackFrontend, channel: str) -> list[str]:
    return [
        c.kwargs["oldest"]
        for c in fe._app.client.conversations_history.await_args_list
        if c.kwargs["channel"] == channel
    ]


def _assert_nothing_posted(fe: SlackFrontend) -> None:
    for name in POSTING_METHODS:
        getattr(fe._app.client, name).assert_not_awaited()


def _bot_dms(*rows: dict) -> dict:
    return {"channels": list(rows), "response_metadata": {"next_cursor": ""}}


# ---------------------------------------------------------------------------
# The defect: a conversation with no recorded position
# ---------------------------------------------------------------------------


class TestUnseenConversation:
    async def test_dm_never_seen_is_read_on_restart_and_forwarded(self, fe, forwarded):
        """The reproduction. The bridge had a position for some other DM only;
        a stranger opened a new DM with the bot while it was down."""
        last_seen = _ts(600)
        _watermark_file().record(KNOWN_DM, last_seen, "im")
        missed = _ts(60)
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": KNOWN_DM, "is_im": True}, {"id": NEW_DM, "is_im": True}
        )
        fe._app.client.conversations_history.side_effect = _history(
            {NEW_DM: [{"ts": missed, "text": "hi, are you there", "user": STRANGER}]}
        )

        await fe._on_hello({}, None)
        await _drain(fe)

        assert [p["text"] for p in forwarded] == ["hi, are you there"]
        assert forwarded[0]["replayed"] is True
        # Read from the newest position on record, not from the start of time.
        new_dm_calls = [
            c
            for c in fe._app.client.conversations_history.await_args_list
            if c.kwargs["channel"] == NEW_DM
        ]
        assert [c.kwargs["oldest"] for c in new_dm_calls] == [last_seen]

    async def test_group_dm_never_seen_is_read_on_reconnect(self, fe, forwarded):
        """The Socket Mode reconnect path, and a group DM."""
        fe._connected_once = True
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_MPIM, "is_mpim": True}
        )
        fe._app.client.conversations_info.return_value = {"channel": {"is_mpim": True}}
        fe._app.client.conversations_history.side_effect = _history(
            {NEW_MPIM: [{"ts": _ts(30), "text": "quick q", "user": STRANGER}]}
        )

        await fe._on_hello({}, None)
        await _drain(fe)

        assert [p["text"] for p in forwarded] == ["quick q"]

    async def test_read_starts_no_earlier_than_the_newest_position(self, fe, forwarded):
        """What the bridge saw before its newest position was seen live and
        already forwarded then; reading from there forwards nothing twice."""
        newest = _ts(300)
        fe._record_watermark(KNOWN_DM, _ts(900), "im")
        fe._record_watermark(ROOM, newest, "channel")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )

        await fe._catchup()

        new_dm_calls = [
            c
            for c in fe._app.client.conversations_history.await_args_list
            if c.kwargs["channel"] == NEW_DM
        ]
        assert [c.kwargs["oldest"] for c in new_dm_calls] == [newest]

    async def test_live_event_during_the_scan_does_not_move_the_floor(
        self, fe, forwarded
    ):
        """A live message elsewhere, landing while catch-up awaits Slack, is
        newer than what the outage missed in the unseen DM."""
        last_seen = _ts(600)
        fe._record_watermark(KNOWN_DM, last_seen, "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )

        async def live_event_meanwhile() -> None:
            fe._record_watermark(ROOM, _ts(1), "channel")

        with patch.object(fe, "_replay_failed_events", live_event_meanwhile):
            await fe._catchup()

        (call,) = [
            c
            for c in fe._app.client.conversations_history.await_args_list
            if c.kwargs["channel"] == NEW_DM
        ]
        assert call.kwargs["oldest"] == last_seen

    async def test_read_starts_no_earlier_than_the_24h_window(self, fe, forwarded):
        """A newest position older than the window does not widen the read."""
        fe._watermarks.record(KNOWN_DM, _ts(3 * 24 * 3600), "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )

        before = time.time()
        await fe._catchup()

        (call,) = [
            c
            for c in fe._app.client.conversations_history.await_args_list
            if c.kwargs["channel"] == NEW_DM
        ]
        floor = before - slack_mod.DEFAULT_MAX_AGE_SECONDS
        assert float(call.kwargs["oldest"]) >= floor - 1

    async def test_no_position_on_record_reads_no_dm(self, fe, forwarded):
        """With nothing on record there is no evidence of when the bridge was
        last up, so it does not replay a day of every DM (a fresh install)."""
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )

        await fe._catchup()

        fe._app.client.users_conversations.assert_not_awaited()
        fe._app.client.conversations_history.assert_not_awaited()

    async def test_listing_failure_leaves_the_known_positions_read(self, fe, forwarded):
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.side_effect = Exception("network")

        await fe._catchup()

        channels = [
            c.kwargs["channel"]
            for c in fe._app.client.conversations_history.await_args_list
        ]
        assert channels == [KNOWN_DM]

    async def test_a_dm_already_held_is_not_read_twice(self, fe, forwarded):
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": KNOWN_DM, "is_im": True}
        )

        await fe._catchup()

        channels = [
            c.kwargs["channel"]
            for c in fe._app.client.conversations_history.await_args_list
        ]
        assert channels == [KNOWN_DM]

    async def test_listing_pages_through(self, fe, forwarded):
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.side_effect = [
            {
                "channels": [{"id": NEW_DM, "is_im": True}],
                "response_metadata": {"next_cursor": "page2"},
            },
            _bot_dms({"id": NEW_MPIM, "is_mpim": True}),
        ]

        await fe._catchup()

        channels = {
            c.kwargs["channel"]
            for c in fe._app.client.conversations_history.await_args_list
        }
        assert channels == {KNOWN_DM, NEW_DM, NEW_MPIM}
        assert fe._channel_types[NEW_MPIM] == "mpim"


# ---------------------------------------------------------------------------
# A forwarded message records a catch-up position, whoever sent it
# ---------------------------------------------------------------------------


class TestPositionForForwardedMessages:
    async def test_stranger_mention_records_the_room(self, fe, forwarded):
        ts = _ts(10)
        await fe._ingest_event(
            {
                "ts": ts,
                "channel": ROOM,
                "channel_type": "channel",
                "user": STRANGER,
                "text": f"<@{OWN}> can you look",
            }
        )
        await _drain(fe)

        assert len(forwarded) == 1
        assert fe._active_channels.get(ROOM) == ts
        assert any(e.channel == ROOM for e in _watermark_file().recent())

    async def test_reply_in_a_strangers_dm_thread_is_read_back(self, fe, forwarded):
        """A thread reply is invisible to the history call, so the DM listing
        alone cannot find it: the position recorded live is what does."""
        root = _ts(600)
        await fe._ingest_event(
            {
                "ts": root,
                "thread_ts": root,
                "channel": NEW_DM,
                "channel_type": "im",
                "user": STRANGER,
                "text": "first",
            }
        )
        reply = _ts(500)
        await fe._ingest_event(
            {
                "ts": reply,
                "thread_ts": root,
                "channel": NEW_DM,
                "channel_type": "im",
                "user": STRANGER,
                "text": "second",
            }
        )
        await _drain(fe)
        assert fe._active_threads.get((NEW_DM, root)) == reply
        forwarded.clear()

        missed = _ts(60)
        fe._app.client.conversations_replies.return_value = {
            "messages": [
                {"ts": root, "text": "first", "user": STRANGER},
                {
                    "ts": missed,
                    "thread_ts": root,
                    "text": "while you were out",
                    "user": STRANGER,
                },
            ]
        }
        fe._connected_once = True
        await fe._on_hello({}, None)
        await _drain(fe)

        assert [p["text"] for p in forwarded] == ["while you were out"]

    async def test_no_position_when_forwarding_is_off(self, fe, monkeypatch):
        monkeypatch.delenv(direct_forward.COMMAND_SETTING, raising=False)
        await fe._ingest_event(
            {
                "ts": _ts(10),
                "channel": NEW_DM,
                "channel_type": "im",
                "user": STRANGER,
                "text": "hello",
            }
        )
        await _drain(fe)

        assert NEW_DM not in fe._active_channels

    async def test_no_position_for_a_dm_the_bot_is_not_in(self, fe, forwarded):
        """Under a bot token the app also hears the authorizing user's own DMs
        with others; those are not the bot's, and are not recorded."""
        fe._app.client.conversations_info.return_value = {
            "channel": {"is_channel": True}
        }
        await fe._ingest_event(
            {
                "ts": _ts(10),
                "channel": NEW_DM,
                "channel_type": "im",
                "user": STRANGER,
                "text": "hello",
            }
        )
        await _drain(fe)

        assert forwarded == []
        assert NEW_DM not in fe._active_channels


# ---------------------------------------------------------------------------
# What must not change
# ---------------------------------------------------------------------------


class TestSkippedSenderStaysSkipped:
    async def test_caught_up_stranger_gets_no_turn_reply_or_post(self, fe, forwarded):
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        missed = _ts(60)
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )
        fe._app.client.conversations_history.side_effect = _history(
            {NEW_DM: [{"ts": missed, "text": "do this for me", "user": STRANGER}]}
        )

        await fe._catchup()
        await _drain(fe)

        assert len(forwarded) == 1
        fe._on_message.assert_not_awaited()
        _assert_nothing_posted(fe)
        assert missed not in fe._processed_ts
        assert STRANGER not in fe._allowed_user_ids
        assert not fe._sessions

    async def test_live_stranger_gets_no_turn_reply_or_post(self, fe, forwarded):
        await fe._ingest_event(
            {
                "ts": _ts(10),
                "channel": NEW_DM,
                "channel_type": "im",
                "user": STRANGER,
                "text": "do this for me",
            }
        )
        await _drain(fe)

        assert len(forwarded) == 1
        fe._on_message.assert_not_awaited()
        _assert_nothing_posted(fe)
        assert STRANGER not in fe._allowed_user_ids


class TestSilencedSenderStaysSilenced:
    async def test_caught_up_silenced_sender_posts_nothing(self, fe, forwarded):
        """A silenced sender's message found by the DM listing runs its turn
        with the reply withheld, as a live one does (ticket a4e0)."""
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        missed = _ts(60)
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )
        fe._app.client.conversations_history.side_effect = _history(
            {NEW_DM: [{"ts": missed, "text": "status ping", "user": SILENT}]}
        )

        await fe._catchup()
        await _drain(fe)

        fe._on_message.assert_awaited_once()
        session_id = fe._on_message.await_args.args[0]
        assert list(fe._pending_reply_suppressed[session_id]) == [True]
        _assert_nothing_posted(fe)


class TestChannelChatterIsNotForwarded:
    async def test_live_chatter_records_nothing_and_forwards_nothing(
        self, fe, forwarded
    ):
        await fe._ingest_event(
            {
                "ts": _ts(10),
                "channel": ROOM,
                "channel_type": "channel",
                "user": STRANGER,
                "text": "lunch anyone?",
            }
        )
        await _drain(fe)

        assert forwarded == []
        assert ROOM not in fe._active_channels
        assert len(_watermark_file()) == 0

    async def test_caught_up_chatter_is_not_forwarded(self, fe, forwarded):
        """A room the bridge holds a position for is read back whole; only the
        mention in it is forwarded."""
        fe._record_watermark(ROOM, _ts(600), "channel")
        fe._app.client.conversations_history.side_effect = _history(
            {
                ROOM: [
                    {"ts": _ts(90), "text": "lunch anyone?", "user": STRANGER},
                    {"ts": _ts(80), "text": "sure", "user": ALLOWED},
                    {"ts": _ts(70), "text": f"<@{OWN}> help", "user": STRANGER},
                ]
            }
        )

        await fe._catchup()
        await _drain(fe)

        assert [p["text"] for p in forwarded] == [f"<@{OWN}> help"]
        fe._on_message.assert_not_awaited()
        _assert_nothing_posted(fe)

    async def test_listing_asks_for_dms_and_group_dms_only(self, fe, forwarded):
        """Channels the bot is in are not listed: reading every one of them on
        each reconnect is what the listing stays clear of."""
        fe._record_watermark(KNOWN_DM, _ts(600), "im")

        await fe._catchup()

        (call,) = fe._app.client.users_conversations.await_args_list
        assert call.kwargs["types"] == "im,mpim"


# ---------------------------------------------------------------------------
# A pass over unseen DMs that does not finish loses nothing (290f r1, HIGH-1)
# ---------------------------------------------------------------------------


async def _two_hellos_apart(fe: SlackFrontend) -> None:
    """A start, then a reconnect after a second outage."""
    await fe._on_hello({}, None)
    await _drain(fe)
    await fe._on_hello({}, None)
    await _drain(fe)


class TestUnfinishedUnseenPass:
    async def test_cap_hit_with_an_unseen_dm_pending(self, fe, forwarded, monkeypatch):
        """The cap stops the scan in one unseen DM; the next one, whose message
        is older than everything the scan did read, is read on the next hello."""
        monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 2)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": BUSY_DM, "is_im": True}, {"id": NEW_DM, "is_im": True}
        )
        busy = [
            {"ts": _ts(300 - i), "text": f"busy {i}", "user": STRANGER}
            for i in range(3)
        ]
        waiting = {"ts": _ts(400), "text": "still waiting", "user": STRANGER}
        fe._app.client.conversations_history.side_effect = _slack_history(
            {BUSY_DM: busy, NEW_DM: [waiting]}
        )

        await _two_hellos_apart(fe)

        texts = [p["text"] for p in forwarded]
        assert texts.count("still waiting") == 1
        assert sorted(t for t in texts if t.startswith("busy")) == [
            "busy 0",
            "busy 1",
            "busy 2",
        ]

    async def test_listing_failure(self, fe, forwarded):
        """The listing fails while a known DM moves the newest position past
        the unseen DM's message; the next hello still reads it."""
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.side_effect = [
            Exception("network"),
            _bot_dms({"id": KNOWN_DM, "is_im": True}, {"id": NEW_DM, "is_im": True}),
        ]
        fe._app.client.conversations_history.side_effect = _slack_history(
            {
                KNOWN_DM: [{"ts": _ts(200), "text": "in a known dm", "user": STRANGER}],
                NEW_DM: [{"ts": _ts(400), "text": "still waiting", "user": STRANGER}],
            }
        )

        await _two_hellos_apart(fe)

        assert [p["text"] for p in forwarded].count("still waiting") == 1

    async def test_one_dm_fetch_failure(self, fe, forwarded):
        """One unseen DM's read fails while another moves the newest position
        past its message; the next hello still reads it."""
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}, {"id": OTHER_DM, "is_im": True}
        )
        fe._app.client.conversations_history.side_effect = _slack_history(
            {
                NEW_DM: [{"ts": _ts(400), "text": "still waiting", "user": STRANGER}],
                OTHER_DM: [{"ts": _ts(200), "text": "other", "user": STRANGER}],
            },
            fail_once=frozenset({NEW_DM}),
        )

        await _two_hellos_apart(fe)

        texts = [p["text"] for p in forwarded]
        assert texts.count("still waiting") == 1
        assert texts.count("other") == 1

    async def test_a_finished_pass_moves_the_floor(self, fe, forwarded):
        """A pass that read every unseen DM leaves a marker: the next one
        starts from where that pass began, not from an older position."""
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )

        before_first = time.time()
        await fe._catchup()
        await fe._catchup()

        first, second = _oldest_read(fe, NEW_DM)
        assert float(first) < before_first
        assert float(second) >= before_first - 1e-3

    async def test_the_marker_survives_a_restart(self, fe, forwarded):
        """The marker is on disk beside the positions: a new process reads an
        unseen DM from it, not from the newest position."""
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )
        before_first = time.time()
        await fe._catchup()

        restarted = _make()
        restarted._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )
        await restarted._on_hello({}, None)

        (oldest,) = _oldest_read(restarted, NEW_DM)
        assert float(oldest) >= before_first - 1e-3

    async def test_a_fresh_install_reads_dms_from_its_first_scan_on(
        self, fe, forwarded
    ):
        """Nothing on record: the first scan still reads no DM, but a stranger
        who writes during the next outage is read back."""
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )
        await fe._catchup()
        fe._app.client.conversations_history.assert_not_awaited()

        # Sent between the two scans: a read stops where its scan began.
        missed = {"ts": _ts(0), "text": "after the first scan", "user": STRANGER}
        fe._app.client.conversations_history.side_effect = _slack_history(
            {NEW_DM: [missed]}
        )
        await fe._catchup()
        await _drain(fe)

        assert [p["text"] for p in forwarded] == ["after the first scan"]


# ---------------------------------------------------------------------------
# A forwarded top-level DM records its thread (290f r1, MED-2)
# ---------------------------------------------------------------------------


class TestThreadUnderAForwardedDm:
    async def test_reply_during_an_outage_is_read_back(self, fe, forwarded):
        """No live reply ever recorded the thread: the forward of its top-level
        message did."""
        root = _ts(600)
        await fe._ingest_event(
            {
                "ts": root,
                "channel": NEW_DM,
                "channel_type": "im",
                "user": STRANGER,
                "text": "first",
            }
        )
        await _drain(fe)
        assert [p["text"] for p in forwarded] == ["first"]
        forwarded.clear()

        fe._app.client.conversations_replies.return_value = {
            "messages": [
                {"ts": root, "text": "first", "user": STRANGER},
                {
                    "ts": _ts(60),
                    "thread_ts": root,
                    "parent_user_id": STRANGER,
                    "text": "under my first message",
                    "user": STRANGER,
                },
            ]
        }
        fe._connected_once = True
        await fe._on_hello({}, None)
        await _drain(fe)

        assert [p["text"] for p in forwarded] == ["under my first message"]

    async def test_a_channel_mention_records_no_thread(self, fe, forwarded):
        """Channels stay as they were: the room only."""
        ts = _ts(10)
        await fe._ingest_event(
            {
                "ts": ts,
                "channel": ROOM,
                "channel_type": "channel",
                "user": STRANGER,
                "text": f"<@{OWN}> can you look",
            }
        )
        await _drain(fe)

        assert fe._active_channels.get(ROOM) == ts
        assert (ROOM, ts) not in fe._active_threads


# ---------------------------------------------------------------------------
# One scan at a time; an empty read is not read again (290f r1, MED-3)
# ---------------------------------------------------------------------------


async def _await_hellos(fe: SlackFrontend) -> None:
    while True:
        task = fe._hello_task
        await task
        if fe._hello_task is task:
            break
    await _drain(fe)


class TestOneScanAtATime:
    async def test_two_hellos_in_quick_succession_forward_once(self, fe, forwarded):
        fe._connected_once = True
        fe._record_watermark(KNOWN_DM, _ts(600), "im")

        async def listing(**_kwargs) -> dict:
            await asyncio.sleep(0)
            return _bot_dms({"id": NEW_DM, "is_im": True})

        fe._app.client.users_conversations.side_effect = listing
        fe._app.client.conversations_history.side_effect = _slack_history(
            {NEW_DM: [{"ts": _ts(60), "text": "hello?", "user": STRANGER}]}
        )

        await fe._on_socket_message(None, {"type": "hello"}, "")
        await fe._on_socket_message(None, {"type": "hello"}, "")
        await _await_hellos(fe)

        assert [p["text"] for p in forwarded] == ["hello?"]

    async def test_a_hello_during_a_scan_still_gets_a_scan(self, fe, forwarded):
        """The second hello does not start a scan of its own while one runs,
        but one more runs after it: a message that landed after the running
        scan read its DM is not left behind."""
        fe._connected_once = True
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}
        )
        landed: list[dict] = []

        async def history(*, channel: str, oldest: str = "0", **_kwargs) -> dict:
            await asyncio.sleep(0)
            if channel != NEW_DM:
                return {"messages": []}
            if not landed:
                # Read, then the connection drops and comes back; a message
                # lands in that gap.
                landed.append({"ts": _ts(0), "text": "in the gap", "user": STRANGER})
                await fe._on_socket_message(None, {"type": "hello"}, "")
                return {"messages": []}
            return {"messages": [m for m in landed if float(m["ts"]) > float(oldest)]}

        fe._app.client.conversations_history.side_effect = history

        await fe._on_socket_message(None, {"type": "hello"}, "")
        await _await_hellos(fe)

        assert [p["text"] for p in forwarded] == ["in the gap"]

    async def test_an_empty_read_is_not_read_again_after_an_unfinished_pass(
        self, fe, forwarded
    ):
        """One DM's read fails, so the pass does not finish and the marker
        stays. The DM read empty is read next time from where the first pass
        began; the failed one from the old floor."""
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._app.client.users_conversations.return_value = _bot_dms(
            {"id": NEW_DM, "is_im": True}, {"id": BUSY_DM, "is_im": True}
        )
        fe._app.client.conversations_history.side_effect = _slack_history(
            {}, fail_once=frozenset({BUSY_DM})
        )

        before_first = time.time()
        await fe._catchup()
        await fe._catchup()

        new_first, new_second = _oldest_read(fe, NEW_DM)
        assert float(new_first) < before_first
        assert float(new_second) >= before_first - 1e-3
        busy_first, busy_second = _oldest_read(fe, BUSY_DM)
        assert busy_second == busy_first


# ---------------------------------------------------------------------------
# The targets are taken before the first await (290f r1, LOW-5)
# ---------------------------------------------------------------------------


class TestTargetsTakenBeforeTheFirstAwait:
    async def test_live_follow_up_during_replay_does_not_hide_the_outage_message(
        self, fe, forwarded
    ):
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        outage = {"ts": _ts(300), "text": "missed while down", "user": STRANGER}
        follow_up = {"ts": _ts(5), "text": "follow-up", "user": STRANGER}
        fe._app.client.conversations_history.side_effect = _slack_history(
            {KNOWN_DM: [outage, follow_up]}
        )

        async def live_follow_up() -> None:
            await fe._ingest_event(
                {**follow_up, "channel": KNOWN_DM, "channel_type": "im"}
            )
            await _drain(fe)

        with patch.object(fe, "_replay_failed_events", live_follow_up):
            await fe._catchup()
        await _drain(fe)

        # The whole list, so a second forward of the follow-up shows too.
        assert [p["text"] for p in forwarded] == ["follow-up", "missed while down"]


# ---------------------------------------------------------------------------
# A Slack fake that models oldest, latest, reply_count and latest_reply
# ---------------------------------------------------------------------------


class _SlackFake:
    """History, replies and the bot's DM listing, as Slack answers them.

    History returns the top-level messages after `oldest` (and before `latest`
    when given), newest first; a root with replies carries `thread_ts`,
    `reply_count` and `latest_reply` as of now. Replies returns the root, then
    its replies after `oldest` (and before `latest`), oldest first. A key in
    `fail_once` raises on its first call only: a channel for history, a
    (channel, root ts) pair for replies, "listing" for the DM listing. A key
    in `fail_always` raises a `SlackApiError` with that code on every call.
    """

    def __init__(self) -> None:
        self.by_channel: dict[str, list[dict]] = {}
        self.dms: list[dict] = []
        self.fail_once: set = set()
        self.fail_always: dict[object, str] = {}
        self._failed: set = set()
        self._last_now = 0.0

    def _now(self) -> str:
        """The current time, never equal to the last one handed out: Slack
        gives each message in a channel its own ts, and three posts in a tight
        loop can read the same microsecond.

        It waits for the clock to pass the last one rather than adding to it:
        a ts pushed ahead of the clock could be later than a scan that starts
        just after the post, which then left it to the next scan and made the
        cap tests fail now and then."""
        now = time.time()
        while float(f"{now:.6f}") <= self._last_now:
            now = time.time()
        self._last_now = float(f"{now:.6f}")
        return f"{now:.6f}"

    def post(
        self,
        channel: str,
        text: str,
        user: str,
        *,
        ts: str = "",
        thread_ts: str = "",
        **extra,
    ) -> dict:
        msg = {"ts": ts or self._now(), "text": text, "user": user, **extra}
        if thread_ts:
            msg["thread_ts"] = thread_ts
        self.by_channel.setdefault(channel, []).append(msg)
        return msg

    def _maybe_fail(self, key: object) -> None:
        if key in self.fail_always:
            code = self.fail_always[key]
            raise SlackApiError(code, {"ok": False, "error": code})
        if key in self.fail_once and key not in self._failed:
            self._failed.add(key)
            raise Exception("network")

    @staticmethod
    def _inside(ts: str, oldest: str, latest: str | None) -> bool:
        if float(ts) <= float(oldest):
            return False
        return latest is None or float(ts) < float(latest)

    async def history(
        self, *, channel: str, oldest: str = "0", latest: str | None = None, **_kwargs
    ) -> dict:
        await asyncio.sleep(0)
        self._maybe_fail(channel)
        rows = self.by_channel.get(channel, [])
        top = []
        for msg in rows:
            if msg.get("thread_ts", msg["ts"]) != msg["ts"]:
                continue
            if not self._inside(msg["ts"], oldest, latest):
                continue
            row = dict(msg)
            replies = [
                r["ts"]
                for r in rows
                if r.get("thread_ts") == msg["ts"] and r["ts"] != msg["ts"]
            ]
            if replies:
                row["thread_ts"] = msg["ts"]
                row["reply_count"] = len(replies)
                row["latest_reply"] = max(replies, key=float)
            top.append(row)
        return {"messages": sorted(top, key=lambda m: float(m["ts"]), reverse=True)}

    async def replies(
        self,
        *,
        channel: str,
        ts: str,
        oldest: str = "0",
        latest: str | None = None,
        **_kwargs,
    ) -> dict:
        await asyncio.sleep(0)
        self._maybe_fail((channel, ts))
        rows = self.by_channel.get(channel, [])
        root = [dict(m) for m in rows if m["ts"] == ts]
        under = sorted(
            (
                dict(r)
                for r in rows
                if r.get("thread_ts") == ts
                and r["ts"] != ts
                and self._inside(r["ts"], oldest, latest)
            ),
            key=lambda m: float(m["ts"]),
        )
        return {"messages": root + under}

    async def listing(self, **_kwargs) -> dict:
        await asyncio.sleep(0)
        self._maybe_fail("listing")
        return _bot_dms(*self.dms)


def _wire(fe: SlackFrontend, fake: _SlackFake) -> None:
    fe._app.client.conversations_history.side_effect = fake.history
    fe._app.client.conversations_replies.side_effect = fake.replies
    fe._app.client.users_conversations.side_effect = fake.listing


def _restart(fake: _SlackFake) -> SlackFrontend:
    restarted = _make()
    _wire(restarted, fake)
    return restarted


def _evict_every_position() -> None:
    """What a restart finds once newer conversations pushed these out of the
    100-entry store."""
    path = slack_mod.DATA_DIR / "state" / "slack.watermarks.json"
    path.write_text(json.dumps({"channels": []}), encoding="utf-8")


async def _hello(fe: SlackFrontend) -> None:
    await fe._on_hello({}, None)
    await _drain(fe)


def _texts(forwarded: list[dict]) -> list[str]:
    return [p["text"] for p in forwarded]


# ---------------------------------------------------------------------------
# The marker waits for the known DMs too (review round 2, MED-1)
# ---------------------------------------------------------------------------


class TestKnownDmReadNotFinished:
    """A known DM whose read failed or was capped, and which later holds no
    position (aged past the window, or evicted before a restart), is read from
    its read-through (the "marker" in these tests), which must not have moved
    past its missed message."""

    def _setup(self, fe: SlackFrontend) -> _SlackFake:
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        return fake

    async def test_failed_read_then_evicted_before_a_restart(self, fe, forwarded):
        fake = self._setup(fe)
        await _hello(fe)  # a pass that reads everything: the marker moves
        fake.post(KNOWN_DM, "missed while down", STRANGER)
        fake.fail_once.add(KNOWN_DM)
        await _hello(fe)  # a reconnect whose read of the known DM fails
        assert forwarded == []

        _evict_every_position()
        await _hello(_restart(fake))

        assert _texts(forwarded) == ["missed while down"]

    async def test_failed_read_then_aged_out(self, fe, forwarded):
        fake = self._setup(fe)
        await _hello(fe)
        fake.post(KNOWN_DM, "missed while down", STRANGER)
        fake.fail_once.add(KNOWN_DM)
        await _hello(fe)
        assert forwarded == []

        fe._active_channels[KNOWN_DM] = _ts(25 * 3600)
        await _hello(fe)

        assert _texts(forwarded) == ["missed while down"]

    async def test_capped_read_then_aged_out(self, fe, forwarded, monkeypatch):
        fake = self._setup(fe)
        await _hello(fe)
        for i in range(3):
            fake.post(KNOWN_DM, f"missed {i}", STRANGER)
        monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 2)
        await _hello(fe)
        assert sorted(_texts(forwarded)) == ["missed 0", "missed 1"]

        monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 500)
        fe._active_channels[KNOWN_DM] = _ts(25 * 3600)
        await _hello(fe)

        assert sorted(_texts(forwarded)) == ["missed 0", "missed 1", "missed 2"]

    async def test_first_pass_seeded_past_the_missed_message(self, fe, forwarded):
        """The first pass after an upgrade seeds the marker from the newest
        position, which a room can hold past the known DM's missed message."""
        fake = self._setup(fe)
        fe._record_watermark(ROOM, _ts(100), "channel")
        fake.post(KNOWN_DM, "missed while down", STRANGER, ts=_ts(300))
        fake.fail_once.add(KNOWN_DM)
        await _hello(fe)
        assert forwarded == []

        fe._active_channels[KNOWN_DM] = _ts(25 * 3600)
        await _hello(fe)

        assert _texts(forwarded) == ["missed while down"]


# ---------------------------------------------------------------------------
# Replies in a DM with no thread position (review round 2, MED-2)
# ---------------------------------------------------------------------------


class TestDmThreadReplies:
    @pytest.mark.parametrize("dm", [NEW_DM, KNOWN_DM])
    async def test_root_and_reply_sent_in_one_outage(self, fe, forwarded, dm):
        """(a) Both sent while the bridge was down: one scan reads both."""
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}, {"id": NEW_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        root = fake.post(dm, "first", STRANGER, ts=_ts(300))
        fake.post(
            dm,
            "under it",
            STRANGER,
            ts=_ts(200),
            thread_ts=root["ts"],
            parent_user_id=STRANGER,
        )

        await _hello(fe)

        assert sorted(_texts(forwarded)) == ["first", "under it"]

    async def test_mention_under_a_bot_post_no_forward_recorded(self, fe, forwarded):
        """(b) The root is the bot's own post, made by another process, so no
        forward recorded its thread; the root is inside the read window."""
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        post = fake.post(KNOWN_DM, "job done", OWN, ts=_ts(400), bot_id="B0SELF")
        fake.post(
            KNOWN_DM,
            f"<@{OWN}> one more thing",
            STRANGER,
            ts=_ts(200),
            thread_ts=post["ts"],
            parent_user_id=OWN,
        )

        await _hello(fe)

        assert _texts(forwarded) == [f"<@{OWN}> one more thing"]
        fe._on_message.assert_not_awaited()

    async def test_allowed_reply_under_a_bot_post_gets_its_turn(self, fe, forwarded):
        """(b) The same reply from an allowed sender runs its turn."""
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        post = fake.post(KNOWN_DM, "job done", OWN, ts=_ts(400), bot_id="B0SELF")
        fake.post(
            KNOWN_DM,
            "and the next step?",
            ALLOWED,
            ts=_ts(200),
            thread_ts=post["ts"],
            parent_user_id=OWN,
        )

        await _hello(fe)

        fe._on_message.assert_awaited_once()
        assert "and the next step?" in fe._on_message.await_args.args[1]

    async def test_the_cap_bounds_the_replies(self, fe, forwarded, monkeypatch):
        """Replies count against the same cap, and the next scans carry on
        from the last reply read. The root whose replies the cap cut short is
        read again (forwarded once), so the DM is never read through past a
        root with unread replies; that re-read takes one message of the next
        scan's budget, so with a cap of two the last reply is read a scan
        later."""
        monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 2)
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}, {"id": NEW_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        root = fake.post(NEW_DM, "first", STRANGER, ts=_ts(400))
        for i in range(3):
            fake.post(
                NEW_DM,
                f"reply {i}",
                STRANGER,
                ts=_ts(300 - i),
                thread_ts=root["ts"],
                parent_user_id=STRANGER,
            )

        await _hello(fe)
        assert sorted(_texts(forwarded)) == ["first", "reply 0"]

        await _hello(fe)
        assert sorted(_texts(forwarded)) == ["first", "reply 0", "reply 1"]

        await _hello(fe)
        assert sorted(_texts(forwarded)) == ["first", "reply 0", "reply 1", "reply 2"]

    async def test_a_thread_already_held_is_read_once(self, fe, forwarded):
        """A root whose thread has its own position is left to that position."""
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        post = fake.post(KNOWN_DM, "job done", OWN, ts=_ts(400), bot_id="B0SELF")
        fe._record_watermark(KNOWN_DM, _ts(350), "im", thread_ts=post["ts"])
        fake.post(
            KNOWN_DM,
            f"<@{OWN}> one more thing",
            STRANGER,
            ts=_ts(200),
            thread_ts=post["ts"],
            parent_user_id=OWN,
        )

        await _hello(fe)

        assert _texts(forwarded) == [f"<@{OWN}> one more thing"]
        reads = [
            c
            for c in fe._app.client.conversations_replies.await_args_list
            if c.kwargs["ts"] == post["ts"]
        ]
        assert len(reads) == 1


# ---------------------------------------------------------------------------
# Nothing is forwarded twice (review round 2, MED-3)
# ---------------------------------------------------------------------------


class TestForwardedOnce:
    async def test_live_message_after_the_scan_began_is_read_once(self, fe, forwarded):
        """(i) A live message lands in a DM after the scan began and before
        the scan reads that DM: the read stops where the scan began."""
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fake.post(KNOWN_DM, "missed while down", STRANGER, ts=_ts(300))
        ingested: list[tuple[str, bool]] = []
        live_ts: list[str] = []
        real_ingest = fe._ingest_event

        async def spy(event: dict, **kwargs) -> None:
            ingested.append((event.get("ts", ""), kwargs.get("replayed", False)))
            await real_ingest(event, **kwargs)

        async def live_meanwhile() -> None:
            live = fake.post(KNOWN_DM, "sent live", STRANGER)
            live_ts.append(live["ts"])
            await fe._ingest_event({**live, "channel": KNOWN_DM, "channel_type": "im"})
            await _drain(fe)

        with (
            patch.object(fe, "_ingest_event", spy),
            patch.object(fe, "_replay_failed_events", live_meanwhile),
        ):
            await fe._catchup()
        await _drain(fe)

        assert _texts(forwarded) == ["sent live", "missed while down"]
        assert [replayed for ts, replayed in ingested if ts == live_ts[0]] == [False]

    async def test_restart_with_eviction_forwards_once(self, fe, forwarded):
        """(ii) A DM evicted from the store before a restart is read from the
        marker again; what was forwarded live is not handed over twice."""
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        await _hello(fe)
        live = fake.post(KNOWN_DM, "sent live", STRANGER)
        await fe._ingest_event({**live, "channel": KNOWN_DM, "channel_type": "im"})
        await _drain(fe)

        _evict_every_position()
        await _hello(_restart(fake))

        assert _texts(forwarded) == ["sent live"]


# ---------------------------------------------------------------------------
# A follow-up scan reads from where the previous scan began (review round 3)
# ---------------------------------------------------------------------------


class TestFollowUpFloor:
    """A hello lands while a scan runs: the connection dropped mid-scan, and a
    message sent in that drop is not delivered live. Before the follow-up scan
    begins, a live message in the same DM moves (or, in a DM with no
    position, creates) that DM's position past the dropped message. The
    follow-up still reads the dropped message, once, and starts no turn
    twice."""

    @pytest.mark.parametrize(
        ("dm", "sender"),
        [
            (KNOWN_DM, STRANGER),  # the forward moves the position
            (KNOWN_DM, ALLOWED),  # the turn path moves the position
            (NEW_DM, STRANGER),  # the forward gives the DM its first position
        ],
    )
    async def test_dropped_message_read_once_despite_a_live_one(
        self, fe, forwarded, dm, sender
    ):
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}, {"id": NEW_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        real_history = fake.history
        dropped_once: list[bool] = []

        async def history(*, channel: str, **kwargs) -> dict:
            answer = await real_history(channel=channel, **kwargs)
            if channel == dm and not dropped_once:
                dropped_once.append(True)
                # The connection drops after this read: a message sent now is
                # never delivered live, and the new connection says hello.
                fake.post(dm, "sent in the drop", sender)
                await fe._on_socket_message(None, {"type": "hello"}, "")
                # Back up, a live message in the same DM arrives before the
                # follow-up scan begins.
                live = fake.post(dm, "sent live", sender)
                await fe._ingest_event({**live, "channel": dm, "channel_type": "im"})
                await _drain(fe)
            return answer

        fake.history = history
        _wire(fe, fake)

        await fe._on_socket_message(None, {"type": "hello"}, "")
        await _await_hellos(fe)

        assert dropped_once == [True]
        assert sorted(_texts(forwarded)) == ["sent in the drop", "sent live"]
        turns = [call.args[1] for call in fe._on_message.await_args_list]
        if sender == ALLOWED:
            assert len(turns) == 2
            assert sum("sent in the drop" in text for text in turns) == 1
            assert sum("sent live" in text for text in turns) == 1
        else:
            assert turns == []

    @pytest.mark.parametrize("second_fails", [False, True])
    async def test_each_follow_up_floor(self, fe, second_fails):
        """Each follow-up reads from where the scan before it began; after a
        follow-up that raised, from the floor that one was given."""
        starts = iter(["100.000001", "200.000002", "300.000003"])
        floors: list[str | None] = []

        async def first_scan(_message, _say) -> None:
            fe._catchup_started = next(starts)
            await fe._on_socket_message(None, {"type": "hello"}, "")

        async def follow_up(*, floor: str | None = None) -> None:
            floors.append(floor)
            fe._catchup_started = next(starts)
            if len(floors) == 1:
                await fe._on_socket_message(None, {"type": "hello"}, "")
                if second_fails:
                    raise RuntimeError("follow-up failed")

        with (
            patch.object(fe, "_on_hello", first_scan),
            patch.object(fe, "_catchup", follow_up),
        ):
            await fe._on_socket_message(None, {"type": "hello"}, "")
            await fe._hello_task

        expected_second = "100.000001" if second_fails else "200.000002"
        assert floors == ["100.000001", expected_second]


# ---------------------------------------------------------------------------
# A failed scan and a failed follow-up are both logged (review round 2, LOW-1)
# ---------------------------------------------------------------------------


class TestRunHelloErrors:
    async def test_first_error_logged_and_rescan_kept(self, fe, caplog):
        scans: list[str] = []

        async def first_scan(_message, _say) -> None:
            await fe._on_socket_message(None, {"type": "hello"}, "")
            raise RuntimeError("first scan failed")

        async def follow_up(**_kwargs) -> None:
            scans.append("scan")
            if len(scans) == 1:
                await fe._on_socket_message(None, {"type": "hello"}, "")
                raise RuntimeError("follow-up failed")

        with (
            patch.object(fe, "_on_hello", first_scan),
            patch.object(fe, "_catchup", follow_up),
            caplog.at_level(logging.ERROR, logger="claude_on_the_fly.slack"),
        ):
            await fe._on_socket_message(None, {"type": "hello"}, "")
            with contextlib.suppress(Exception):
                await fe._hello_task
            await asyncio.sleep(0)

        assert scans == ["scan", "scan"]
        assert "first scan failed" in caplog.text
        assert "follow-up failed" in caplog.text


# ---------------------------------------------------------------------------
# A seed that could not be written is not re-seeded newer (review round 2, LOW-2)
# ---------------------------------------------------------------------------


class TestSeedNotWritten:
    async def test_restart_reads_from_the_first_seed(self, fe, forwarded):
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}, {"id": NEW_DM, "is_im": True}]
        fake.fail_once.add("listing")
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fake.post(NEW_DM, "missed while down", STRANGER, ts=_ts(400))
        fake.post(KNOWN_DM, "known dm news", STRANGER, ts=_ts(200))

        # The marker cannot be written; the listing fails, so the pass is
        # short, while the known DM's read moves the newest position on disk
        # past the unseen DM's message.
        with patch.object(DmReadThrough, "_save", lambda self: False):
            await _hello(fe)
        assert _texts(forwarded) == ["known dm news"]

        await _hello(_restart(fake))

        assert _texts(forwarded) == ["known dm news", "missed while down"]


# ---------------------------------------------------------------------------
# A live message is not a catch-up read (review round 3, HIGH-1 and LOW-5)
# ---------------------------------------------------------------------------


async def _live(
    fe: SlackFrontend, fake: _SlackFake, channel: str, text: str, sender: str
) -> dict:
    """A message delivered live, after the connection came back."""
    msg = fake.post(channel, text, sender)
    await fe._ingest_event({**msg, "channel": channel, "channel_type": "im"})
    await _drain(fe)
    return msg


def _assert_once_each(
    fe: SlackFrontend,
    forwarded: list[dict],
    sender: str,
    *texts: str,
    strangers: tuple[str, ...] = (),
) -> None:
    """Each of `texts` (from `sender`) and `strangers` forwarded exactly once;
    an allowed sender's each started exactly one turn, a stranger's none."""
    assert sorted(_texts(forwarded)) == sorted([*texts, *strangers])
    turns = [call.args[1] for call in fe._on_message.await_args_list]
    if sender == ALLOWED:
        assert len(turns) == len(texts)
        for text in texts:
            assert sum(text in turn for turn in turns) == 1, text
    else:
        assert turns == []


class TestLiveMessageIsNotACatchupRead:
    """One position per conversation meant both "seen live up to here" and
    "catch-up read through here". When a scan's read of a DM did not happen
    (its fetch failed, the DM listing failed, or the cap stopped the scan) and
    a live message then landed in that DM, the live message moved the
    position past the message the outage missed, and the next scan read from
    there: the outage message was never read. A DM's read-through now moves
    only by catch-up reads, and a DM is read from the earlier of the two."""

    def _fake(self, fe: SlackFrontend) -> _SlackFake:
        fake = _SlackFake()
        fake.dms = [
            {"id": KNOWN_DM, "is_im": True},
            {"id": BUSY_DM, "is_im": True},
            {"id": NEW_DM, "is_im": True},
        ]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        return fake

    @pytest.mark.parametrize("sender", [STRANGER, ALLOWED])
    @pytest.mark.parametrize("short", ["fetch", "listing", "cap"])
    async def test_unseen_dm(self, fe, forwarded, monkeypatch, short, sender):
        fake = self._fake(fe)
        await _hello(fe)  # a pass that reads every DM whole
        busy = []
        if short == "cap":
            busy = [fake.post(BUSY_DM, f"busy {i}", STRANGER)["text"] for i in range(3)]
            monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 2)
        fake.post(NEW_DM, "sent while down", sender)
        if short == "fetch":
            fake.fail_once.add(NEW_DM)
        elif short == "listing":
            fake.fail_once.add("listing")
        await _hello(fe)  # the read of the DM with no position does not happen
        assert "sent while down" not in _texts(forwarded)
        monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 500)

        await _live(fe, fake, NEW_DM, "sent live", sender)
        assert NEW_DM in fe._active_channels  # the live message gave it one
        await _hello(fe)

        _assert_once_each(
            fe,
            forwarded,
            sender,
            "sent while down",
            "sent live",
            strangers=tuple(busy),
        )

    @pytest.mark.parametrize("sender", [STRANGER, ALLOWED])
    @pytest.mark.parametrize("short", ["fetch", "cap"])
    async def test_known_dm(self, fe, forwarded, monkeypatch, short, sender):
        fake = self._fake(fe)
        await _hello(fe)
        if short == "cap":
            missed = [
                fake.post(KNOWN_DM, f"missed {i}", sender)["text"] for i in range(3)
            ]
            monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 2)
        else:
            missed = [fake.post(KNOWN_DM, "sent while down", sender)["text"]]
            fake.fail_once.add(KNOWN_DM)
        await _hello(fe)  # the known DM's read fails, or the cap stops it
        assert missed[-1] not in _texts(forwarded)
        monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 500)

        live = await _live(fe, fake, KNOWN_DM, "sent live", sender)
        assert fe._active_channels[KNOWN_DM] == live["ts"]
        await _hello(fe)

        _assert_once_each(fe, forwarded, sender, *missed, "sent live")

    @pytest.mark.parametrize("sender", [STRANGER, ALLOWED])
    @pytest.mark.parametrize("dm", [KNOWN_DM, NEW_DM])
    async def test_first_scan_raises_before_reaching_the_dm(
        self, fe, forwarded, dm, sender
    ):
        """LOW-5. The first scan sets its start and then raises; a hello came
        meanwhile, so a follow-up runs from where the failed scan began. A live
        message in a DM the failed scan never reached moved its position past
        the outage message, which is older than that start."""
        fake = self._fake(fe)
        fe._connected_once = True
        await _hello(fe)
        fake.post(dm, "sent while down", sender)
        raised: list[bool] = []
        real_replay = fe._replay_failed_events

        async def replay_then_raise() -> None:
            if raised:
                await real_replay()
                return
            raised.append(True)
            await _live(fe, fake, dm, "sent live", sender)
            await fe._on_socket_message(None, {"type": "hello"}, "")
            raise RuntimeError("scan failed")

        with patch.object(fe, "_replay_failed_events", replay_then_raise):
            await fe._on_socket_message(None, {"type": "hello"}, "")
            await _await_hellos(fe)

        assert raised == [True]
        _assert_once_each(fe, forwarded, sender, "sent while down", "sent live")


class TestGatedMessageNotRunByARead:
    """A DM is now read again from its read-through, live messages since
    included. A message the reply limit gated is never marked processed (the
    Continue button replays it), so the processed-event ledger does not stop
    that re-read. Before the read-through, its position moved past it, so a
    reconnect did not gate it and post the notice again, and a restart did not
    run it without Continue; the re-read must not either."""

    async def _gate_one(self, fe: SlackFrontend) -> _SlackFake:
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        await _hello(fe)  # a pass that reads every DM whole
        with (
            patch.object(slack_mod, "reply_soft_limit", lambda: 0),
            patch.object(slack_mod, "reply_limit_notice_seconds", lambda: 3600.0),
        ):
            await _live(fe, fake, KNOWN_DM, "over the limit", ALLOWED)
        fe._on_message.assert_not_awaited()  # gated, not run
        assert fe._gated_msgs
        return fake

    @staticmethod
    def _stop_notices(fe: SlackFrontend) -> None:
        for task in fe._gate_notices.values():
            task.cancel()

    async def test_restart_does_not_run_it(self, fe, forwarded):
        fake = await self._gate_one(fe)
        self._stop_notices(fe)

        restarted = _restart(fake)
        await _hello(restarted)

        restarted._on_message.assert_not_awaited()

    async def test_reconnect_does_not_gate_it_again(self, fe, forwarded):
        await self._gate_one(fe)
        gated: list[str] = []
        real = fe._mark_gated

        async def spy(session_id: int, event: dict) -> None:
            gated.append(event.get("ts", ""))
            await real(session_id, event)

        with (
            patch.object(slack_mod, "reply_soft_limit", lambda: 0),
            patch.object(fe, "_mark_gated", spy),
        ):
            await _hello(fe)
        self._stop_notices(fe)

        assert gated == []
        fe._on_message.assert_not_awaited()


# ---------------------------------------------------------------------------
# A DM thread the scan cut short, then evicted (review round 4, MED-2)
# ---------------------------------------------------------------------------


class TestDmThreadCutShortThenEvicted:
    """A DM thread with its own position is left to that position when the
    DM is read (`_ingest_dm`). When the scan read the DM whole but the
    thread's own read failed, or the cap stopped the scan before it, and the
    thread's position was then evicted before a restart, the DM was read from
    past the thread's root, so the reply was never fetched. The thread now
    keeps its own read-through value, and that value makes it a catch-up
    target with or without a position."""

    @pytest.mark.parametrize("short", ["fetch", "cap"])
    async def test_reply_sent_while_down_is_read_after_the_restart(
        self, fe, forwarded, monkeypatch, short
    ):
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}, {"id": BUSY_DM, "is_im": True}]
        _wire(fe, fake)
        root = fake.post(KNOWN_DM, "the root", STRANGER, ts=_ts(700))
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._record_watermark(KNOWN_DM, _ts(650), "im", thread_ts=root["ts"])
        await _hello(fe)  # a pass that reads every DM whole
        assert forwarded == []

        fake.post(
            KNOWN_DM,
            "reply while down",
            STRANGER,
            thread_ts=root["ts"],
            parent_user_id=STRANGER,
        )
        busy: list[str] = []
        if short == "fetch":
            fake.fail_once.add((KNOWN_DM, root["ts"]))
        else:
            busy = [fake.post(BUSY_DM, f"busy {i}", STRANGER)["text"] for i in range(3)]
            monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 2)
        await _hello(fe)  # the thread's own read fails, or is never reached
        assert "reply while down" not in _texts(forwarded)
        monkeypatch.setattr(slack_mod, "MAX_CATCHUP_MESSAGES", 500)

        _evict_every_position()
        restarted = _restart(fake)
        await _hello(restarted)

        assert sorted(_texts(forwarded)) == sorted(["reply while down", *busy])

        # A finished pass read the thread whole, so it lets go of it.
        await _hello(restarted)
        assert sorted(_texts(forwarded)) == sorted(["reply while down", *busy])
        assert restarted._dm_read_through.threads() == []


# ---------------------------------------------------------------------------
# An unreadable read-through file (review round 4, LOW-4)
# ---------------------------------------------------------------------------


class TestUnreadableReadThrough:
    """A read-through file that is there but cannot be read was taken as
    absent and seeded again from the newest position, which a live message
    may have moved past a span no pass read. It is now seeded from the 24 h
    window instead, and the warning stays."""

    @pytest.mark.parametrize("body", ["{not json", "[1, 2]"])
    async def test_outage_message_still_forwarded_once(
        self, fe, forwarded, caplog, body
    ):
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        await _hello(fe)  # a pass that reads every DM whole

        fake.post(KNOWN_DM, "sent while down", STRANGER)
        fake.fail_once.add(KNOWN_DM)
        await _hello(fe)  # a short read
        assert forwarded == []
        live = await _live(fe, fake, KNOWN_DM, "sent live", STRANGER)
        assert fe._active_channels[KNOWN_DM] == live["ts"]

        path = slack_mod.DATA_DIR / "state" / "slack.unseen_dms.json"
        assert path.exists()
        path.write_text(body, encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            await _hello(_restart(fake))

        assert any("read-through" in r.getMessage() for r in caplog.records)
        _assert_once_each(fe, forwarded, STRANGER, "sent while down", "sent live")

    @pytest.mark.parametrize(
        "body",
        [
            b'\xff\xfe{"through": "1.0"}',
            b'{"dms": {}}',
            b'{"through": null, "dms": {}}',
            b'{"through": "garbage", "dms": {}}',
        ],
        ids=["non-utf8", "no-through", "null-through", "garbled-through"],
    )
    async def test_undecodable_or_through_less_file_seeds_from_the_window(
        self, fe, forwarded, caplog, body
    ):
        """(ticket 5c26, LOW-3) Non-UTF-8 bytes raised out of the file's load
        and stopped catch-up on every reconnect; a file with no usable
        `through` was seeded again from the newest position. Both are now
        unreadable, so `through` seeds from the 24 h window."""
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        await _hello(fe)

        fake.post(KNOWN_DM, "sent while down", STRANGER)
        fake.fail_once.add(KNOWN_DM)
        await _hello(fe)
        assert forwarded == []
        await _live(fe, fake, KNOWN_DM, "sent live", STRANGER)

        path = slack_mod.DATA_DIR / "state" / "slack.unseen_dms.json"
        path.write_bytes(body)
        with caplog.at_level(logging.WARNING):
            await _hello(_restart(fake))

        assert any("read-through" in r.getMessage() for r in caplog.records)
        _assert_once_each(fe, forwarded, STRANGER, "sent while down", "sent live")


# ---------------------------------------------------------------------------
# A DM thread Slack says is gone (ticket 5c26, fix-check MED-1)
# ---------------------------------------------------------------------------


class TestGoneDmConversation:
    """A DM thread whose replies read failed on every scan kept the pass from
    ever finishing: it stayed a held target, `through` never moved, and every
    reconnect read it again. A definitive Slack answer (the thread or the
    conversation is gone, or the bot is not in it) now drops it from the
    targets and from what the pass waits for. A transient failure does not."""

    def _setup(self, fe: SlackFrontend) -> tuple[_SlackFake, str]:
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        root = fake.post(KNOWN_DM, "the root", STRANGER, ts=_ts(700))
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._record_watermark(KNOWN_DM, _ts(650), "im", thread_ts=root["ts"])
        return fake, root["ts"]

    @staticmethod
    def _replies_reads(fe: SlackFrontend, root: str) -> int:
        return sum(
            1
            for c in fe._app.client.conversations_replies.await_args_list
            if c.kwargs.get("ts") == root
        )

    @pytest.mark.parametrize(
        "code", ["thread_not_found", "channel_not_found", "not_in_channel"]
    )
    async def test_gone_thread_lets_the_pass_finish(self, fe, forwarded, code):
        fake, root = self._setup(fe)
        fake.fail_always[(KNOWN_DM, root)] = code
        before = time.time()

        await _hello(fe)

        marker = fe._dm_read_through
        assert marker.threads() == []
        assert marker.through is not None and float(marker.through) >= before
        assert (KNOWN_DM, root) not in fe._active_threads

        reads = self._replies_reads(fe, root)
        await _hello(fe)
        assert self._replies_reads(fe, root) == reads
        assert marker.threads() == []

    async def test_gone_held_thread_after_a_restart_is_dropped(self, fe, forwarded):
        """The unbounded case: a held value, no position left, every read
        failing. One scan now drops it."""
        fake, root = self._setup(fe)
        await _hello(fe)  # a pass that reads everything
        fake.post(KNOWN_DM, "reply", STRANGER, thread_ts=root, parent_user_id=STRANGER)
        fake.fail_once.add((KNOWN_DM, root))
        await _hello(fe)  # cut short: the thread is held
        assert fe._dm_read_through.threads() != []

        _evict_every_position()
        fake.fail_always[(KNOWN_DM, root)] = "thread_not_found"
        restarted = _restart(fake)
        before = time.time()
        await _hello(restarted)

        marker = restarted._dm_read_through
        assert marker.threads() == []
        assert float(marker.through or 0) >= before

    async def test_gone_dm_lets_the_pass_finish(self, fe, forwarded):
        fake, _root = self._setup(fe)
        fake.fail_always[KNOWN_DM] = "channel_not_found"
        before = time.time()

        await _hello(fe)

        assert float(fe._dm_read_through.through or 0) >= before
        assert KNOWN_DM not in fe._active_channels

    @pytest.mark.parametrize("code", ["internal_error", "ratelimited", ""])
    async def test_transient_failure_keeps_the_thread_held(self, fe, forwarded, code):
        fake, root = self._setup(fe)
        if code:
            fake.fail_always[(KNOWN_DM, root)] = code
        else:
            fake.fail_once.add((KNOWN_DM, root))
        before = time.time()

        await _hello(fe)

        marker = fe._dm_read_through
        assert [t[:2] for t in marker.threads()] == [(KNOWN_DM, root)]
        assert float(marker.through or 0) < before


# ---------------------------------------------------------------------------
# A held DM thread whose conversation type is unknown (ticket 5c26, LOW-2)
# ---------------------------------------------------------------------------


class TestHeldThreadOfUnknownType:
    """After a restart whose positions were all evicted, and whose first DM
    listing failed, a held DM thread's conversation type was unknown: its
    reply was read with no type, so the direct forward never saw it as a DM,
    and the read moved past it. The type is now looked up first; when that
    fails too, the thread is not read and keeps its value."""

    async def _held_after_restart(self, fe: SlackFrontend) -> tuple[_SlackFake, str]:
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        root = fake.post(KNOWN_DM, "the root", STRANGER, ts=_ts(700))
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._record_watermark(KNOWN_DM, _ts(650), "im", thread_ts=root["ts"])
        await _hello(fe)
        fake.post(
            KNOWN_DM,
            "reply while down",
            STRANGER,
            thread_ts=root["ts"],
            parent_user_id=STRANGER,
        )
        fake.fail_once.add((KNOWN_DM, root["ts"]))
        await _hello(fe)
        _evict_every_position()
        fake.fail_once.add("listing")
        return fake, root["ts"]

    async def test_reply_is_forwarded_once_its_type_is_looked_up(self, fe, forwarded):
        fake, _root = await self._held_after_restart(fe)
        assert forwarded == []

        restarted = _restart(fake)
        await _hello(restarted)

        assert _texts(forwarded) == ["reply while down"]

    async def test_unresolved_type_is_not_read_past(self, fe, forwarded):
        fake, root = await self._held_after_restart(fe)
        assert forwarded == []

        restarted = _restart(fake)
        restarted._app.client.conversations_info.side_effect = Exception("network")
        await _hello(restarted)
        assert forwarded == []
        assert [t[:2] for t in restarted._dm_read_through.threads()] == [
            (KNOWN_DM, root)
        ]

        restarted._app.client.conversations_info.side_effect = None
        await _hello(restarted)
        assert _texts(forwarded) == ["reply while down"]


# ---------------------------------------------------------------------------
# A failed DM read is retried without a reconnect (ticket 5c26, S1)
# ---------------------------------------------------------------------------


class TestRetryWithoutReconnect:
    """Catch-up ran only on a `hello`, so a DM read that failed was retried
    only at the next reconnect, and the message was lost when none came
    within 24 h. A scan that leaves the DM pass unfinished now arms one
    timed retry, backing off up to a ceiling, until a pass finishes."""

    async def test_failed_dm_read_is_retried_and_delivered(
        self, fe, forwarded, monkeypatch
    ):
        monkeypatch.setattr(slack_mod, "CATCHUP_RETRY_FIRST_S", 0.01, raising=False)
        fake = _SlackFake()
        fake.dms = [{"id": KNOWN_DM, "is_im": True}]
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        await _hello(fe)  # a pass that reads every DM whole

        fake.post(KNOWN_DM, "missed while down", STRANGER)
        fake.fail_once.add(KNOWN_DM)
        await fe._on_socket_message(None, {"type": "hello"}, "")
        await _await_hellos(fe)
        assert forwarded == []

        for _ in range(300):
            if forwarded:
                break
            await asyncio.sleep(0.01)
        await _await_hellos(fe)

        assert _texts(forwarded) == ["missed while down"]
        retry = getattr(fe, "_catchup_retry", None)
        assert retry is None or retry.done()

    async def test_backoff_doubles_to_a_ceiling_and_resets(self, fe, monkeypatch):
        delays: list[float] = []
        results = iter([False, False, False, False, False, False, True, False])

        async def scan(**_kwargs) -> bool:
            return next(results)

        async def armed(delay: float) -> None:
            delays.append(delay)

        fe._connected_once = True
        with (
            patch.object(fe, "_catchup", scan),
            patch.object(fe, "_catchup_retry_after", armed),
        ):
            for _ in range(8):
                await fe._run_hello(None)
                await asyncio.sleep(0)

        first, ceiling = slack_mod.CATCHUP_RETRY_FIRST_S, slack_mod.CATCHUP_RETRY_MAX_S
        assert first >= 30 and ceiling <= 3600
        assert delays == [
            first,
            first * 2,
            first * 4,
            min(first * 8, ceiling),
            min(first * 16, ceiling),
            min(first * 32, ceiling),
            first,
        ]
        assert max(delays) <= ceiling

    async def test_a_raising_scan_arms_a_retry(self, fe, monkeypatch):
        delays: list[float] = []

        async def scan(**_kwargs) -> bool:
            raise RuntimeError("boom")

        async def armed(delay: float) -> None:
            delays.append(delay)

        fe._connected_once = True
        with (
            patch.object(fe, "_catchup", scan),
            patch.object(fe, "_catchup_retry_after", armed),
        ):
            await fe._run_hello({"type": "hello"})
            await asyncio.sleep(0)

        assert delays == [slack_mod.CATCHUP_RETRY_FIRST_S]

    async def test_a_hello_replaces_a_pending_retry(self, fe, monkeypatch):
        fe._connected_once = True

        async def unfinished(**_kwargs) -> bool:
            return False

        with patch.object(fe, "_catchup", unfinished):
            await fe._run_hello(None)
            pending = fe._catchup_retry
            assert pending is not None and not pending.done()

            await fe._on_socket_message(None, {"type": "hello"}, "")
            await asyncio.sleep(0)
            assert pending.cancelled()
            await _await_hellos(fe)
        await fe.stop()
        assert fe._catchup_retry is None or fe._catchup_retry.done()

    async def test_a_retry_during_a_running_scan_queues_one_more(self, fe):
        fe._connected_once = True
        release = asyncio.Event()
        scans: list[str] = []

        async def slow(**_kwargs) -> bool:
            scans.append("scan")
            if len(scans) == 1:
                await release.wait()
            return True

        with patch.object(fe, "_catchup", slow):
            await fe._on_socket_message(None, {"type": "hello"}, "")
            await asyncio.sleep(0)
            await fe._catchup_retry_after(0.0)
            assert fe._catchup_again
            release.set()
            await _await_hellos(fe)

        assert scans == ["scan", "scan"]

    async def test_stop_cancels_a_pending_retry(self, fe):
        fe._connected_once = True

        async def unfinished(**_kwargs) -> bool:
            return False

        with patch.object(fe, "_catchup", unfinished):
            await fe._run_hello(None)
        pending = fe._catchup_retry
        assert pending is not None and not pending.done()

        await fe.stop()

        assert pending.cancelled()

    async def test_a_scan_ending_during_stop_arms_no_retry(self, fe):
        """(ticket 5c26, LOW-A) stop() awaited the retry's cancellation before
        cancelling the hello task; a scan that ended in that await armed a new
        retry after stop."""
        fe._connected_once = True
        release = asyncio.Event()

        async def unfinished(**_kwargs) -> bool:
            await release.wait()
            return False

        with patch.object(fe, "_catchup", unfinished):
            await fe._on_socket_message(None, {"type": "hello"}, "")
            await asyncio.sleep(0)
            fe._catchup_retry = asyncio.create_task(asyncio.sleep(100))
            release.set()
            await fe.stop()
            await asyncio.sleep(0)

        assert fe._catchup_retry is None or fe._catchup_retry.done()


# ---------------------------------------------------------------------------
# A DM pass unfinished for hours alerts the operator (ticket 5c26, LOW-C)
# ---------------------------------------------------------------------------


class TestStalledCatchupAlert:
    """A non-definitive failure that lasts past the 24 h window loses the
    messages it held back, silently: the clamp moves past them. A DM pass that
    has stayed unfinished for `CATCHUP_STALL_ALERT_S` alerts once per episode,
    and a finished pass re-arms it."""

    async def test_alerts_once_per_episode(self, fe, monkeypatch):
        alerts: list[str] = []

        async def note(detail: str) -> None:
            alerts.append(detail)

        fe._orchestrator = MagicMock()
        fe._orchestrator.note_catchup_stalled = note

        async def armed(_delay: float) -> None:
            return None

        threshold = getattr(slack_mod, "CATCHUP_STALL_ALERT_S", 6 * 3600.0)
        assert threshold <= 6 * 3600.0
        with patch.object(fe, "_catchup_retry_after", armed):
            await fe._after_catchup(False)
            assert alerts == []
            fe._catchup_unfinished_since = time.time() - threshold - 1
            await fe._after_catchup(False)
            assert len(alerts) == 1
            assert "24 h" in alerts[0]
            await fe._after_catchup(False)
            assert len(alerts) == 1  # once per episode

            await fe._after_catchup(True)  # a pass finished: re-armed
            await fe._after_catchup(False)
            assert len(alerts) == 1
            fe._catchup_unfinished_since = time.time() - threshold - 1
            await fe._after_catchup(False)
            assert len(alerts) == 2
        await fe.stop()

    async def test_a_stop_during_the_alert_arms_no_retry(self, fe):
        async def note(_detail: str) -> None:
            fe._stopping = True  # stop() began while the alert was sent

        fe._orchestrator = MagicMock()
        fe._orchestrator.note_catchup_stalled = note
        fe._catchup_unfinished_since = time.time() - 7 * 3600

        await fe._after_catchup(False)

        assert fe._catchup_retry is None

    async def test_no_orchestrator_no_alert(self, fe):
        async def armed(_delay: float) -> None:
            return None

        fe._orchestrator = None
        with patch.object(fe, "_catchup_retry_after", armed):
            await fe._after_catchup(False)
            fe._catchup_unfinished_since = time.time() - 7 * 3600
            await fe._after_catchup(False)
        await fe.stop()


# ---------------------------------------------------------------------------
# A room of unknown type that Slack calls gone (ticket 5c26, LOW-B)
# ---------------------------------------------------------------------------


class TestUntypedRoomGone:
    """A conversation whose type is not cached may be a DM, so a gone answer
    for it drops its position, even when it is in fact a room."""

    @pytest.mark.parametrize("code", ["channel_not_found", "not_in_channel"])
    async def test_untyped_room_position_is_dropped(self, fe, forwarded, code):
        fake = _SlackFake()
        _wire(fe, fake)
        fe._record_watermark(KNOWN_DM, _ts(600), "im")
        fe._record_watermark(ROOM, _ts(500))
        fe._channel_types.pop(ROOM, None)
        fake.fail_always[ROOM] = code

        await _hello(fe)

        assert ROOM not in fe._active_channels
