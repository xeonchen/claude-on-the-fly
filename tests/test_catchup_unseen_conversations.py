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
  holds no position for, from the newest position it has on record (never
  older than the 24 h window).

Neither admits the sender: the replayed message still meets the sender filters,
so a skipped sender gets no turn, no reply and no post.

Every id and timestamp here is a placeholder.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_on_the_fly import direct_forward
from claude_on_the_fly import slack as slack_mod
from claude_on_the_fly.slack import SlackFrontend
from claude_on_the_fly.slack_watermarks import SlackWatermarks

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

        missed = {"ts": _ts(-1), "text": "after the first scan", "user": STRANGER}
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

        assert [p["text"] for p in forwarded].count("missed while down") == 1
