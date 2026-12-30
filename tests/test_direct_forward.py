"""Tests for `slack.direct_forward_command`: every message addressed to the bot
is handed to the operator's command, before the sender filters, without waiting.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from slack_sdk.errors import SlackApiError

from claude_on_the_fly import direct_forward
from claude_on_the_fly.slack import SlackFrontend

OWN = "U_SELF"
COLLEAGUE = "U_COLLEAGUE"  # on no list at all
ALLOWED = "U_ALLOWED"
AGENT = "U_AGENT"  # another team's agent: a user account on the silent list
OWNER = "U_OWNER"
SLACKBOT = "USLACKBOT"


def _make(token: str = "xoxb-tok") -> SlackFrontend:
    with patch("claude_on_the_fly.slack.AsyncApp") as mock_app_cls:
        app = MagicMock()
        app.client = MagicMock()
        app.client.users_info = AsyncMock(return_value={"user": {"name": "colleague"}})
        app.client.conversations_info = AsyncMock(
            return_value={"channel": {"is_im": True}}
        )
        app.client.conversations_members = AsyncMock()
        app.client.conversations_history = AsyncMock(return_value={"messages": []})
        app.client.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "9.9"})
        app.client.chat_postEphemeral = AsyncMock()
        mock_app_cls.return_value = app
        fe = SlackFrontend(
            "xapp-tok",
            token,
            OWN,
            allowed_user_ids={ALLOWED, AGENT, OWNER},
            blocked_senders={"U_BLOCKED"},
            silent_sender_ids={AGENT},
        )
    fe._on_message = AsyncMock()
    return fe


@pytest.fixture
def fe() -> SlackFrontend:
    return _make()


@pytest.fixture
def forwarded(monkeypatch) -> list[tuple[str, dict]]:
    """Feature on, with the command itself replaced by a recorder."""
    monkeypatch.setenv(direct_forward.COMMAND_SETTING, "forward-cmd")
    monkeypatch.setenv(direct_forward.SKIP_SENDERS_SETTING, f"{OWNER},{SLACKBOT}")
    calls: list[tuple[str, dict]] = []

    async def record(command: str, payload: dict) -> int:
        calls.append((command, payload))
        return 0

    monkeypatch.setattr(direct_forward, "run", record)
    return calls


async def _drain(fe: SlackFrontend) -> None:
    while fe._forward_tasks:
        await asyncio.gather(*list(fe._forward_tasks), return_exceptions=True)


def _event(**fields) -> dict:
    base = {"ts": "100.1", "text": "hello", "user": COLLEAGUE}
    base.update(fields)
    return base


async def _ingest(fe: SlackFrontend, event: dict) -> None:
    await fe._ingest_event(event)
    await _drain(fe)


# ---------------------------------------------------------------------------
# What is selected
# ---------------------------------------------------------------------------


class TestSelects:
    async def test_dm_from_a_sender_on_no_list(self, fe, forwarded):
        await _ingest(fe, _event(channel="D1", channel_type="im"))
        assert len(forwarded) == 1
        command, payload = forwarded[0]
        assert command == "forward-cmd"
        assert payload == {
            "kind": "message",
            "reason": "im",
            "channel": "D1",
            "channel_type": "im",
            "ts": "100.1",
            "thread_ts": "",
            "sender": COLLEAGUE,
            "sender_name": "colleague",
            "bot_id": "",
            "text": "hello",
            "files": [],
            "replayed": False,
            "shared": [],
            "extra": "",
        }
        # The allowlist still drops it: forwarding runs no turn.
        fe._on_message.assert_not_awaited()

    async def test_group_dm_with_the_bot(self, fe, forwarded):
        fe._app.client.conversations_info = AsyncMock(
            return_value={"channel": {"is_mpim": True}}
        )
        await _ingest(fe, _event(channel="G1", channel_type="mpim"))
        assert [p["reason"] for _, p in forwarded] == ["mpim"]

    async def test_mention_in_a_channel(self, fe, forwarded):
        await _ingest(
            fe, _event(channel="C1", channel_type="channel", text=f"<@{OWN}> look")
        )
        assert [p["reason"] for _, p in forwarded] == ["mention"]
        assert forwarded[0][1]["text"] == f"<@{OWN}> look"

    async def test_mention_in_a_private_channel(self, fe, forwarded):
        await _ingest(
            fe, _event(channel="C2", channel_type="group", text=f"hi <@{OWN}>")
        )
        assert [p["reason"] for _, p in forwarded] == ["mention"]

    async def test_reply_in_own_thread_with_a_mention(self, fe, forwarded):
        await _ingest(
            fe,
            _event(
                channel="G1",
                channel_type="mpim",
                ts="100.5",
                thread_ts="100.0",
                parent_user_id=OWN,
                text=f"<@{OWN}> yes",
            ),
        )
        assert len(forwarded) == 1
        assert forwarded[0][1]["thread_ts"] == "100.0"

    async def test_reply_in_someone_elses_thread_in_a_dm(self, fe, forwarded):
        await _ingest(
            fe,
            _event(
                channel="D1",
                channel_type="im",
                ts="100.5",
                thread_ts="100.0",
                parent_user_id=COLLEAGUE,
            ),
        )
        assert len(forwarded) == 1

    async def test_an_agents_user_account_is_forwarded(self, fe, forwarded):
        await _ingest(fe, _event(channel="D2", channel_type="im", user=AGENT))
        assert [p["sender"] for _, p in forwarded] == [AGENT]

    async def test_an_allowed_sender_is_forwarded_and_still_runs(self, fe, forwarded):
        await _ingest(fe, _event(channel="D3", channel_type="im", user=ALLOWED))
        assert [p["sender"] for _, p in forwarded] == [ALLOWED]
        fe._on_message.assert_awaited_once()

    async def test_a_blocked_sender_is_forwarded_but_still_blocked(self, fe, forwarded):
        await _ingest(fe, _event(channel="D4", channel_type="im", user="U_BLOCKED"))
        assert [p["sender"] for _, p in forwarded] == ["U_BLOCKED"]
        fe._on_message.assert_not_awaited()

    async def test_files_are_named(self, fe, forwarded):
        await _ingest(
            fe,
            _event(
                channel="D1",
                channel_type="im",
                subtype="file_share",
                text="",
                files=[{"name": "a.png"}, {"title": "b"}, {}, "junk"],
            ),
        )
        assert forwarded[0][1]["files"] == ["a.png", "b"]

    async def test_a_replayed_event_says_so(self, fe, forwarded):
        await fe._ingest_event(_event(channel="D1", channel_type="im"), replayed=True)
        await _drain(fe)
        assert forwarded[0][1]["replayed"] is True

    async def test_a_user_token_install_needs_no_membership_lookup(
        self, monkeypatch, forwarded
    ):
        fe = _make("xoxp-tok")
        await _ingest(fe, _event(channel="D1", channel_type="im"))
        assert len(forwarded) == 1
        fe._app.client.conversations_info.assert_not_awaited()

    async def test_an_unresolvable_sender_name_falls_back_to_the_id(
        self, fe, forwarded
    ):
        fe._app.client.users_info = AsyncMock(side_effect=RuntimeError("down"))
        await _ingest(fe, _event(channel="D1", channel_type="im"))
        assert forwarded[0][1]["sender_name"] == COLLEAGUE

    async def test_a_shared_message_rides_along_and_a_typed_quote_does_not(
        self, fe, forwarded
    ):
        await _ingest(
            fe,
            _event(
                channel="D1",
                channel_type="im",
                text="> my own quote\nsee this",
                attachments=[
                    {
                        "channel_id": "C9",
                        "ts": "50.5",
                        "author_name": "bob",
                        "text": "the shared words",
                    }
                ],
                blocks=[
                    {
                        "type": "rich_text",
                        "elements": [
                            {
                                "type": "rich_text_quote",
                                "elements": [{"type": "text", "text": "my own quote"}],
                            }
                        ],
                    }
                ],
            ),
        )
        payload = forwarded[0][1]
        assert payload["shared"] == [
            {"channel": "C9", "ts": "50.5", "author": "bob", "text": "the shared words"}
        ]
        # The text field is not empty, so block content is not repeated.
        assert payload["extra"] == ""

    async def test_block_only_content_rides_along_when_the_text_is_empty(
        self, fe, forwarded
    ):
        await _ingest(
            fe,
            _event(
                channel="D1",
                channel_type="im",
                text="",
                blocks=[
                    {
                        "type": "section",
                        "text": {"type": "mrkdwn", "text": "only in blocks"},
                    }
                ],
            ),
        )
        assert "only in blocks" in forwarded[0][1]["extra"]
        # With a text field, the same blocks are not sent twice.
        await _ingest(
            fe,
            _event(
                channel="D1",
                channel_type="im",
                ts="100.2",
                text="typed",
                blocks=[
                    {
                        "type": "section",
                        "text": {"type": "mrkdwn", "text": "only in blocks"},
                    }
                ],
            ),
        )
        assert forwarded[1][1]["extra"] == ""


# ---------------------------------------------------------------------------
# What is not
# ---------------------------------------------------------------------------


class TestExcludes:
    async def test_untagged_channel_message(self, fe, forwarded):
        await _ingest(fe, _event(channel="C1", channel_type="channel"))
        assert forwarded == []

    async def test_reply_in_own_thread_without_a_mention(self, fe, forwarded):
        await _ingest(
            fe,
            _event(
                channel="G1",
                channel_type="mpim",
                ts="100.5",
                thread_ts="100.0",
                parent_user_id=OWN,
            ),
        )
        assert forwarded == []

    async def test_own_thread_known_from_our_own_posts(self, fe, forwarded):
        # No parent_user_id on the event: the bot's own sent ts says it opened it.
        fe._our_sent_timestamps.append("100.0")
        await _ingest(
            fe,
            _event(channel="D1", channel_type="im", ts="100.5", thread_ts="100.0"),
        )
        assert forwarded == []

    @pytest.mark.parametrize("sender", [OWNER, SLACKBOT])
    async def test_configured_skip_senders(self, fe, forwarded, sender):
        await _ingest(fe, _event(channel="D1", channel_type="im", user=sender))
        assert forwarded == []

    async def test_slackbot_is_skipped_with_no_skip_list(
        self, fe, forwarded, monkeypatch
    ):
        monkeypatch.delenv(direct_forward.SKIP_SENDERS_SETTING)
        await _ingest(fe, _event(channel="D1", channel_type="im", user=SLACKBOT))
        assert forwarded == []
        # ...and the list being empty is what lets everyone else through.
        await _ingest(fe, _event(channel="D1", channel_type="im", user=OWNER, ts="2.0"))
        assert [p["sender"] for _, p in forwarded] == [OWNER]

    async def test_the_bot_itself(self, fe, forwarded):
        await _ingest(
            fe,
            _event(channel="C1", channel_type="channel", user=OWN, text=f"<@{OWN}>"),
        )
        assert forwarded == []

    @pytest.mark.parametrize("bot_id", ["B_OTHER", "B_TRUSTED"])
    async def test_a_bot_post_without_a_user(self, fe, forwarded, bot_id):
        # Untrusted: dropped before the check. Trusted: it runs a turn, and it
        # is still no person addressing the bot.
        fe._pinned_allowed_bot_ids = {"B_TRUSTED"}
        await _ingest(
            fe,
            {
                "ts": "1.0",
                "text": f"<@{OWN}> alert",
                "channel": "C1",
                "channel_type": "channel",
                "subtype": "bot_message",
                "bot_id": bot_id,
            },
        )
        assert forwarded == []
        if bot_id == "B_TRUSTED":
            fe._on_message.assert_awaited_once()

    async def test_someone_elses_dm_the_bot_is_not_in(self, fe, forwarded):
        fe._app.client.conversations_info = AsyncMock(
            side_effect=SlackApiError("x", {"ok": False, "error": "channel_not_found"})
        )
        await _ingest(fe, _event(channel="DX", channel_type="im", text=f"<@{OWN}>"))
        assert forwarded == []

    async def test_a_button_replay_routing_mention_is_not_a_mention(
        self, fe, forwarded
    ):
        original = _event(channel="C1", channel_type="channel", user=ALLOWED)
        replay = dict(original, text=f"<@{OWN}> hello")
        await fe._ingest_event(replay, original_event=original, replayed=True)
        await _drain(fe)
        assert forwarded == []

    async def test_feature_off_by_default(self, fe, monkeypatch):
        monkeypatch.delenv(direct_forward.COMMAND_SETTING, raising=False)
        run = AsyncMock()
        monkeypatch.setattr(direct_forward, "run", run)
        await _ingest(fe, _event(channel="D1", channel_type="im"))
        assert fe._forward_tasks == set()
        run.assert_not_awaited()

    async def test_an_empty_command_is_off(self, fe, monkeypatch):
        monkeypatch.setenv(direct_forward.COMMAND_SETTING, "  ")
        run = AsyncMock()
        monkeypatch.setattr(direct_forward, "run", run)
        await _ingest(fe, _event(channel="D1", channel_type="im"))
        run.assert_not_awaited()


# ---------------------------------------------------------------------------
# A failed membership lookup: an alert, never a forward
# ---------------------------------------------------------------------------


class TestLookupError:
    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (
                SlackApiError("x", {"ok": False, "error": "ratelimited"}),
                "SlackApiError:ratelimited",
            ),
            (RuntimeError("socket reset"), "RuntimeError"),
        ],
    )
    async def test_alert_without_content(self, fe, forwarded, error, expected):
        fe._app.client.conversations_info = AsyncMock(side_effect=error)
        await _ingest(fe, _event(channel="D9", channel_type="im", text="secret words"))
        assert len(forwarded) == 1
        payload = forwarded[0][1]
        assert payload["kind"] == "lookup_error"
        assert payload["channel"] == "D9"
        assert payload["error"] == expected
        assert set(payload) == {"kind", "channel", "time", "error"}
        assert "secret" not in json.dumps(payload)
        assert COLLEAGUE not in json.dumps(payload)
        # Never cached, so the next message asks again.
        assert "D9" not in fe._own_dm

    def test_alert_time_is_utc(self):
        moment = datetime(2026, 11, 27, 19, 5, 0, tzinfo=timezone(timedelta(hours=8)))
        payload = direct_forward.alert_payload("D1", "X", now=moment)
        assert payload["time"] == "2026-11-27T11:05:00+00:00"

    def test_alert_time_defaults_to_now(self):
        before = datetime.now(UTC).replace(microsecond=0)
        stamp = datetime.fromisoformat(direct_forward.alert_payload("D1", "X")["time"])
        assert stamp >= before


# ---------------------------------------------------------------------------
# It never holds up, or breaks, the message
# ---------------------------------------------------------------------------


class TestNeverBlocks:
    async def test_the_turn_runs_while_the_forward_is_still_running(
        self, fe, monkeypatch
    ):
        monkeypatch.setenv(direct_forward.COMMAND_SETTING, "forward-cmd")
        release = asyncio.Event()
        started = asyncio.Event()

        async def slow(command: str, payload: dict) -> int:
            started.set()
            await release.wait()
            return 0

        monkeypatch.setattr(direct_forward, "run", slow)
        # Bounded: a message path that waited for the forward would hang here
        # forever, so it must fail as a timeout instead.
        await asyncio.wait_for(
            fe._ingest_event(_event(channel="D3", channel_type="im", user=ALLOWED)),
            timeout=5,
        )
        # The turn was handed off while the forward is still in flight.
        fe._on_message.assert_awaited_once()
        await started.wait()
        assert len(fe._forward_tasks) == 1
        release.set()
        await _drain(fe)
        assert fe._forward_tasks == set()

    async def test_a_failure_starting_the_forward_does_not_stop_the_turn(
        self, fe, monkeypatch, caplog
    ):
        def broken() -> str:
            raise RuntimeError("settings exploded")

        monkeypatch.setattr(direct_forward, "resolve_command", broken)
        with caplog.at_level(logging.ERROR, logger="claude_on_the_fly.slack"):
            await _ingest(fe, _event(channel="D3", channel_type="im", user=ALLOWED))
        fe._on_message.assert_awaited_once()
        assert "direct forward: could not start" in caplog.text

    async def test_a_failing_forward_task_is_logged(self, fe, monkeypatch, caplog):
        monkeypatch.setenv(direct_forward.COMMAND_SETTING, "forward-cmd")
        monkeypatch.setattr(
            direct_forward, "run", AsyncMock(side_effect=RuntimeError("boom"))
        )
        with caplog.at_level(logging.ERROR, logger="claude_on_the_fly.direct_forward"):
            await _ingest(fe, _event(channel="D3", channel_type="im", user=ALLOWED))
        fe._on_message.assert_awaited_once()
        assert "direct forward failed: boom" in caplog.text

    def test_a_cancelled_task_logs_nothing(self, caplog):
        task = MagicMock()
        task.cancelled.return_value = True
        direct_forward.log_task_failure(task)
        task.exception.assert_not_called()

    def test_a_clean_task_logs_nothing(self, caplog):
        task = MagicMock()
        task.cancelled.return_value = False
        task.exception.return_value = None
        with caplog.at_level(logging.ERROR):
            direct_forward.log_task_failure(task)
        assert caplog.text == ""


# ---------------------------------------------------------------------------
# A post an app made under a user account
# ---------------------------------------------------------------------------


def _app_post(**fields) -> dict:
    base = {
        "channel": "C1",
        "channel_type": "channel",
        "text": f"<@{OWN}> done",
        "bot_id": "B_APP",
        "bot_profile": {"id": "B_APP", "app_id": "A_APP"},
        "user": ALLOWED,
    }
    base.update(fields)
    return _event(**base)


class TestAppPosts:
    @pytest.mark.parametrize(
        ("sender", "turns"),
        [(ALLOWED, 1), (AGENT, 1), (COLLEAGUE, 0), ("U_BLOCKED", 0)],
    )
    async def test_a_mention_is_forwarded_once_and_meets_the_person_lists(
        self, fe, forwarded, sender, turns
    ):
        # A live person's own app post is that person's: the sender lists do
        # not matter to the forward, and they decide the turn as for a typed
        # message.
        await _ingest(fe, _app_post(user=sender))
        await _ingest(fe, _app_post(user=sender))
        assert [(p["reason"], p["sender"]) for _, p in forwarded] == [
            ("mention", sender)
        ]
        assert fe._on_message.await_count == turns

    @pytest.mark.parametrize("subtype", ["thread_broadcast", "file_share"])
    async def test_a_reply_also_sent_to_the_room_or_with_a_file(
        self, fe, forwarded, subtype
    ):
        await _ingest(fe, _app_post(subtype=subtype, thread_ts="50.1"))
        assert len(forwarded) == 1
        fe._on_message.assert_awaited_once()

    async def test_a_bots_own_post_is_not_forwarded(self, fe, forwarded):
        fe._app.client.users_info = AsyncMock(
            return_value={"user": {"name": "otherbot", "is_bot": True}}
        )
        await _ingest(fe, _app_post(user="U_OTHERBOT"))
        assert forwarded == []

    @pytest.mark.parametrize("fields", [{}, {"bot_id": None}])
    async def test_the_payload_names_the_app(self, fe, forwarded, fields):
        await _ingest(fe, _app_post(**fields))
        ((_, payload),) = forwarded
        assert (payload["sender"], payload["bot_id"]) == (ALLOWED, "B_APP")

    async def test_a_group_dm_message(self, fe, forwarded):
        await _ingest(fe, _app_post(channel="G1", channel_type="mpim", text="hi"))
        assert [p["reason"] for _, p in forwarded] == ["mpim"]
        fe._on_message.assert_awaited_once()

    async def test_a_replayed_copy_takes_the_kind_the_bridge_remembers(
        self, fe, forwarded
    ):
        fe._channel_types["G1"] = "mpim"
        post = _app_post(channel="G1", text="hi")
        del post["channel_type"]
        await fe._ingest_event(post, replayed=True)
        await _drain(fe)
        assert [(p["reason"], p["replayed"]) for _, p in forwarded] == [("mpim", True)]

    async def test_a_trusted_app_naming_a_user_is_forwarded_and_still_runs(
        self, fe, forwarded
    ):
        fe._pinned_allowed_bot_ids = {"B_APP"}
        await _ingest(fe, _app_post())
        assert len(forwarded) == 1
        fe._on_message.assert_awaited_once()

    async def test_a_card_allow_does_not_forward_the_post_again(
        self, fe, forwarded, monkeypatch
    ):
        # Forwarded when it is refused and raises the card. The Allow replays
        # it for its turn, and that copy is not forwarded a second time. The
        # account is closed, so the post stays the app's and needs the card.
        fe._app.client.users_info = AsyncMock(
            return_value={"user": {"name": "gone", "deleted": True}}
        )
        monkeypatch.setenv("SLACK_UNLISTED_BOTS", "ask")
        monkeypatch.setenv("SLACK_ALERT_TARGET", "C_ALERT")
        monkeypatch.delenv("SLACK_APPROVERS", raising=False)
        fe._pinned_owner_sender_ids = {OWNER}
        fe._app.client.chat_getPermalink = AsyncMock(return_value={"permalink": ""})
        fe._app.client.chat_update = AsyncMock()
        await _ingest(fe, _app_post(ts=f"{time.time():.6f}"))
        assert len(forwarded) == 1
        fe._on_message.assert_not_awaited()
        (nonce,) = fe._bot_cards
        await fe._on_bot_card_action(
            {
                "actions": [{"action_id": "cotf-bot-allow", "value": nonce}],
                "user": {"id": OWNER},
                "channel": {"id": "C_ALERT"},
                "message": {"ts": "9.9"},
            }
        )
        await _drain(fe)
        fe._on_message.assert_awaited_once()
        assert len(forwarded) == 1

    @pytest.mark.parametrize(("mode", "turns"), [("ask", 0), ("drop", 0), ("allow", 1)])
    async def test_every_unlisted_bots_mode_forwards_once(
        self, fe, forwarded, monkeypatch, mode, turns
    ):
        # A closed account's app stays a bot, so the mode decides its turn.
        monkeypatch.setenv("SLACK_UNLISTED_BOTS", mode)
        fe._app.client.users_info = AsyncMock(
            return_value={"user": {"name": "gone", "deleted": True}}
        )
        await _ingest(fe, _app_post())
        assert len(forwarded) == 1
        assert fe._on_message.await_count == turns

    @pytest.mark.parametrize("mode", ["ask", "drop", "allow"])
    async def test_no_unlisted_bots_mode_stops_a_live_persons_app_post(
        self, fe, forwarded, monkeypatch, mode
    ):
        monkeypatch.setenv("SLACK_UNLISTED_BOTS", mode)
        await _ingest(fe, _app_post())
        assert len(forwarded) == 1
        fe._on_message.assert_awaited_once()

    async def test_a_room_post_that_does_not_mention_the_bot(self, fe, forwarded):
        await _ingest(fe, _app_post(text="unrelated"))
        assert forwarded == []

    @pytest.mark.parametrize(
        "fields",
        [
            {"user": OWN},  # ours, through any app
            {"user": SLACKBOT},
            {"user": ""},
            {"user": None},
            {"user": "B_APP"},  # a bot id is not a user account
            {"subtype": "bot_message"},
            {"subtype": "message_changed"},
            {"channel": ""},
        ],
    )
    async def test_what_is_never_forwarded(self, fe, forwarded, fields):
        if fields.get("user") == "B_APP":
            # Slack knows no such user.
            fe._app.client.users_info = AsyncMock(
                side_effect=RuntimeError("user_not_found")
            )
        await _ingest(fe, _app_post(**fields))
        assert forwarded == []
        fe._on_message.assert_not_awaited()

    async def test_a_skipped_senders_app_post_still_runs_its_turn(self, fe, forwarded):
        # The skip list keeps a sender out of the forward only.
        await _ingest(fe, _app_post(user=OWNER))
        assert forwarded == []
        fe._on_message.assert_awaited_once()

    async def test_our_own_app_is_never_forwarded(self, fe, forwarded):
        fe._own_bot_id = "B_APP"
        await _ingest(fe, _app_post())
        assert forwarded == []

    async def test_with_the_command_unset_nothing_changes(self, fe, monkeypatch):
        monkeypatch.delenv(direct_forward.COMMAND_SETTING, raising=False)
        run = AsyncMock()
        monkeypatch.setattr(direct_forward, "run", run)
        await _ingest(fe, _app_post())
        run.assert_not_awaited()
        fe._on_message.assert_awaited_once()


# ---------------------------------------------------------------------------
# The pure selection rule
# ---------------------------------------------------------------------------


class TestAddressed:
    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"channel_type": "im", "text": "hi"}, "im"),
            ({"channel_type": "mpim", "text": "hi"}, "mpim"),
            ({"channel_type": "channel", "text": "hi"}, None),
            ({"channel_type": "channel", "text": "<@B> hi"}, "mention"),
            ({"channel_type": "", "text": "<@B> hi"}, "mention"),
            ({"channel_type": "channel", "text": "<@BX> hi"}, None),
            (
                {
                    "channel_type": "im",
                    "text": "hi",
                    "thread_ts": "1",
                    "in_own_thread": True,
                },
                None,
            ),
            (
                {
                    "channel_type": "im",
                    "text": "<@B>",
                    "thread_ts": "1",
                    "in_own_thread": True,
                },
                "im",
            ),
            # The root of the bot's own thread is not a reply in it.
            (
                {
                    "channel_type": "im",
                    "text": "hi",
                    "thread_ts": "2",
                    "in_own_thread": True,
                },
                "im",
            ),
        ],
    )
    def test_rule(self, kwargs, expected):
        args = {"own_id": "B", "ts": "2", "thread_ts": "", "in_own_thread": False}
        args.update(kwargs)
        assert direct_forward.addressed(**args) == expected


# ---------------------------------------------------------------------------
# Running the command
# ---------------------------------------------------------------------------


class TestRun:
    async def test_the_payload_arrives_on_stdin(self, tmp_path):
        out = tmp_path / "got.json"
        payload = {"kind": "message", "channel": "D1", "ts": "1.0", "text": "héllo"}
        rc = await direct_forward.run(f"cat > {out}", payload)
        assert rc == 0
        assert json.loads(out.read_text(encoding="utf-8")) == payload

    async def test_a_nonzero_exit_is_logged(self, caplog):
        with caplog.at_level(
            logging.WARNING, logger="claude_on_the_fly.direct_forward"
        ):
            rc = await direct_forward.run("cat >/dev/null; exit 3", {"channel": "D1"})
        assert rc == 3
        assert "exited 3" in caplog.text

    async def test_a_command_that_cannot_start_is_logged(self, caplog):
        with (
            patch(
                "claude_on_the_fly.direct_forward.asyncio.create_subprocess_shell",
                AsyncMock(side_effect=OSError("no shell")),
            ),
            caplog.at_level(logging.ERROR, logger="claude_on_the_fly.direct_forward"),
        ):
            rc = await direct_forward.run("x", {"channel": "D1", "kind": "message"})
        assert rc is None
        assert "could not start" in caplog.text

    async def test_it_starts_in_its_own_session(self):
        proc = MagicMock()
        proc.communicate = AsyncMock(return_value=(None, None))
        proc.returncode = 0
        spawn = AsyncMock(return_value=proc)
        with patch(
            "claude_on_the_fly.direct_forward.asyncio.create_subprocess_shell", spawn
        ):
            await direct_forward.run("x", {})
        assert spawn.await_args.kwargs["start_new_session"] is True
