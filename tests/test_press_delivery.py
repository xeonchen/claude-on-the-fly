"""Tests for `slack.thread_delivery_presses`: an owner's button press in a held DM
thread goes to the same command as a typed reply, and a turn starts only when it was
not delivered.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_on_the_fly import slack as slack_mod
from claude_on_the_fly import thread_delivery
from claude_on_the_fly.slack import SlackFrontend, _session_key
from claude_on_the_fly.source_event import SourceEvent
from claude_on_the_fly.turns import PendingTurn

OWNER = "U_OWNER"
OTHER = "U_OTHER"
ROOT = "1000000000.000100"
MENU = "1000000050.000100"
BLOCK = "yujin-ask:2026-12-24-ae9c:Q-BLC"
KEY = f"D1:{MENU}:{BLOCK}"
CHAT = _session_key("D1", ROOT)
STAY = """echo '{"eyes_stay": true}'"""
RECEIPT = """echo '{"receipt": "got it"}'"""
LOST = (
    "A restart may have cut off your button press%s. "
    "Please type your answer here if nobody has acted on it."
)


def _make() -> SlackFrontend:
    with patch("claude_on_the_fly.slack.AsyncApp") as app_cls:
        app = MagicMock()
        client = app.client = MagicMock()
        client.users_info = AsyncMock(return_value={"user": {"name": "owner"}})
        client.conversations_info = AsyncMock(return_value={"channel": {"is_im": True}})
        client.conversations_replies = AsyncMock(
            return_value={"messages": [{"ts": ROOT, "user": OWNER, "text": "root"}]}
        )
        client.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "9.9"})
        client.chat_update = AsyncMock(return_value={"ok": True})
        client.reactions_add = AsyncMock()
        client.reactions_remove = AsyncMock()
        app_cls.return_value = app
        frontend = SlackFrontend(
            "xapp-tok", "xoxb-tok", "U_SELF", allowed_user_ids={OWNER, OTHER}
        )
    frontend._on_message = AsyncMock()
    frontend._respond_ephemeral = AsyncMock()
    return frontend


@pytest.fixture
def fe(monkeypatch, tmp_path) -> SlackFrontend:
    (tmp_path / f"dm-owner-{ROOT.replace('.', '-')}.md").write_text("held")
    monkeypatch.setattr(slack_mod, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("SLACK_OWNER_SENDER_IDS", OWNER)
    monkeypatch.setenv(thread_delivery.CLAIMS_SETTING, str(tmp_path))
    monkeypatch.setenv(thread_delivery.PRESSES_SETTING, "true")
    monkeypatch.setattr(slack_mod, "PRESS_ASK_PAUSES_S", (0.01, 0.02), raising=False)
    return _make()


@pytest.fixture
def command(monkeypatch, tmp_path):
    def use(body: str) -> None:
        monkeypatch.setenv(
            thread_delivery.COMMAND_SETTING, f"cat >> {tmp_path}/stdin; {body}"
        )

    return use


def _press(
    *, user=OWNER, block=BLOCK, thread=ROOT, channel="D1", action_ts="1000000060.0001"
) -> dict:
    return {
        "type": "block_actions",
        "team": {"id": "T1"},
        "api_app_id": "A1",
        "user": {"id": user, "name": "gary"},
        "channel": {"id": channel},
        "response_url": "https://hooks.slack.com/actions/9",
        "message": {
            "ts": MENU,
            "thread_ts": thread,
            "user": "U_SELF",
            "text": "ask",
            "blocks": [
                {
                    "type": "actions",
                    "block_id": block,
                    "elements": [
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": "Q-BLC A"},
                            "action_id": "cotf-sugg:0",
                        }
                    ],
                }
            ],
        },
        "actions": [
            {
                "action_id": "cotf-sugg:0",
                "block_id": block,
                "value": "v",
                "action_ts": action_ts,
                "text": {"type": "plain_text", "text": "Q-BLC A"},
            }
        ],
    }


async def _settle(fe: SlackFrontend) -> None:
    while fe._deliveries:
        await asyncio.gather(*fe._deliveries.values(), return_exceptions=True)
        await asyncio.sleep(0)


async def _do(fe: SlackFrontend, *presses: dict) -> None:
    await asyncio.gather(*(fe._on_suggestion_action(p) for p in presses))
    await _settle(fe)


def _rows(name: str) -> list[dict]:
    path = slack_mod.DATA_DIR / "state" / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _ledger() -> list[dict]:
    return _rows("slack.button-presses.jsonl")


def _states() -> list[str]:
    return [r["state"] for r in _rows("slack.press-deliveries.jsonl")]


def _posts(fe: SlackFrontend) -> list[str]:
    return [c.kwargs["text"] for c in fe._app.client.chat_postMessage.call_args_list]


def _eyes(fe: SlackFrontend) -> tuple[int, int]:
    client = fe._app.client
    return tuple(
        sum(
            c.kwargs["name"] == "eyes" and c.kwargs["timestamp"] == MENU
            for c in call.call_args_list
        )
        for call in (client.reactions_add, client.reactions_remove)
    )


def _bookkeeping(fe: SlackFrontend) -> tuple:
    return (
        {k: list(v) for k, v in fe._pending_msg.items() if v},
        {k: list(v) for k, v in fe._pending_reply_suppressed.items() if v},
        dict(fe._tap_turns),
        dict(fe._reply_counts),
        {k: len(v) for k, v in fe._sender_turn_times.items() if v},
    )


# --- answer 1: what counts as delivered


async def test_answer1_a_delivered_press_starts_no_turn(fe, command, tmp_path):
    command(STAY)
    await _do(fe, _press())
    fe._on_message.assert_not_called()
    assert json.loads((tmp_path / "stdin").read_text()) == {
        "channel": "D1",
        "thread_ts": ROOT,
        "ts": MENU,
        "eyes_can_stay": True,
        "press": KEY,
    }
    assert _posts(fe) == []
    assert _eyes(fe) == (1, 0)  # on the menu, for the command's side to remove
    assert _states() == ["started", "delivered"]


async def test_answer1_a_receipt_is_posted_and_takes_the_eyes_off(fe, command):
    command(RECEIPT)
    await _do(fe, _press())
    assert _posts(fe) == ["got it"]
    assert _eyes(fe) == (1, 1)


@pytest.mark.parametrize("body", ["exit 1", "exit 3", "echo not-json", "sleep 30"])
async def test_answers_1_and_2_not_delivered_is_todays_turn_with_the_key(
    fe, command, monkeypatch, body
):
    monkeypatch.setattr(thread_delivery, "TIMEOUT_S", 0.3)
    command(body)
    await _do(fe, _press())
    fe._on_message.assert_awaited_once()
    call = fe._on_message.call_args
    assert call.args[0] == CHAT and call.args[1].endswith(" Q-BLC A")
    source = call.kwargs["source_event"]
    assert (source.via, source.ts, source.thread_ts) == ("button", MENU, ROOT)
    assert source.payload(replayed=False)["press"] == f"button-pressed:{KEY}"
    assert _states() == ["started", "turn"]
    assert len(_ledger()) == 1
    # The turn takes the eyes over and removes them.
    assert _eyes(fe) == (1, 0)
    await fe.notify_start(call.args[0], message=call.kwargs["message"])
    await fe.notify_complete(call.args[0])
    assert _eyes(fe)[1] == 1


async def test_a_turn_that_could_not_start_keeps_no_eyes(fe, command):
    command("exit 1")
    fe._on_message.side_effect = RuntimeError("no")
    await _do(fe, _press())
    assert _eyes(fe) == (1, 1)


# --- answers 2 and 4: one press, one id; who pressed


async def test_answer2_two_presses_at_once_are_one_delivery(fe, command, tmp_path):
    command(STAY)
    await _do(fe, _press(), _press(action_ts="1000000060.0002"))
    assert (tmp_path / "stdin").read_text().count('"press"') == 1
    assert len(_ledger()) == 1
    fe._on_message.assert_not_called()


async def test_two_menus_in_one_message_are_two_deliveries(fe, command, tmp_path):
    command(f"sleep 0.2; {STAY}")
    await _do(fe, _press(), _press(block="menu-b"))
    assert (tmp_path / "stdin").read_text().count('"press"') == 2


@pytest.mark.parametrize(
    "fields",
    [
        {"user": OTHER},  # not the owner
        {"thread": "1000000040.000100"},  # no claim file
        {"thread": None},  # a menu at the root
        {"channel": "C1"},  # not a DM
    ],
)
async def test_answers_3_to_5_everything_else_keeps_todays_path(
    fe, command, tmp_path, fields
):
    command(STAY)
    await _do(fe, _press(**fields))
    fe._on_message.assert_awaited_once()
    assert fe._on_message.call_args.kwargs["source_event"].press == ""
    assert not (tmp_path / "stdin").exists()
    assert _states() == []


async def test_a_press_the_ledger_did_not_take_is_never_handed_over(
    fe, command, tmp_path
):
    (tmp_path / "data/state/slack.button-presses.jsonl").mkdir(parents=True)
    command(STAY)
    await _do(fe, _press())
    fe._on_message.assert_awaited_once()
    assert not (tmp_path / "stdin").exists()
    fe._respond_ephemeral.assert_awaited_once_with(
        "https://hooks.slack.com/actions/9",
        slack_mod.PRESS_NOT_COUNTED["ledger-write-failed"],
    )


async def test_a_start_that_cannot_be_recorded_is_todays_path(fe, command, tmp_path):
    (tmp_path / "data/state/slack.press-deliveries.jsonl").mkdir(parents=True)
    command(STAY)
    await _do(fe, _press())
    fe._on_message.assert_awaited_once()
    assert not (tmp_path / "stdin").exists()


# --- the switch


@pytest.mark.parametrize("value", [None, "", "false", "0", "off", "no"])
async def test_off_is_the_default_and_changes_nothing(
    fe, command, monkeypatch, tmp_path, value
):
    if value is None:
        monkeypatch.delenv(thread_delivery.PRESSES_SETTING)
    else:
        monkeypatch.setenv(thread_delivery.PRESSES_SETTING, value)
    command(STAY)
    order: list[str] = []
    fe._on_message.side_effect = lambda *a, **k: order.append("turn")
    fe._app.client.chat_update.side_effect = lambda **k: order.append("retire")
    await _do(fe, _press())
    assert order == ["turn", "retire"]
    assert not (tmp_path / "stdin").exists() and _states() == []
    call = fe._on_message.call_args
    assert "press" not in call.kwargs["source_event"].payload(replayed=False)
    assert _eyes(fe) == (0, 0)
    row = _ledger()[0]
    assert row.pop("press_id") and row.pop("recorded_at")
    assert row == {
        "v": 1,
        "action_ts": "1000000060.0001",
        "team_id": "T1",
        "api_app_id": "A1",
        "user_id": OWNER,
        "display": "gary",
        "channel": "D1",
        "message_ts": MENU,
        "thread_ts": ROOT,
        "message_user": "U_SELF",
        "message_bot_id": "",
        "block_id": BLOCK,
        "action_id": "cotf-sugg:0",
        "value": "v",
        "label": "Q-BLC A",
    }


# --- condition 4: nothing left behind, and the check mark first


async def test_condition4_a_delivered_press_leaves_nothing_for_a_turn(fe, command):
    command(STAY)
    before = _bookkeeping(fe)
    await _do(fe, _press())
    assert _bookkeeping(fe) == before
    # A typed message in the same thread then pairs with itself, not the menu.
    typed = "1000000070.000100"
    command("exit 1")
    await fe._ingest_event(
        {
            "channel": "D1",
            "channel_type": "im",
            "ts": typed,
            "thread_ts": ROOT,
            "user": OWNER,
            "text": "typed",
        }
    )
    await _settle(fe)
    assert list(fe._pending_msg[CHAT]) == [("D1", typed)]
    assert fe._reply_counts[CHAT] == 1


async def test_condition4_the_mark_is_set_before_the_delivery(fe, command, tmp_path):
    command(STAY)
    seen: list[tuple] = []

    async def update(**_kwargs) -> dict:
        await asyncio.sleep(0.1)
        seen.append((len(_ledger()), _states(), (tmp_path / "stdin").exists()))
        return {"ok": True}

    fe._app.client.chat_update.side_effect = update
    await _do(fe, _press())
    assert seen == [(1, ["started"], False)]
    assert (tmp_path / "stdin").exists()


async def test_a_hung_mark_does_not_hold_the_delivery(
    fe, command, monkeypatch, tmp_path
):
    monkeypatch.setattr(thread_delivery, "MARK_WAIT_S", 0.05)
    command(STAY)

    async def hang(**_kwargs) -> dict:
        await asyncio.sleep(30)
        return {}

    fe._app.client.chat_update.side_effect = hang
    began = time.monotonic()
    handler = asyncio.create_task(fe._on_suggestion_action(_press()))
    await asyncio.sleep(0.02)
    await _settle(fe)
    assert time.monotonic() - began < 1
    assert _states() == ["started", "delivered"]
    handler.cancel()


# --- condition 1: the pick-up after a restart


async def _stopped_during(fe: SlackFrontend, command) -> None:
    """A press whose command was running when the process stopped."""
    command("sleep 30")
    await fe._on_suggestion_action(_press())
    await asyncio.sleep(0.1)
    for task in list(fe._deliveries.values()):
        task.cancel()
    await _settle(fe)
    fe._on_message.assert_not_called()
    assert _states() == ["started"]


async def _restarted(again: SlackFrontend | None = None) -> SlackFrontend:
    again = again or _make()
    again._read_cut_off_presses()
    again._start_press_pickup()
    if again._press_pickup is not None:
        await again._press_pickup
    return again


async def test_condition1_a_young_press_takes_todays_path_once(fe, command, caplog):
    await _stopped_during(fe, command)
    caplog.clear()  # in a whole run the logger is already at INFO, so the first press's line is here
    with caplog.at_level(logging.INFO):
        again = await _restarted()
    again._on_message.assert_awaited_once()
    call = again._on_message.call_args
    source = call.kwargs["source_event"]
    assert call.args[0] == CHAT and call.args[1].endswith(" Q-BLC A")
    assert source.press == f"button-pressed:{KEY}" and source.user == OWNER
    assert again._sessions[CHAT] == ("D1", ROOT)
    # The checker wants exactly one "(button)" line per press: the first one.
    assert not any(r.getMessage().endswith("(button)") for r in caplog.records)
    assert len(_ledger()) == 1
    third = await _restarted()
    third._on_message.assert_not_called()


async def test_condition1_an_old_press_is_asked_again_in_one_line(
    fe, command, monkeypatch
):
    await _stopped_during(fe, command)
    monkeypatch.setattr(slack_mod, "PRESS_PICKUP_S", 0)
    again = await _restarted()
    again._on_message.assert_not_called()
    assert _posts(again) == [LOST % ' "Q-BLC A"']
    post = again._app.client.chat_postMessage.call_args.kwargs
    assert (post["channel"], post["thread_ts"]) == ("D1", ROOT)
    assert _eyes(again) == (0, 1)
    assert _posts(await _restarted()) == []


@pytest.mark.parametrize("change", ["owner", "blocked"])
async def test_a_press_of_someone_no_longer_owner_runs_no_turn_after_a_restart(
    fe, command, monkeypatch, change
):
    await _stopped_during(fe, command)
    again = _make()
    if change == "owner":
        monkeypatch.setenv("SLACK_OWNER_SENDER_IDS", OTHER)
    else:
        again._pinned_blocked_senders = {OWNER}
    await _restarted(again)
    again._on_message.assert_not_called()
    assert _posts(again) == [LOST % ' "Q-BLC A"']
    assert _states()[-1] == "asked"


async def test_condition1_a_question_that_could_not_be_posted_is_asked_next_time(
    fe, command, monkeypatch
):
    await _stopped_during(fe, command)
    monkeypatch.setattr(slack_mod, "PRESS_PICKUP_S", 0)
    again = _make()
    again._app.client.chat_postMessage.side_effect = OSError("no network")
    await _restarted(again)
    assert len(_posts(again)) == 3  # one try and one after each pause, no more
    assert _states() == ["started"]
    assert _posts(await _restarted()) == [LOST % ' "Q-BLC A"']


async def test_h1_a_post_that_fails_is_tried_again_and_holds_nothing_up(
    fe, command, monkeypatch
):
    monkeypatch.setattr(slack_mod, "PRESS_ASK_PAUSES_S", (0.2, 0.2))
    await _stopped_during(fe, command)
    await _stopped_after_another(fe, command)
    path = slack_mod.DATA_DIR / "state/slack.press-deliveries.jsonl"
    old, young = _rows(path.name)
    path.write_text(json.dumps({**old, "at": 1}) + "\n" + json.dumps(young) + "\n")
    again = _make()
    turn_at: list[int] = []
    again._on_message.side_effect = lambda *a, **k: turn_at.append(len(_posts(again)))
    ok = {"ok": True, "ts": "9.9"}
    again._app.client.chat_postMessage.side_effect = [OSError("no network"), ok]
    await _restarted(again)
    assert turn_at == [0]  # the young press did not wait for the older one's post
    assert _posts(again) == [LOST % ' "Q-BLC A"'] * 2
    assert _states()[-1] == "asked"


async def _start(again: SlackFrontend) -> AsyncMock:
    on_message = AsyncMock()
    with (
        patch.object(slack_mod, "AsyncSocketModeHandler") as handler,
        patch("claude_on_the_fly.recover.serve", AsyncMock()),
        patch.object(again, "_warm_skills", AsyncMock()),
    ):
        handler.return_value.start_async = AsyncMock()
        await again.start(on_message)
        await asyncio.sleep(0.05)
    return on_message


async def _hello(again: SlackFrontend) -> None:
    with patch.object(again, "_start_catchup"):
        await again._on_socket_message(MagicMock(), {"type": "hello"}, None)
    if again._press_pickup is not None:
        await again._press_pickup


async def test_h1_the_pick_up_waits_for_the_hello_and_runs_once(fe, command):
    await _stopped_during(fe, command)
    again = _make()
    on_message = await _start(again)
    on_message.assert_not_called()  # read, but not run: no connection yet
    # A press this process takes before the hello is not one the last one left.
    command(STAY)
    await _do(again, _press(block="menu-b"))
    await _hello(again)
    await _hello(again)
    sources = [c.kwargs["source_event"].press for c in on_message.call_args_list]
    assert sources == [f"button-pressed:{KEY}"]


async def test_h1_a_hello_for_another_app_runs_nothing(fe, command):
    await _stopped_during(fe, command)
    again = _make()
    again._read_cut_off_presses()
    again._app_token = "xapp-1-A111-1-x"
    hello = {"type": "hello", "connection_info": {"app_id": "A222"}}
    with patch.object(again, "_start_catchup"):
        await again._on_socket_message(MagicMock(), hello, None)
    assert again._press_pickup is None


async def test_h1_the_turn_runs_in_the_dms_workspace_without_a_lookup(fe, command):
    await _stopped_during(fe, command)
    again = _make()
    again._app.client.conversations_info.side_effect = OSError("no network")
    await _restarted(again)
    again._on_message.assert_awaited_once()
    assert again.workspace_name(CHAT) == f"slack/dm/{OWNER}"


GOOD = {
    "state": "started",
    "channel": "D1",
    "message_ts": MENU,
    "block_id": BLOCK,
    "thread_ts": ROOT,
}


@pytest.mark.parametrize(
    "odd",
    [
        {"channel": ["D1"]},
        {"channel": None},
        {"message_ts": 7},
        {"block_id": {"a": 1}},
        {"thread_ts": None},
        {"at": "yesterday"},
        {"at": None},
        {"at": True},
        "[1, 2]",
        '{"state": "sta',
    ],
)
async def test_h2_an_odd_line_costs_no_other_press(fe, command, caplog, odd):
    await _stopped_during(fe, command)
    path = slack_mod.DATA_DIR / "state/slack.press-deliveries.jsonl"
    if isinstance(odd, dict):
        odd = json.dumps({**GOOD, "at": time.time(), "block_id": "x", **odd})
    path.write_text(odd + "\n" + path.read_text())
    again = _make()
    on_message = await _start(again)
    await _hello(again)
    on_message.assert_awaited_once()
    assert on_message.call_args.kwargs["source_event"].press == f"button-pressed:{KEY}"
    assert _posts(again) == []
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "dropped 1 line" in errors[0]


async def test_h2_an_unreadable_record_is_an_error_line_and_the_bridge_listens(
    fe, command, caplog
):
    (slack_mod.DATA_DIR / "state/slack.press-deliveries.jsonl").mkdir(parents=True)
    again = _make()
    await _start(again)
    assert again._app.event.called
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any("cannot read" in e for e in errors)


async def test_h2_nothing_in_the_record_reaches_start(fe, monkeypatch, caplog):
    def broken(_self):
        raise TypeError("something not thought of")

    monkeypatch.setattr(slack_mod.button_presses.PressDeliveries, "unfinished", broken)
    again = _make()
    await _start(again)
    assert again._app.event.called and again._app.action.called
    assert any(r.levelno == logging.ERROR for r in caplog.records)


async def test_h2_one_failing_press_does_not_stop_the_next(fe, command, caplog):
    await _stopped_during(fe, command)
    await _stopped_after_another(fe, command)
    path = slack_mod.DATA_DIR / "state/slack.button-presses.jsonl"
    first, second = _ledger()
    del first["user_id"]
    path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    again = await _restarted()
    again._on_message.assert_awaited_once()
    press = again._on_message.call_args.kwargs["source_event"].press
    assert press.endswith(":menu-b")
    assert any(r.levelno == logging.ERROR for r in caplog.records)


@pytest.mark.parametrize(
    "label, named",
    [
        ("Q-BLC A", ' "Q-BLC A"'),
        ("加，現在", ' "加 現在"'),
        ("<@U123> <!channel> @here #general", ' "U123 channel here general"'),
        ("<https://x.example/a|go>", ' "https x example a go"'),
        ("see x.example", ' "see x example"'),
        ("*b* _i_ ~s~ `c` :eyes: &lt;\n> q", ' "b i s c eyes lt q"'),
        ("***", ""),
        ("", ""),
        (None, ""),
        ("a" * 200, f' "{"a" * 75}"'),
    ],
)
async def test_the_line_names_the_button_with_no_markup(
    fe, command, monkeypatch, label, named
):
    await _stopped_during(fe, command)
    monkeypatch.setattr(slack_mod, "PRESS_PICKUP_S", 0)
    path = slack_mod.DATA_DIR / "state/slack.button-presses.jsonl"
    path.write_text(json.dumps({**_ledger()[0], "label": label}) + "\n")
    assert _posts(await _restarted()) == [LOST % named]


# --- the saved turn


def test_m4_a_typed_turn_is_saved_as_the_installed_version_saves_it():
    """0a6a6a6 reads no source at all from a block with a field it does not know, so
    an empty `press` is left out of `source_event`. The outer `press` came with
    d383505: 0a6a6a6 does not write it, and passes over it when it reads."""
    saved = (
        '{"turn_id": "t1", "chat_id": 7, "text": "do the thing", "route": '
        '{"channel": "C1"}, "session": null, "compact": false, "phase": "queued", '
        '"recorded_at": 1000.0, "replays": 0, "press": null, "source_event": {"platform": '
        '"slack", "channel_id": "C1", "ts": "1.5", "thread_ts": "1.0", "text": '
        '"original", "user": "", "bot_id": "", "app_id": "", "subtype": "", '
        '"bot_profile_app_id": "", "bot_profile_user_id": "", "is_forwarded": false, "is_replayed": false, "via": ""}}'
    )
    turn = PendingTurn(
        chat_id=7,
        text="do the thing",
        turn_id="t1",
        recorded_at=1000.0,
        route={"channel": "C1"},
        source_event=SourceEvent("slack", "C1", "1.5", "1.0", "original"),
    )
    assert json.dumps(turn.to_dict()) == saved
    assert PendingTurn.from_dict(json.loads(saved)) == turn
    assert turn.source_event is not None
    pressed = replace(turn, source_event=replace(turn.source_event, press="k"))
    assert PendingTurn.from_dict(pressed.to_dict()) == pressed


@pytest.mark.parametrize("body", ["exit 1", STAY])
async def test_condition1_a_begun_turn_or_a_delivery_is_never_rerun(fe, command, body):
    command(body)
    await _do(fe, _press())
    again = await _restarted()
    again._on_message.assert_not_called()
    assert _posts(again) == []


async def test_condition1_the_turn_is_recorded_before_it_starts(fe, command):
    command("exit 1")
    seen: list[list[str]] = []
    fe._on_message.side_effect = lambda *a, **k: seen.append(_states())
    await _do(fe, _press())
    assert seen == [["started", "turn"]]


async def test_a_press_without_its_ledger_line_is_asked_again(fe, command):
    await _stopped_during(fe, command)
    path = slack_mod.DATA_DIR / "state/slack.button-presses.jsonl"
    path.write_text(path.read_text() * 2)  # two lines: which one is his?
    again = await _restarted()
    again._on_message.assert_not_called()
    assert _posts(again) == [LOST % ""]


async def test_the_record_keeps_only_the_open_ones_over_a_restart(fe, command):
    command(STAY)
    await _do(fe, _press())
    await _stopped_after_another(fe, command)
    await _restarted()
    rows = _rows("slack.press-deliveries.jsonl")
    assert [(r["block_id"], r["state"]) for r in rows] == [
        ("menu-b", "started"),
        ("menu-b", "turn"),
    ]
    assert all(time.time() - r["at"] < 60 for r in rows)
    assert "Q-BLC A" not in json.dumps(rows)  # ids only, never his words


async def _stopped_after_another(fe: SlackFrontend, command) -> None:
    command("sleep 30")
    await fe._on_suggestion_action(_press(block="menu-b"))
    await asyncio.sleep(0.1)
    for task in list(fe._deliveries.values()):
        task.cancel()
    await _settle(fe)


# --- condition 2: the key


async def test_condition2_the_key_has_colons_as_the_checker_takes_it(fe, command):
    command("exit 1")
    await _do(fe, _press())
    press = fe._on_message.call_args.kwargs["source_event"].press
    prefix, channel, ts, block = press.split(":", 3)
    assert (prefix, channel, ts, block) == ("button-pressed", "D1", MENU, BLOCK)
