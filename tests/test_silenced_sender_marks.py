"""A silenced sender's mark stays with the message it belongs to.

The bridge keeps one "reply suppressed" mark per pending message and used to
hand it to whichever turn started next. A turn that answers no message -- the
compaction queued ahead of a message, a slash command, the skill picker -- then
took the message's mark, and the message's own reply went out. That is how a
silenced sender's room got a post on 2026-11-05 (ticket a4e0).

These run the real Slack frontend and the real orchestrator end to end, with
the Slack client and the agent replaced by mocks: nothing here opens a socket,
and the tokens are fake.
"""

from __future__ import annotations

import asyncio
from collections import deque
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_on_the_fly import agent
from claude_on_the_fly import orchestrator as orch_mod
from claude_on_the_fly.agent import Compaction, Response
from claude_on_the_fly.approvals import ApprovalRequest
from claude_on_the_fly.orchestrator import Orchestrator, Turn
from claude_on_the_fly.slack import SlackFrontend, _session_key
from claude_on_the_fly.turns import MAX_REPLAYS

ROOM = "D0SILENTROOM"
THREAD = "1790000000.000100"
SILENT = "U0SILENT"
SPEAKER = "U0SPEAKER"
POSTING_METHODS = ("chat_postMessage", "chat_postEphemeral", "files_upload_v2")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Journal and workspaces in tmp, and no real credential reachable."""
    monkeypatch.setattr(orch_mod, "DATA_DIR", tmp_path)
    for name in (
        "SLACK_APP_TOKEN",
        "SLACK_BOT_TOKEN",
        "SLACK_TOKEN",
        "SLACK_USER_TOKEN",
        "JOBS_SLACK_TOKEN",
        "SLACK_SILENT_SENDER_IDS",
        "COTF_AUTO_COMPACT_PCT",
    ):
        monkeypatch.delenv(name, raising=False)


def _frontend(token: str = "xoxp-fake") -> SlackFrontend:
    with patch("claude_on_the_fly.slack.AsyncApp") as app_cls:
        app = MagicMock()
        client = MagicMock()
        for name in (
            "chat_postEphemeral",
            "chat_update",
            "files_upload_v2",
            "reactions_add",
            "reactions_remove",
            "assistant_threads_setStatus",
            "users_info",
            "conversations_members",
        ):
            setattr(client, name, AsyncMock(return_value={"ok": True}))
        client.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "9.9"})
        client.conversations_info = AsyncMock(
            return_value={"ok": True, "channel": {"id": ROOM, "is_im": True}}
        )
        client.conversations_replies = AsyncMock(return_value={"messages": []})
        client.conversations_history = AsyncMock(return_value={"messages": []})
        app.client = client
        app_cls.return_value = app
        fe = SlackFrontend(
            app_token="xapp-fake",
            token=token,
            user_id="UBOT",
            allowed_user_ids={"*"},
            silent_sender_ids={SILENT},
        )
    fe._resolve_sender = AsyncMock(return_value="someone")  # type: ignore[method-assign]
    fe._resolve_session_metadata = AsyncMock()  # type: ignore[method-assign]
    return fe


def _event(user: str, ts: str, text: str = "hello") -> dict:
    return {
        "type": "message",
        "user": user,
        "text": text,
        "channel": ROOM,
        "channel_type": "im",
        "ts": ts,
        "thread_ts": THREAD,
    }


def _posts(
    fe: SlackFrontend,
    respond: AsyncMock | None = None,
    ack: AsyncMock | None = None,
) -> list[str]:
    """The text of every post into the room, of any kind.

    Bolt's `respond` (it posts to the command's response_url, an ephemeral by
    default) counts as a post on every call. Its `ack` counts only when it
    carries something: a bare `ack()` is the receipt Slack requires and shows
    nothing, but `ack("text")` or `ack(text=...)` is a reply the sender sees.
    """
    client = fe._app.client
    found = []
    for name in POSTING_METHODS:
        for call in getattr(client, name).await_args_list:
            if call.kwargs.get("channel") == ROOM:
                found.append(str(call.kwargs.get("text", "")))
    if respond is not None:
        for call in respond.await_args_list:
            found.append(str(call.args[0] if call.args else call.kwargs))
    if ack is not None:
        for call in ack.await_args_list:
            if call.args or call.kwargs:
                found.append(str(call.args[0] if call.args else call.kwargs))
    return found


def _wired() -> tuple[SlackFrontend, Orchestrator]:
    fe = _frontend()
    orch = Orchestrator(fe, "slack")
    fe._on_message = orch.on_message
    fe.set_orchestrator(orch)
    return fe, orch


SESSION = _session_key(ROOM, THREAD)


async def _settle(orch: Orchestrator) -> None:
    while any(not task.done() for task in orch._running.values()):
        await asyncio.gather(*orch._running.values(), return_exceptions=True)


# ---------------------------------------------------------------------------
# Criterion 4: the 11/05 incident, end to end
# ---------------------------------------------------------------------------


async def test_a_silenced_message_that_triggers_auto_compaction_posts_nothing():
    fe, orch = _wired()
    orch._auto_compact_pct = 60
    orch._context[SESSION] = (650_000, 1_000_000)
    run = AsyncMock(return_value=Response(body="Relayed it to the owner."))
    compact = AsyncMock(
        return_value=Compaction(
            ok=True, pre_tokens=650_000, conversation_tokens_after=20_000
        )
    )
    with patch.object(agent, "run", run), patch.object(agent, "compact", compact):
        await fe._ingest_event(_event(SILENT, "1790000000.000200"))
        await _settle(orch)

    compact.assert_awaited_once()
    run.assert_awaited_once()
    assert _posts(fe) == []


async def test_an_ordinary_message_that_triggers_auto_compaction_gets_only_its_reply():
    """The compaction is maintenance queued for the daemon's sake: its summary
    is logged, not posted, so the person sees their answer and nothing else."""
    fe, orch = _wired()
    orch._auto_compact_pct = 60
    orch._context[SESSION] = (650_000, 1_000_000)
    run = AsyncMock(return_value=Response(body="Here is the answer."))
    compact = AsyncMock(
        return_value=Compaction(
            ok=True, pre_tokens=650_000, conversation_tokens_after=20_000
        )
    )
    with patch.object(agent, "run", run), patch.object(agent, "compact", compact):
        await fe._ingest_event(_event(SPEAKER, "1790000000.000200"))
        await _settle(orch)

    posts = _posts(fe)
    assert len(posts) == 1
    assert "Here is the answer." in posts[0]


async def test_a_background_compaction_whose_account_setup_fails_posts_nothing():
    """Critic r1 finding 1: the account-selection error reply had no
    background guard, and a background turn sets no mark to withhold it."""
    from claude_on_the_fly import accounts

    fe, orch = _wired()
    orch._auto_compact_pct = 60
    orch._context[SESSION] = (650_000, 1_000_000)
    run = AsyncMock(return_value=Response(body="Relayed it to the owner."))
    compact = AsyncMock(return_value=Compaction(ok=True))
    real_prepare = accounts.prepare
    calls = []

    def prepare(workspace):
        calls.append(workspace)
        if len(calls) == 1:
            raise OSError("workspace not writable")
        return real_prepare(workspace)

    with (
        patch.object(agent, "run", run),
        patch.object(agent, "compact", compact),
        patch.object(accounts, "prepare", side_effect=prepare),
    ):
        await fe._ingest_event(_event(SILENT, "1790000000.000200"))
        await _settle(orch)

    assert len(calls) == 2
    compact.assert_not_awaited()
    run.assert_awaited_once()
    assert _posts(fe) == []


# ---------------------------------------------------------------------------
# Criterion 7: a turn takes the mark of the message it answers, or none
# ---------------------------------------------------------------------------


async def test_a_turn_that_answers_no_message_does_not_take_a_silenced_mark():
    """A slash-command turn queued before a silenced message, but started after
    it arrived, must neither swallow its own answer nor release the silenced one.
    Only the slash command's answer is posted."""
    fe, orch = _wired()
    gate = asyncio.Event()
    replies = iter(["first answer", "slash answer", "silenced answer"])

    async def run(*args, **kwargs):
        body = next(replies)
        if body == "first answer":
            await gate.wait()
        return Response(body=body)

    with patch.object(agent, "run", side_effect=run):
        await fe._ingest_event(_event(SPEAKER, "1790000000.000200", "go"))
        # The slash command's own route: a turn with no message behind it.
        await orch.on_message(SESSION, "/some-skill")
        await fe._ingest_event(_event(SILENT, "1790000000.000300", "fyi"))
        gate.set()
        await _settle(orch)

    posts = _posts(fe)
    assert not any("silenced answer" in post for post in posts)
    assert any("slash answer" in post for post in posts)
    assert any("first answer" in post for post in posts)


async def test_an_unmarked_turn_journals_no_mark_of_a_waiting_silenced_message():
    """An owner's slash command or picker run, while a silenced message waits:
    its journal row must not carry that message's mark under either name, or a
    restart treats the owner's own turn as withheld."""
    fe, orch = _wired()
    gate = asyncio.Event()

    async def run(*args, **kwargs):
        await gate.wait()
        return Response(body="answer")

    with patch.object(agent, "run", side_effect=run):
        await fe._ingest_event(_event(SPEAKER, "1790000000.000200", "go"))
        await fe._ingest_event(_event(SILENT, "1790000000.000300", "fyi"))
        await orch.on_message(SESSION, "/some-skill", unmarked=True)
        rows = {entry.text: entry.route for entry in orch._journal.pending()}
        gate.set()
        await _settle(orch)

    (row,) = [route for text, route in rows.items() if "/some-skill" in text]
    assert row["unmarked"] is True
    assert "suppress_reply" not in row
    assert "reply_suppressed" not in row
    # The silenced message keeps its own mark.
    (silenced,) = [route for text, route in rows.items() if "fyi" in text]
    assert silenced["suppress_reply"] is True


async def test_notify_start_takes_the_named_message_mark_not_the_head():
    fe = _frontend()
    fe._on_message = AsyncMock()
    await fe._ingest_event(_event(SPEAKER, "1790000000.000200"))
    await fe._ingest_event(_event(SILENT, "1790000000.000300"))
    second = fe._on_message.await_args_list[1].kwargs["message"]

    await fe.notify_start(SESSION, message=second)

    assert fe._in_flight_reply_suppressed[SESSION] is True
    assert fe._in_flight[SESSION] == (ROOM, "1790000000.000300")
    assert list(fe._pending_msg[SESSION]) == [(ROOM, "1790000000.000200")]
    assert list(fe._pending_reply_suppressed[SESSION]) == [False]


async def test_notify_start_for_no_message_leaves_every_mark_in_place():
    """Not 'an empty queue means silenced': a turn with no message is told so,
    and it takes nothing whether the queue is empty or not."""
    fe = _frontend()
    fe._on_message = AsyncMock()
    await fe._ingest_event(_event(SILENT, "1790000000.000300"))

    await fe.notify_start(SESSION, message="")

    assert SESSION not in fe._in_flight
    assert fe._in_flight_reply_suppressed.get(SESSION, False) is False
    assert list(fe._pending_reply_suppressed[SESSION]) == [True]


async def test_a_silenced_compact_command_posts_nothing():
    fe, orch = _wired()
    compact = AsyncMock(
        return_value=Compaction(
            ok=True, pre_tokens=650_000, conversation_tokens_after=20_000
        )
    )
    with patch.object(agent, "compact", compact):
        await fe._ingest_event(_event(SILENT, "1790000000.000200", "$compact"))
        await _settle(orch)

    # Refused since 1db4 (a4e0 Critic r2 L3), as its other commands are.
    compact.assert_not_awaited()
    assert _posts(fe) == []


# ---------------------------------------------------------------------------
# Criterion 8: a restart keeps the mark
# ---------------------------------------------------------------------------


async def test_a_replayed_silenced_message_is_not_answered():
    before = _frontend()
    orch_before = Orchestrator(before, "slack")
    accepted: list[tuple[int, str, dict]] = []

    async def accept(chat_id, text, **kwargs):
        # Journaled and queued, never started: what a stop leaves behind.
        accepted.append((chat_id, text, kwargs))
        orch_before._journal_turn(
            chat_id,
            Turn(
                text,
                source_event=kwargs.get("source_event"),
                message=kwargs.get("message", ""),
            ),
        )

    before._on_message = accept
    await before._ingest_event(_event(SILENT, "1790000000.000200", "fyi"))
    assert len(accepted) == 1

    after, orch_after = _wired()
    run = AsyncMock(return_value=Response(body="Relayed it to the owner."))
    with patch.object(agent, "run", run):
        replayed, nudged = await orch_after.resume_pending()
        await _settle(orch_after)

    assert (replayed, nudged) == (1, 0)
    run.assert_awaited_once()
    assert _posts(after) == []


async def test_a_replayed_ordinary_message_is_still_answered():
    before = _frontend()
    orch_before = Orchestrator(before, "slack")

    async def accept(chat_id, text, **kwargs):
        orch_before._journal_turn(
            chat_id,
            Turn(
                text,
                source_event=kwargs.get("source_event"),
                message=kwargs.get("message", ""),
            ),
        )

    before._on_message = accept
    await before._ingest_event(_event(SPEAKER, "1790000000.000200", "question"))

    after, orch_after = _wired()
    run = AsyncMock(return_value=Response(body="Here is the answer."))
    with patch.object(agent, "run", run):
        await orch_after.resume_pending()
        await _settle(orch_after)

    posts = _posts(after)
    assert len(posts) == 1 and "Here is the answer." in posts[0]


def test_the_journaled_route_carries_the_mark_and_restoring_it_puts_it_back():
    fe = _frontend()
    fe._remember_session(SESSION, ROOM, THREAD)
    fe._pending_msg[SESSION] = deque([(ROOM, "1790000000.000200")])
    fe._pending_reply_suppressed[SESSION] = deque([True])
    route = fe.route_for(SESSION)

    fresh = _frontend()
    message = fresh.restore_route(SESSION, route)

    assert message
    assert list(fresh._pending_msg[SESSION]) == [(ROOM, "1790000000.000200")]
    assert list(fresh._pending_reply_suppressed[SESSION]) == [True]


async def test_each_turn_journals_its_own_message_when_another_lands_mid_enqueue():
    """Critic r1 finding 2: `on_message` awaits the compaction's enqueue, which
    on a busy chat awaits the hourglass reaction. A message ingested during
    that await was the newest pending entry when the first message's turn was
    journaled, so the silenced message journaled the other one's ts, unmarked."""
    fe, orch = _wired()
    gate = asyncio.Event()

    async def run(*args, **kwargs):
        await gate.wait()
        return Response(body="answer")

    silent_ts, other_ts = "1790000000.000300", "1790000000.000400"
    interleaved = False

    async def reactions_add(**kwargs):
        nonlocal interleaved
        if kwargs.get("timestamp") == silent_ts and not interleaved:
            interleaved = True
            await fe._ingest_event(_event(SPEAKER, other_ts, "second"))
        return {"ok": True}

    fe._app.client.reactions_add = AsyncMock(side_effect=reactions_add)
    with patch.object(agent, "run", side_effect=run):
        await fe._ingest_event(_event(SPEAKER, "1790000000.000200", "first"))
        orch._auto_compact_pct = 60
        orch._context[SESSION] = (650_000, 1_000_000)
        await fe._ingest_event(_event(SILENT, silent_ts, "fyi"))
        assert interleaved
        routes = {
            entry.text.rsplit(" ", 1)[-1]: entry.route
            for entry in orch._journal.pending()
        }
        gate.set()
        await _settle(orch)

    assert routes["fyi"]["message_ts"] == silent_ts
    assert routes["fyi"].get("reply_suppressed") is True
    assert routes["second"]["message_ts"] == other_ts
    assert "reply_suppressed" not in routes["second"]


def test_a_turn_answering_no_message_journals_none():
    fe = _frontend()
    fe._remember_session(SESSION, ROOM, THREAD)
    fe._pending_msg[SESSION] = deque([(ROOM, "1790000000.000200")])
    fe._pending_reply_suppressed[SESSION] = deque([True])

    route = fe.route_for(SESSION, message="")

    assert "message_ts" not in route
    assert "reply_suppressed" not in route


async def test_an_unknown_reference_journals_suppressed(caplog):
    """Fails closed: a turn whose message cannot be found is journaled as
    silenced, so neither a replay nor an offer-back can post for it, and the
    replayed turn starts withheld."""
    fe = _frontend()
    fe._remember_session(SESSION, ROOM, THREAD)
    fe._pending_msg[SESSION] = deque([(ROOM, "1790000000.000200")])
    fe._pending_reply_suppressed[SESSION] = deque([False])

    with caplog.at_level("WARNING", logger="claude_on_the_fly.slack"):
        route = fe.route_for(SESSION, message=f"{ROOM}:1790000000.999999")

    assert route["reply_suppressed"] is True
    assert "message_ts" not in route
    assert any("not pending" in r.getMessage() for r in caplog.records)

    fresh = _frontend()
    message = fresh.restore_route(SESSION, route)
    assert message
    await fresh.notify_start(SESSION, message=message)
    assert fresh._in_flight_reply_suppressed.get(SESSION) is True
    fresh._app.client.reactions_add.assert_not_awaited()


# ---------------------------------------------------------------------------
# The approval card, during a silenced turn
# ---------------------------------------------------------------------------


async def _started_turn(user: str) -> SlackFrontend:
    """A bot-token frontend with `user`'s message in flight."""
    fe = _frontend(token="xoxb-fake")
    fe._on_message = AsyncMock()
    await fe._ingest_event(_event(user, "1790000000.000200"))
    message = fe._on_message.await_args.kwargs["message"]
    await fe.notify_start(SESSION, message=message)
    return fe


def _approval() -> ApprovalRequest:
    return ApprovalRequest(kind="host", subject="example.com:443", detail="d")


async def test_a_silenced_turn_posts_no_approval_card_and_is_denied():
    """Denied, not routed anywhere else: the card names what the agent asked
    for, and a silenced turn's room must not see it."""
    fe = await _started_turn(SILENT)

    granted = await asyncio.wait_for(fe.ask_approval(_approval(), SESSION), 2)

    assert not granted
    assert _posts(fe) == []
    assert fe._pending_approvals == {}


async def test_the_silenced_auto_deny_is_not_logged_as_an_operator_no(caplog):
    """Critic r1 finding 5. The cooldown stays (it fails closed), but neither
    the deny nor the cooldown's later refusal may say an operator declined."""
    from claude_on_the_fly.approvals import ApprovalBroker, gate_from_frontend

    fe = await _started_turn(SILENT)
    broker = ApprovalBroker(gate_from_frontend(fe, SESSION), label="t")

    with caplog.at_level("INFO", logger="claude_on_the_fly.approvals"):
        first = await broker.check(_approval())
        second = await broker.check(_approval())

    assert first is False and second is False
    lines = [r.getMessage() for r in caplog.records]
    assert not any(
        "operator denied" in line or "operator already declined" in line
        for line in lines
    ), lines
    assert sum("auto-denied: silenced sender" in line for line in lines) == 2


async def test_an_ordinary_turn_still_gets_its_approval_card():
    fe = await _started_turn(SPEAKER)
    fe._pinned_approver_ids = {SPEAKER}  # a `*` allowlist names no approver

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(fe.ask_approval(_approval(), SESSION), 0.2)

    assert len(fe._app.client.chat_postMessage.await_args_list) == 1


# ---------------------------------------------------------------------------
# Offer-back after a restart
# ---------------------------------------------------------------------------


async def _offered_back(user: str) -> SlackFrontend:
    """Journal `user`'s message as a turn past its replay limit, then restart:
    the next start offers it back instead of replaying it."""
    before = _frontend()
    orch_before = Orchestrator(before, "slack")

    async def accept(chat_id, text, **kwargs):
        orch_before._journal_turn(
            chat_id,
            Turn(
                text,
                source_event=kwargs.get("source_event"),
                message=kwargs.get("message", ""),
            ),
            replays=MAX_REPLAYS,
        )

    before._on_message = accept
    await before._ingest_event(_event(user, "1790000000.000200", "the private text"))

    after, orch_after = _wired()
    run = AsyncMock(return_value=Response(body="should not run"))
    with patch.object(agent, "run", run):
        replayed, nudged = await orch_after.resume_pending()
        await _settle(orch_after)
    assert (replayed, nudged) == (0, 1)
    run.assert_not_awaited()
    return after


async def test_a_silenced_turn_is_not_offered_back_into_the_room():
    after = await _offered_back(SILENT)

    assert _posts(after) == []


async def test_an_ordinary_turn_is_still_offered_back():
    after = await _offered_back(SPEAKER)

    posts = _posts(after)
    # A fixed notice: the parked text is never quoted back into the room.
    assert len(posts) == 1 and "stopped retrying" in posts[0]
    assert "the private text" not in posts[0]


# ---------------------------------------------------------------------------
# Critic r1 finding 3: no post and no ephemeral, from any path, and a
# silenced sender's commands are not acted on. The button-press paths (the
# suggestion-deny refusal, and the duplicate and ledger-failure
# ephemerals) are covered at the end of this section.
# ---------------------------------------------------------------------------


def _commanded(user: str) -> tuple[SlackFrontend, MagicMock]:
    fe = _frontend()
    orch = MagicMock()
    orch.abort = AsyncMock(return_value=True)
    orch.on_model = MagicMock(return_value="Pinned to opus.")
    orch.on_compact = AsyncMock()
    fe._orchestrator = orch  # a stub; set_orchestrator type-checks
    fe._on_message = AsyncMock()
    return fe, orch


@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_stop_from_a_silenced_sender_aborts_nothing_and_says_nothing(user):
    fe, orch = _commanded(user)

    await fe._ingest_event(_event(user, "1790000000.000200", "$stop"))

    if user == SILENT:
        orch.abort.assert_not_awaited()
        assert _posts(fe) == []
    else:
        orch.abort.assert_awaited_once_with(SESSION)
        assert _posts(fe) == ["Stopped the current turn."]


async def test_a_dropped_command_claims_its_own_channel_only():
    """Two channels can carry the same timestamp: dropping a silenced sender's
    command in one must not swallow a message with that timestamp in another."""
    fe, orch = _commanded(SILENT)
    ts = "1790000000.000200"

    await fe._ingest_event(_event(SILENT, ts, "$stop"))
    await fe._ingest_event(_event(SILENT, ts, "$stop"))
    other = _event(SPEAKER, ts, "$stop")
    other["channel"] = "D0OTHERROOM"
    await fe._ingest_event(other)

    orch.abort.assert_awaited_once()


@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_model_from_a_silenced_sender_pins_nothing_and_says_nothing(user):
    fe, orch = _commanded(user)

    await fe._ingest_event(_event(user, "1790000000.000200", "$model opus"))

    if user == SILENT:
        orch.on_model.assert_not_called()
        assert _posts(fe) == []
    else:
        orch.on_model.assert_called_once_with(SESSION, ["opus"])
        assert _posts(fe) == ["Pinned to opus."]


@pytest.mark.parametrize("owners", [None, {SPEAKER}])
async def test_the_job_trigger_from_a_silenced_sender_queues_and_says_nothing(owners):
    """With no owner list it used to queue and post "Queued job"; with one it
    posted "limited to the owner". Either way the silenced room got a post."""
    fe, _ = _commanded(SILENT)
    fe._job_command = "$job"
    fe._job_queue = MagicMock()
    if owners is not None:
        fe._pinned_owner_sender_ids = owners

    await fe._ingest_event(_event(SILENT, "1790000000.000200", "$job do a thing"))

    fe._job_queue.enqueue.assert_not_called()
    fe._on_message.assert_not_awaited()
    assert _posts(fe) == []


async def test_a_silenced_sender_over_the_reply_limit_gets_no_notice():
    fe, _ = _commanded(SILENT)
    fe._reply_counts[SESSION] = 10_000

    with patch.object(fe, "_schedule_reply_limit_warning") as schedule:
        await fe._ingest_event(_event(SILENT, "1790000000.000200"))

    schedule.assert_not_called()
    fe._on_message.assert_not_awaited()
    assert _posts(fe) == []


async def test_an_ordinary_sender_over_the_reply_limit_is_still_told():
    fe, _ = _commanded(SPEAKER)
    fe._reply_counts[SESSION] = 10_000

    with patch.object(fe, "_schedule_reply_limit_warning") as schedule:
        await fe._ingest_event(_event(SPEAKER, "1790000000.000200"))

    schedule.assert_called_once()


async def test_a_silenced_continue_resets_nothing():
    fe, _ = _commanded(SILENT)
    fe._reply_counts[SESSION] = 10_000

    await fe._ingest_event(_event(SILENT, "1790000000.000200", "$continue"))

    assert fe._reply_counts[SESSION] == 10_000


async def test_a_silenced_sender_still_spends_the_budget_and_is_gated_unnotified():
    """Coordinator's reversal of part of the F3 ruling: uncharged, a looping
    silenced bot gets unbounded agent turns. Its turns count, the gate holds
    the one past the limit, and that one gets no notice, only a log line."""
    from claude_on_the_fly.slack import reply_soft_limit

    fe, _ = _commanded(SILENT)
    limit = reply_soft_limit()

    with patch.object(fe, "_schedule_reply_limit_warning") as schedule:
        for n in range(limit + 1):
            await fe._ingest_event(_event(SILENT, f"1790000000.{n + 200:06d}"))

    assert fe._reply_counts[SESSION] == limit
    assert fe._on_message.await_count == limit
    schedule.assert_not_called()
    assert _posts(fe) == []


def _tap(user: str, ts: str = "1790000000.000500") -> dict:
    return {
        "user": {"id": user, "name": "someone"},
        "channel": {"id": ROOM},
        "message": {"ts": ts, "thread_ts": THREAD},
        # An action_ts, so the press ledger (in tmp) can record the press.
        "actions": [
            {
                "text": {"text": "Do the thing"},
                "block_id": "b1",
                "action_ts": "1790000001.000001",
            }
        ],
        "response_url": "https://hooks.example.invalid/fake",
    }


@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_a_silenced_tap_is_dropped_and_an_ordinary_one_is_charged(user):
    """A silenced presser's tap runs nothing, charges nothing and leaves the
    menu as it was; anyone else's is a turn like any other."""
    fe, _ = _commanded(user)

    await fe._on_suggestion_action(_tap(user))

    ran = 0 if user == SILENT else 1
    assert fe._on_message.await_count == ran
    assert fe._reply_counts.get(SESSION, 0) == ran
    assert len(fe._spent_menus) == ran
    if user == SILENT:
        assert _posts(fe) == []


@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_a_refused_tap_from_a_silenced_sender_posts_no_refusal(user):
    fe, _ = _commanded(user)

    with patch(
        "claude_on_the_fly.slack.suggestion_deny.tap_refusal", return_value="matched"
    ):
        await fe._on_suggestion_action(_tap(user))

    fe._on_message.assert_not_awaited()
    if user == SILENT:
        assert _posts(fe) == []
    else:
        assert len(_posts(fe)) == 1


@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_a_duplicate_tap_from_a_silenced_sender_gets_no_ephemeral(user):
    """The press ledger is writable here (DATA_DIR is a tmp dir), so the first
    tap is recorded and the second meets only the duplicate ephemeral."""
    from claude_on_the_fly.slack import PRESS_NOT_COUNTED

    fe, _ = _commanded(user)
    fe._respond_ephemeral = AsyncMock()  # type: ignore[method-assign]

    await fe._on_suggestion_action(_tap(user))
    await fe._on_suggestion_action(_tap(user))

    assert fe._on_message.await_count == (0 if user == SILENT else 1)
    sent = [call.args[1] for call in fe._respond_ephemeral.await_args_list]
    if user == SILENT:
        assert sent == []
    else:
        assert PRESS_NOT_COUNTED["duplicate"] in sent


@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_a_ledger_failure_from_a_silenced_sender_gets_no_ephemeral(user):
    """The press still reaches the agent; only its record failed."""
    from claude_on_the_fly.button_presses import PressLedger
    from claude_on_the_fly.slack import PRESS_NOT_COUNTED

    fe, _ = _commanded(user)
    fe._respond_ephemeral = AsyncMock()  # type: ignore[method-assign]

    with patch.object(PressLedger, "append", side_effect=OSError("disk full")):
        await fe._on_suggestion_action(_tap(user))

    assert fe._on_message.await_count == (0 if user == SILENT else 1)
    sent = [call.args[1] for call in fe._respond_ephemeral.await_args_list]
    if user == SILENT:
        assert sent == []
    else:
        assert PRESS_NOT_COUNTED["ledger-write-failed"] in sent


@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_an_untagged_channel_message_from_a_silenced_sender_gets_no_hint(user):
    fe, _ = _commanded(user)
    event = dict(_event(user, "1790000000.000200"), channel_type="channel")

    with patch.object(fe, "_hint_mention_required", AsyncMock()) as hint:
        await fe._ingest_event(event)

    assert hint.await_count == (0 if user == SILENT else 1)


# ---------------------------------------------------------------------------
# Rebase Critic MED-1: the slash command, the message shortcut and the skill
# picker. With no owner list `_is_owner` is `_is_allowed`, so a silenced but
# allowed sender reached all three: an anchor post and an unmarked turn whose
# reply went to the room. With a list, a silenced non-owner was told "Not
# authorized." by `respond`. A silenced sender's command is dropped, as its
# `$job` is: no turn is dispatched at all, so there is no turn to mark.
# ---------------------------------------------------------------------------


def _picker_patches():
    return (
        patch("claude_on_the_fly.slack.cached_skills", AsyncMock(return_value=[])),
        patch("claude_on_the_fly.slack.get_backend", MagicMock()),
    )


def _with_owners(fe: SlackFrontend, owners: set[str] | None) -> None:
    fe._app.client.views_open = AsyncMock(return_value={"ok": True})
    if owners is not None:
        fe._pinned_owner_sender_ids = owners


@pytest.mark.parametrize("owners", [None, {SPEAKER}])
@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_a_slash_command_from_a_silenced_sender_posts_and_runs_nothing(
    user, owners
):
    fe, _ = _commanded(user)
    _with_owners(fe, owners)
    ack, respond = AsyncMock(), AsyncMock()

    await fe._handle_slash_command(
        ack,
        {"text": "some-skill do it", "channel_id": ROOM, "user_id": user},
        {"trigger_id": "trig"},
        respond,
    )

    ack.assert_awaited_once_with()
    if user == SILENT:
        assert _posts(fe, respond, ack) == []
        fe._on_message.assert_not_awaited()
        fe._app.client.views_open.assert_not_awaited()
    else:
        assert _posts(fe, respond, ack) == ["Running `/some-skill do it`…"]
        fe._on_message.assert_awaited_once()
        assert fe._on_message.await_args.args[1] == "/some-skill do it"


@pytest.mark.parametrize("owners", [None, {SPEAKER}])
@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_a_bare_slash_command_from_a_silenced_sender_opens_no_picker(
    user, owners
):
    fe, _ = _commanded(user)
    _with_owners(fe, owners)
    ack, respond = AsyncMock(), AsyncMock()

    p1, p2 = _picker_patches()
    with p1, p2:
        await fe._handle_slash_command(
            ack,
            {"text": "", "channel_id": ROOM, "user_id": user},
            {"trigger_id": "trig"},
            respond,
        )

    ack.assert_awaited_once_with()
    assert _posts(fe, respond, ack) == []
    fe._on_message.assert_not_awaited()
    assert fe._app.client.views_open.await_count == (0 if user == SILENT else 1)


@pytest.mark.parametrize("owners", [None, {SPEAKER}])
@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_the_run_skill_shortcut_from_a_silenced_sender_opens_nothing(
    user, owners
):
    fe, _ = _commanded(user)
    _with_owners(fe, owners)
    ack = AsyncMock()
    shortcut = {
        "trigger_id": "trig",
        "channel": {"id": ROOM},
        "user": {"id": user},
        "message": {"ts": "1790000000.000200", "thread_ts": THREAD},
    }

    p1, p2 = _picker_patches()
    with p1, p2:
        await fe._handle_run_skill_shortcut(ack, shortcut)

    ack.assert_awaited_once_with()
    assert _posts(fe, ack=ack) == []
    fe._on_message.assert_not_awaited()
    assert fe._app.client.views_open.await_count == (0 if user == SILENT else 1)


@pytest.mark.parametrize("owners", [None, {SPEAKER}])
@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_a_picker_submit_from_a_silenced_sender_posts_and_runs_nothing(
    user, owners
):
    """No thread in the metadata, as from a bare slash command: the run would
    post an anchor into the room and dispatch the skill under it."""
    fe, _ = _commanded(user)
    _with_owners(fe, owners)
    ack = AsyncMock()
    view = {
        "private_metadata": f"{ROOM}:{user}:",
        "state": {
            "values": {
                "skill": {"cof_skill": {"selected_option": {"value": "some-skill"}}},
                "args": {"cof_args": {"value": "do it"}},
            }
        },
    }

    await fe._handle_picker_submit(ack, view)

    ack.assert_awaited_once_with()
    if user == SILENT:
        assert _posts(fe, ack=ack) == []
        fe._on_message.assert_not_awaited()
    else:
        assert _posts(fe, ack=ack) == ["Running `/some-skill do it`…"]
        fe._on_message.assert_awaited_once()
        assert fe._on_message.await_args.args[1] == "/some-skill do it"


# ---------------------------------------------------------------------------
# Ticket 1db4, criterion 1 (a4e0 Critic r1 finding 6): the mark rides on the
# message reference the turn carries, so a thread evicted past the session cap
# (its pending queue dropped) and then re-hydrated still withholds the reply.
# ---------------------------------------------------------------------------

OTHER_ROOM = "D0OTHERROOM"


async def test_a_queued_silenced_turn_keeps_its_mark_across_eviction():
    fe = _frontend()
    fe._on_message = AsyncMock()
    await fe._ingest_event(_event(SILENT, "1790000000.000200", "fyi"))
    message = fe._on_message.await_args.kwargs["message"]

    fe._forget_session(SESSION)  # what `_evict_stale_sessions` does
    fe._remember_session(SESSION, ROOM, THREAD)  # the thread comes back
    await fe.notify_start(SESSION, message=message)
    await fe.send(SESSION, Response(body="silenced answer"))

    assert fe._in_flight_reply_suppressed.get(SESSION) is True
    assert _posts(fe) == []


async def test_a_running_silenced_turn_keeps_its_mark_across_eviction():
    fe = _frontend()
    fe._on_message = AsyncMock()
    await fe._ingest_event(_event(SILENT, "1790000000.000200", "fyi"))
    await fe.notify_start(SESSION, message=fe._on_message.await_args.kwargs["message"])

    fe._forget_session(SESSION)
    fe._remember_session(SESSION, ROOM, THREAD)
    await fe.send(SESSION, Response(body="silenced answer"))

    assert _posts(fe) == []


async def test_an_ordinary_turn_still_answers_after_eviction():
    fe = _frontend()
    fe._on_message = AsyncMock()
    await fe._ingest_event(_event(SPEAKER, "1790000000.000200", "question"))
    message = fe._on_message.await_args.kwargs["message"]

    fe._forget_session(SESSION)
    fe._remember_session(SESSION, ROOM, THREAD)
    await fe.notify_start(SESSION, message=message)
    await fe.send(SESSION, Response(body="the answer"))

    posts = _posts(fe)
    assert len(posts) == 1 and "the answer" in posts[0]


async def test_a_silenced_turn_evicted_by_the_session_cap_posts_nothing(monkeypatch):
    """End to end: the owner's turn runs, the silenced message queues behind
    it, a message in another thread evicts this one past the cap (cap 1 here,
    1000 deployed), and the owner's next message brings it back. Before 1db4
    the silenced turn found no pending entry at its start and was answered."""
    from claude_on_the_fly import slack as slack_mod

    monkeypatch.setattr(slack_mod, "session_cap", lambda: 1)
    fe, orch = _wired()
    gate = asyncio.Event()

    async def run(workspace, session, prompt, *args, **kwargs):
        if "zz-first" in prompt:
            await gate.wait()
            return Response(body="answer to first")
        if "zz-silenced" in prompt:
            return Response(body="silenced answer")
        if "zz-again" in prompt:
            return Response(body="answer to again")
        return Response(body="answer elsewhere")

    with patch.object(agent, "run", side_effect=run):
        await fe._ingest_event(_event(SPEAKER, "1790000000.000200", "zz-first"))
        await fe._ingest_event(_event(SILENT, "1790000000.000300", "zz-silenced"))
        other = dict(
            _event(SPEAKER, "1790000000.000400", "zz-elsewhere"),
            channel=OTHER_ROOM,
            thread_ts="1790000000.000400",
        )
        await fe._ingest_event(other)
        assert SESSION not in fe._sessions  # evicted
        await fe._ingest_event(_event(SPEAKER, "1790000000.000500", "zz-again"))
        gate.set()
        await _settle(orch)

    posts = _posts(fe)
    assert not any("silenced answer" in post for post in posts)
    assert any("answer to first" in post for post in posts)
    assert any("answer to again" in post for post in posts)


# ---------------------------------------------------------------------------
# Ticket 1db4, criterion 2 (a4e0 Critic r2 L1-L3).
# ---------------------------------------------------------------------------


def _continue_tap(user: str) -> dict:
    return {
        "user": {"id": user},
        "channel": {"id": ROOM},
        "actions": [{"value": f"{ROOM}|{THREAD}"}],
        "response_url": "",
    }


def _dispatched(fe: SlackFrontend) -> list[str]:
    return [call.args[1] for call in fe._on_message.await_args_list]


async def test_a_silenced_continue_is_dropped_whole():
    """It is a command like the others: the text after it goes with it."""
    fe, _ = _commanded(SILENT)

    await fe._ingest_event(_event(SILENT, "1790000000.000200", "$continue hello"))

    assert _dispatched(fe) == []
    assert _posts(fe) == []


async def test_a_silenced_message_replayed_by_continue_sends_no_prefix():
    """The Continue button replays every gated event as typed, with no prefix of
    its own (1db4 Critic r1 MED-1). A silenced sender's typed `$continue` was
    dropped when it came in, so it is not in the backlog."""
    from claude_on_the_fly.slack import reply_soft_limit

    fe, _ = _commanded(SILENT)
    fe._delete_ephemeral = AsyncMock()  # type: ignore[method-assign]
    fe._reply_counts[SESSION] = reply_soft_limit()
    await fe._ingest_event(_event(SILENT, "1790000000.000200", "fyi one"))
    await fe._ingest_event(_event(SILENT, "1790000000.000300", "$continue fyi two"))
    fe._on_message.assert_not_awaited()

    await fe._on_continue_action(_continue_tap(SPEAKER))

    sent = _dispatched(fe)
    assert len(sent) == 1
    assert "fyi one" in sent[0]
    assert not any("$continue" in text for text in sent)


async def test_a_silenced_compact_is_refused_and_compacts_nothing():
    """L3: uncharged, a looping silenced bot could compact without limit. It is
    refused like the silenced sender's other commands, and leaves no pending
    entry behind."""
    fe, orch = _commanded(SILENT)

    await fe._ingest_event(_event(SILENT, "1790000000.000200", "$compact"))

    orch.on_compact.assert_not_awaited()
    assert not fe._pending_msg.get(SESSION)
    assert _posts(fe) == []


async def test_an_ordinary_compact_still_compacts():
    fe, orch = _commanded(SPEAKER)

    await fe._ingest_event(_event(SPEAKER, "1790000000.000200", "$compact"))

    orch.on_compact.assert_awaited_once()


@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_compact_with_no_session_tells_only_an_unsilenced_sender(user):
    fe = _frontend()
    fe._on_message = AsyncMock()
    assert fe._orchestrator is None

    await fe._ingest_event(_event(user, "1790000000.000200", "$compact"))

    if user == SILENT:
        assert _posts(fe) == []
    else:
        assert _posts(fe) == ["Not connected to a session yet."]


@pytest.mark.parametrize("user", [SILENT, SPEAKER])
async def test_a_continue_click_from_a_silenced_sender_resumes_nothing(user):
    from claude_on_the_fly.slack import reply_soft_limit

    fe, _ = _commanded(user)
    fe._delete_ephemeral = AsyncMock()  # type: ignore[method-assign]
    fe._reply_counts[SESSION] = reply_soft_limit()
    with patch.object(fe, "_schedule_reply_limit_warning"):
        await fe._ingest_event(_event(SPEAKER, "1790000000.000200", "held"))
    assert [e["ts"] for e in fe._gated_msgs[SESSION]] == ["1790000000.000200"]

    await fe._on_continue_action(_continue_tap(user))

    if user == SILENT:
        assert fe._reply_counts[SESSION] == reply_soft_limit()
        assert [e["ts"] for e in fe._gated_msgs[SESSION]] == ["1790000000.000200"]
        fe._on_message.assert_not_awaited()
        fe._delete_ephemeral.assert_not_awaited()
    else:
        assert SESSION not in fe._gated_msgs
        assert "held" in _dispatched(fe)[0]


# ---------------------------------------------------------------------------
# Ticket 1db4, criterion 3 (a4e0 Critic r2 L4): a looping sender's gated
# messages cannot push the owner's out of the thread's gated backlog.
# ---------------------------------------------------------------------------

LOOPER = "U0LOOPER"


@pytest.mark.parametrize("looper", [LOOPER, SILENT])
async def test_a_looping_sender_cannot_push_the_owners_gated_messages_out(looper):
    """Sixty gated messages from a looping sender (silenced or not), with the
    owner's gated messages before, inside and after the flood. The owner then
    presses Continue, and every one of the owner's messages reaches the agent."""
    from claude_on_the_fly.slack import GATED_MSG_BACKLOG_MAX, reply_soft_limit

    fe, _ = _commanded(SPEAKER)
    fe._delete_ephemeral = AsyncMock()  # type: ignore[method-assign]
    fe._reply_counts[SESSION] = reply_soft_limit()
    owner_texts = ["owner one", "owner two", "owner three", "owner four"]
    flood = 60
    assert flood > GATED_MSG_BACKLOG_MAX
    serial = iter(range(200, 1000))

    def ts() -> str:
        return f"1790000000.{next(serial):06d}"

    with patch.object(fe, "_schedule_reply_limit_warning"):
        await fe._ingest_event(_event(SPEAKER, ts(), owner_texts[0]))
        await fe._ingest_event(_event(SPEAKER, ts(), owner_texts[1]))
        for n in range(flood):
            if n == flood // 2:
                await fe._ingest_event(_event(SPEAKER, ts(), owner_texts[2]))
            await fe._ingest_event(_event(looper, ts(), f"loop {n}"))
        await fe._ingest_event(_event(SPEAKER, ts(), owner_texts[3]))
        fe._on_message.assert_not_awaited()

        await fe._on_continue_action(_continue_tap(SPEAKER))

    sent = _dispatched(fe)
    for text in owner_texts:
        assert sum(text in body for body in sent) == 1, text


async def test_a_sender_past_the_cap_drops_only_its_own_oldest(caplog):
    from claude_on_the_fly.slack import GATED_MSG_BACKLOG_MAX, reply_soft_limit

    fe, _ = _commanded(SPEAKER)
    fe._reply_counts[SESSION] = reply_soft_limit()
    with (
        patch.object(fe, "_schedule_reply_limit_warning"),
        caplog.at_level("WARNING", logger="claude_on_the_fly.slack"),
    ):
        await fe._ingest_event(_event(SPEAKER, "1790000000.000100", "owner"))
        for n in range(GATED_MSG_BACKLOG_MAX + 1):
            await fe._ingest_event(_event(LOOPER, f"1790000000.{n + 200:06d}", "x"))

    held = fe._gated_msgs[SESSION]
    assert held[0]["ts"] == "1790000000.000100"
    assert next(e["ts"] for e in held if e["user"] == LOOPER) == "1790000000.000201"
    assert len([e for e in held if e["user"] == LOOPER]) == GATED_MSG_BACKLOG_MAX
    assert "dropped the oldest (1790000000.000200)" in caplog.text


# ---------------------------------------------------------------------------
# Ticket 1db4, Critic r1 MED-1: a Continue replay never empties the backlog.
# It used to put `$continue` in front of every replayed event, so the replay of
# an owner's message took the owner-`$continue` branch, which empties
# `_gated_msgs`: an owner message gated again during the replay was discarded.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [None, 1])
async def test_an_owner_message_gated_during_a_continue_replay_is_not_lost(
    limit, monkeypatch
):
    """The Critic's scenario: twenty silenced gated messages, then one owner
    gated message ("owner late"). The owner presses Continue. Mid-replay, once
    the replays have spent the budget, the owner sends "owner live". It must
    reach the agent or stay held for the next Continue, never vanish.

    `None` is the deployed limit (the Critic's case: the silenced replays used
    it up, so the live message was gated). Limit 1 keeps the live message
    gated after the fix too, so the backlog itself is shown to survive."""
    import re

    from claude_on_the_fly import slack as slack_mod

    if limit is not None:
        monkeypatch.setattr(slack_mod, "reply_soft_limit", lambda: limit)
    budget = slack_mod.reply_soft_limit()
    fe, _ = _commanded(SPEAKER)
    fe._delete_ephemeral = AsyncMock()  # type: ignore[method-assign]
    fe._reply_counts[SESSION] = budget
    serial = iter(range(200, 1000))

    def ts() -> str:
        return f"1790000000.{next(serial):06d}"

    with patch.object(fe, "_schedule_reply_limit_warning"):
        for n in range(20):
            await fe._ingest_event(_event(SILENT, ts(), f"fyi {n}"))
        await fe._ingest_event(_event(SPEAKER, ts(), "owner late"))
        fe._on_message.assert_not_awaited()
        live_ts = ts()
        calls = 0

        async def agent_turn(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == budget:
                await fe._ingest_event(_event(SPEAKER, live_ts, "owner live"))

        fe._on_message.side_effect = agent_turn
        with patch.object(fe, "_charge_turn", wraps=fe._charge_turn) as charge:
            await fe._on_continue_action(_continue_tap(SPEAKER))

    sent = _dispatched(fe)
    held = [e.get("text") for e in fe._gated_msgs.get(SESSION, [])]
    assert sum("owner live" in body for body in sent) + held.count("owner live") == 1
    assert sum("owner late" in body for body in sent) == 1
    # Each silenced message either ran exactly once or is still held, and none
    # is lost; every one that ran was charged to the thread's budget.
    for n in range(20):
        pattern = re.compile(rf"\bfyi {n}\b")
        ran = sum(bool(pattern.search(body)) for body in sent)
        assert ran + held.count(f"fyi {n}") == 1, n
    assert charge.call_count == len(sent)
    assert not any("$continue" in body for body in sent)


# ---------------------------------------------------------------------------
# Ticket 1db4, Critic r2 MED-A: one Continue press does not run a silenced
# sender's whole backlog. Its replays stay charged, and past the limit they are
# gated again into the fresh backlog: held, never emptied, never discarded.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [None, 3])
async def test_one_continue_runs_at_most_the_limit_of_a_silenced_backlog(
    limit, monkeypatch
):
    """Fifty silenced gated messages, then one owner gated message. The owner
    presses Continue: the silenced turns dispatched are at most the soft limit,
    the rest are still held, and the owner's message runs exactly once."""
    import re

    from claude_on_the_fly import slack as slack_mod

    if limit is not None:
        monkeypatch.setattr(slack_mod, "reply_soft_limit", lambda: limit)
    budget = slack_mod.reply_soft_limit()
    flood = 50
    assert flood <= slack_mod.GATED_MSG_BACKLOG_MAX
    assert budget < flood
    fe, _ = _commanded(SPEAKER)
    fe._delete_ephemeral = AsyncMock()  # type: ignore[method-assign]
    fe._reply_counts[SESSION] = budget
    serial = iter(range(200, 1000))

    def ts() -> str:
        return f"1790000000.{next(serial):06d}"

    with patch.object(fe, "_schedule_reply_limit_warning"):
        for n in range(flood):
            await fe._ingest_event(_event(SILENT, ts(), f"fyi {n}"))
        await fe._ingest_event(_event(SPEAKER, ts(), "owner said"))
        fe._on_message.assert_not_awaited()

        await fe._on_continue_action(_continue_tap(SPEAKER))

    sent = _dispatched(fe)
    held = [e.get("text") for e in fe._gated_msgs.get(SESSION, [])]
    silenced_sent = [body for body in sent if re.search(r"\bfyi \d+\b", body)]
    assert len(silenced_sent) <= budget
    assert len(held) == flood - len(silenced_sent)
    for n in range(flood):
        pattern = re.compile(rf"\bfyi {n}\b")
        ran = sum(bool(pattern.search(body)) for body in sent)
        assert ran + held.count(f"fyi {n}") == 1, n
    assert sum("owner said" in body for body in sent) == 1
    assert "owner said" not in held


# ---------------------------------------------------------------------------
# Ticket 1db4, Critic r2 LOW-B: a replayed `$continue` never takes the cancel
# branch. A sender silenced when it typed `$continue later` and unsilenced
# before the press used to empty the backlog gated during the replay.
# ---------------------------------------------------------------------------


async def test_a_replayed_continue_from_a_since_unsilenced_sender_keeps_the_backlog(
    monkeypatch,
):
    from claude_on_the_fly import slack as slack_mod

    monkeypatch.setattr(slack_mod, "reply_soft_limit", lambda: 1)
    fe, _ = _commanded(SPEAKER)
    fe._delete_ephemeral = AsyncMock()  # type: ignore[method-assign]
    fe._reply_counts[SESSION] = 1
    live_ts = "1790000000.000900"

    with patch.object(fe, "_schedule_reply_limit_warning"):
        await fe._ingest_event(_event(SPEAKER, "1790000000.000200", "owner first"))
        # Put in by hand: a silenced sender's `$continue` is dropped on the way
        # in, so only an event held by an earlier build can be one.
        fe._gated_msgs[SESSION].append(
            _event(SILENT, "1790000000.000300", "$continue later")
        )
        fe._on_message.assert_not_awaited()
        # Unsilenced before anyone presses Continue.
        fe._pinned_silent_sender_ids = set()

        calls = 0

        async def agent_turn(*args, **kwargs):
            # The first replay spends the budget, so this live message is
            # gated into the fresh backlog while the replay is still running.
            nonlocal calls
            calls += 1
            if calls == 1:
                await fe._ingest_event(_event(SPEAKER, live_ts, "owner live"))

        fe._on_message.side_effect = agent_turn
        await fe._on_continue_action(_continue_tap(SPEAKER))

    sent = _dispatched(fe)
    held = [e["ts"] for e in fe._gated_msgs.get(SESSION, [])]
    assert held == [live_ts]
    assert sum("owner first" in body for body in sent) == 1
    assert sum("later" in body for body in sent) == 1
    assert not any("$continue" in body for body in sent)


async def test_a_silenced_reference_withholds_even_when_its_queue_mark_does_not():
    """Critic r1 LOW-3, fail closed: two marks for one turn, and either one
    withholds. The queue mark used to overwrite the reference's."""
    from claude_on_the_fly.slack import _SILENCED_REF_SUFFIX

    fe = _frontend()
    fe._on_message = AsyncMock()
    await fe._ingest_event(_event(SPEAKER, "1790000000.000200", "question"))
    message = fe._on_message.await_args.kwargs["message"]
    assert list(fe._pending_reply_suppressed[SESSION]) == [False]

    await fe.notify_start(SESSION, message=message + _SILENCED_REF_SUFFIX)
    await fe.send(SESSION, Response(body="the answer"))

    assert fe._in_flight_reply_suppressed[SESSION] is True
    assert _posts(fe) == []
