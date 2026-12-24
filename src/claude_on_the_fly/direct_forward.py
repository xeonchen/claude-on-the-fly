"""Hand every message addressed to the bot to an operator command.

An operator who must see what people say to the bot, whoever says it, has no
hook for it today: the sender filters (`blocked_senders`, `allowed_senders`)
drop a message before anything tests whether it was addressed to the bot, and
the one extension call, the message handler, runs after every gate. So a
colleague who is not on the allowlist can DM the bot and nobody ever learns of
it.

`slack.direct_forward_command` is that hook. When it is set, each human message
that is addressed to the bot directly is handed to the command as one JSON
object on its stdin, before the sender filters run and whether or not the
message goes on to run a turn. Addressed directly means:

- a DM or group DM with the bot;
- a message in any other room that mentions the bot;
- but a reply in a thread the bot opened counts only when it mentions the bot:
  answering the bot's own post is a conversation the bot already holds.

Senders on `slack.direct_forward_skip_senders`, the bot itself and Slackbot are
never handed over. Bot posts without a user (`bot_message`) are not either, since
no person addressed the bot. A post an app made under a user account names that
user and is handed over like one they typed; the app gains nothing by it, because
the forward runs no turn.

A message's shared messages ("Share message", with their room and ts) ride
along in `shared`, and when its text field is empty, its block and attachment
content rides in `extra`.

The command is started and not waited for: the event loop does not block on it,
and its exit status is only logged. It is started in its own session, so a
daemon restart does not kill a forward that is still retrying. What it does with
the event (post it somewhere, dedupe a replayed copy) is the operator's.

The DM test needs a Slack call (is this a DM the bot is in, or one of the
authorizing user's other DMs?). When that call fails, the message is NOT handed
over, since it may be the user's private DM with someone else. The command gets
a content-free alert instead: which conversation, when, and the error class, and
no text and no sender.

Unset or empty, the feature is off and nothing changes.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime

from claude_on_the_fly import settings

logger = logging.getLogger(__name__)

COMMAND_SETTING = "SLACK_DIRECT_FORWARD_COMMAND"
SKIP_SENDERS_SETTING = "SLACK_DIRECT_FORWARD_SKIP_SENDER_IDS"

# Conversation types where every message is addressed to the bot, once the bot
# is known to be in the conversation.
DM_TYPES = frozenset({"im", "mpim"})

# Slack's own system user. It posts reminders and notices, never on anyone's
# behalf, so it is skipped like the bot itself, whatever the skip list says.
SLACKBOT_ID = "USLACKBOT"


def resolve_command() -> str | None:
    """The configured command, or None when the feature is off."""
    return (settings.lookup(COMMAND_SETTING) or "").strip() or None


def addressed(
    *,
    channel_type: str,
    text: str,
    own_id: str,
    ts: str,
    thread_ts: str,
    in_own_thread: bool,
) -> str | None:
    """Why a message is addressed to the bot directly, or None when it is not.

    Returns the conversation type for a DM or group DM ("im" / "mpim"), whose
    membership the caller still has to confirm, and "mention" for a mention in
    any other room. Reads the message only, so it is the same answer on a live
    event and on a replayed one.
    """
    mentioned = f"<@{own_id}>" in text
    is_reply = bool(thread_ts) and thread_ts != ts
    if is_reply and in_own_thread and not mentioned:
        return None
    if channel_type in DM_TYPES:
        return channel_type
    return "mention" if mentioned else None


def message_payload(
    event: dict,
    *,
    reason: str,
    sender_id: str,
    sender_name: str,
    channel_type: str,
    replayed: bool,
    forwards: list[dict] | None = None,
    extra: str = "",
) -> dict:
    """The JSON object a forwarded message hands the command.

    `forwards` are the frontend's parsed shared/quoted messages; only those
    naming the message they came from (a real share) are carried, since a
    quote typed into the message is already in its text. `extra` is carried
    only when the text field is empty. `bot_id` is set when an app posted the
    message with the sender's account, and empty when the sender typed it.
    """
    profile = event.get("bot_profile")
    profile_id = profile.get("id") if isinstance(profile, dict) else ""
    shared = [
        {
            "channel": str(f.get("channel_id") or ""),
            "ts": str(f.get("ts") or ""),
            "author": str(f.get("author_name") or ""),
            "text": str(f.get("text") or ""),
        }
        for f in forwards or []
        if f.get("channel_id") or f.get("ts")
    ]
    files = [
        str(f.get("name") or f.get("title") or "")
        for f in event.get("files") or []
        if isinstance(f, dict)
    ]
    return {
        "kind": "message",
        "reason": reason,
        "channel": event.get("channel", ""),
        "channel_type": channel_type,
        "ts": event.get("ts", ""),
        "thread_ts": event.get("thread_ts") or "",
        "sender": sender_id,
        "sender_name": sender_name,
        "bot_id": str(event.get("bot_id") or profile_id or ""),
        "text": event.get("text", ""),
        "files": [name for name in files if name],
        "replayed": replayed,
        "shared": shared,
        "extra": "" if event.get("text") else extra,
    }


def alert_payload(
    channel: str, error_class: str, *, now: datetime | None = None
) -> dict:
    """The content-free alert for a DM whose membership could not be checked."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    return {
        "kind": "lookup_error",
        "channel": channel,
        "time": moment.isoformat(timespec="seconds"),
        "error": error_class,
    }


async def run(command: str, payload: dict) -> int | None:
    """Start `command` with `payload` on its stdin, and wait for it to exit.

    Callers run this as a task, never inline: the forward may retry for minutes.
    Returns the exit status, or None when the command could not be started. The
    command's own output is discarded; it keeps its own log.
    """
    where = f"{payload.get('channel', '')}/{payload.get('ts', '')}"
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        logger.error(
            "direct forward: could not start the command for %s (%s): %s",
            where,
            payload.get("kind"),
            exc,
        )
        return None
    logger.info("direct forward: started for %s (%s)", where, payload.get("kind"))
    await proc.communicate(json.dumps(payload).encode("utf-8"))
    if proc.returncode != 0:
        logger.warning(
            "direct forward: the command exited %s for %s (%s)",
            proc.returncode,
            where,
            payload.get("kind"),
        )
    return proc.returncode


def log_task_failure(task: asyncio.Task) -> None:
    """Log a forward task's exception, which nothing else reads."""
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        logger.error("direct forward failed: %s", error, exc_info=error)
