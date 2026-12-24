"""Hand an owner's reply to whoever holds its thread, through an operator command.

A DM thread can belong to a long-running session elsewhere. Without this, a reply
there starts a turn whose only work is to pass the reply on. With
`slack.thread_delivery_command` set, the frontend gives the command three ids
(channel, thread ts, message ts) and starts no turn when it reports delivery.

It reports delivery with a receipt line, which is posted, or with `eyes_stay`: then
nothing is posted, the message keeps its :eyes:, and whoever runs the command takes
them off. `eyes_can_stay` in its input says this version takes that second answer.

The command gets no text: it reads the message at its source. Which threads are held
is read from `slack.thread_delivery_claims`, a directory with one file per thread,
named `*-<thread ts, dot as dash>.md`. Both settings are read for each message, so
removing the command switches this off at once.

With `slack.thread_delivery_presses` on, a button press in such a thread goes the same
way: `ts` is then the menu message and `press` is `<channel>:<menu ts>:<block id>`, the
key of the press's line in the press ledger, where the command finds what was pressed.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from pathlib import Path

from claude_on_the_fly import settings
from claude_on_the_fly.processes import kill_process_group

logger = logging.getLogger(__name__)

COMMAND_SETTING = "SLACK_THREAD_DELIVERY_COMMAND"
CLAIMS_SETTING = "SLACK_THREAD_DELIVERY_CLAIMS"
PRESSES_SETTING = "SLACK_THREAD_DELIVERY_PRESSES"
TIMEOUT_S = 40.0
EYES_WAIT_S = 2.0
# How long a press waits for the ✓ on its menu before it is handed over anyway.
MARK_WAIT_S = 5.0

DELIVERED = "delivered"
NOT_HELD = "not for the command"
FAILED = "failed"
NOT_HELD_EXIT = 3

# On the copy of an event that comes back after a run: what the run came to.
DONE_MARK = "cotf_thread_delivery"

_TS = re.compile(r"\d+\.\d+")


def command_for(thread_ts: str) -> str | None:
    """The command, when the feature is on and a claim file names this thread."""
    command = (settings.lookup(COMMAND_SETTING) or "").strip()
    claims = (settings.lookup(CLAIMS_SETTING) or "").strip()
    if not command or not claims or not _TS.fullmatch(thread_ts):
        return None
    name = f"*-{thread_ts.replace('.', '-')}.md"
    try:
        held = any(Path(claims).expanduser().glob(name))
    except OSError as exc:
        logger.error("thread delivery: could not read %s: %s", claims, exc)
        return None
    return command if held else None


def presses_on() -> bool:
    """Whether button presses are handed over too. Off unless switched on."""
    value = (settings.lookup(PRESSES_SETTING) or "").strip().lower()
    return value in ("1", "true", "yes", "on")


async def run(
    command: str, *, channel: str, thread_ts: str, ts: str, press: str = ""
) -> tuple[str, str]:
    """(outcome, receipt line). Delivered with no receipt means the eyes stay."""
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        logger.error("thread delivery: could not start the command: %s", exc)
        return FAILED, ""
    ids = {"channel": channel, "thread_ts": thread_ts, "ts": ts, "eyes_can_stay": True}
    if press:
        ids["press"] = press
    payload = json.dumps(ids)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(payload.encode()), TIMEOUT_S)
    except TimeoutError:
        logger.error("thread delivery: no answer in %.0fs, killed", TIMEOUT_S)
        await kill_process_group(proc)
        return FAILED, ""
    if proc.returncode == NOT_HELD_EXIT:
        return NOT_HELD, ""
    if proc.returncode == 0:
        with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError):
            answer = json.loads(out)
            if answer.get("eyes_stay") is True:
                return DELIVERED, ""
            receipt = answer["receipt"]
            if isinstance(receipt, str) and receipt.strip():
                return DELIVERED, receipt.strip()
    logger.warning("thread delivery: the command failed (exit %s)", proc.returncode)
    return FAILED, ""
