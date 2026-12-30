"""Slack frontend over Socket Mode. Replies as you (user token) or as the app
(bot token) — the kind is inferred from the token prefix."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import logging
import math
import os
import random
import re
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urljoin, urlparse
from uuid import uuid4

import aiohttp
from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler
from slack_bolt.async_app import AsyncApp
from slack_sdk.errors import SlackApiError
from slack_sdk.http_retry.builtin_async_handlers import (
    AsyncConnectionErrorRetryHandler,
    AsyncRateLimitErrorRetryHandler,
)
from slack_sdk.web.async_slack_response import AsyncSlackResponse

from claude_on_the_fly import (
    button_presses,
    checks,
    direct_forward,
    extensions,
    logs,
    sandbox,
    settings,
    shared_room,
    slack_decisions,
    suggestion_deny,
    thread_delivery,
)
from claude_on_the_fly import slack_bot_approvals as bot_approvals
from claude_on_the_fly.agent import (
    DATA_DIR,
    MAX_ATTACHMENT_BYTES,
    InboxQuotaExceeded,
    Response,
    cached_skills,
    footer_parts,
    get_backend,
    inbox_full_line,
    inbox_path,
    persona_for,
    read_attachment,
    release_inbox_placeholder,
    sender_marker,
    sent_attachment_name,
    workspace_path,
    write_attachment,
)
from claude_on_the_fly.approvals import ApprovalRequest, AutoDenied
from claude_on_the_fly.event_dedupe import ProcessedEvents
from claude_on_the_fly.heartbeat import live_pid
from claude_on_the_fly.jobs.core import Job, JobQueue, QueueRow
from claude_on_the_fly.jobs.registry import make_queue
from claude_on_the_fly.output_sanitize import (
    mask_secrets,
    neutralize_file_mentions,
    strip_controls,
)
from claude_on_the_fly.protocol import (
    Frontend,
    IncomingMessageHandler,
    LegacyWorkspace,
    nudge_notice,
)
from claude_on_the_fly.shared_room_slack import SlackRooms, hold_rules_from_settings
from claude_on_the_fly.slack_failed_events import (
    GATED_REPLAY_MARK as _FAILED_GATED_REPLAY_MARK,
)
from claude_on_the_fly.slack_failed_events import FailedSlackEvents
from claude_on_the_fly.slack_mrkdwn import (
    MAX_REPLY_MESSAGES,
    SLACK_MESSAGE_CHAR_LIMIT,
    SLACK_TEXT_FIELD_BYTES,
    fit_text_field,
    to_mrkdwn,
    truncate_reply,
)
from claude_on_the_fly.slack_mrkdwn import split_blocks as _split_blocks
from claude_on_the_fly.slack_watermarks import (
    DEFAULT_MAX_AGE_SECONDS,
    MAX_CATCHUP_MESSAGES,
    DmReadThrough,
    SlackWatermarks,
    _event_time,
)
from claude_on_the_fly.source_event import ButtonPress, SourceEvent

if TYPE_CHECKING:
    from claude_on_the_fly.orchestrator import Orchestrator

logger = logging.getLogger(__name__)

# Soft cap on turns admitted per thread. Once reached, inbound messages are
# gated (no agent run) until the user sends CONTINUE_COMMAND, which resets the
# counter. Counted where a message becomes a turn, not where a reply posts: a
# reply lands when the agent finishes, so a count kept there lagged the queue
# and two messages sent back to back both passed a thread already over budget.
DEFAULT_REPLY_SOFT_LIMIT = 10
CONTINUE_COMMAND = "$continue"
# How long the gate notice is held before it is posted. Off by default: 0 posts
# it the moment the message is gated, which is what this always did. Set it to a
# few seconds where people fire a question and leave -- posted instantly, the
# notice arrives while the sender still has the thread open, Slack marks it read
# on arrival, and they walk away with no unread badge believing the message is
# being worked on. Waiting until they have gone makes it an unread thread reply.
DEFAULT_REPLY_LIMIT_NOTICE_SECONDS = 0.0
# Ceiling on the gated messages a thread keeps from ONE sender. The Continue
# button replays that backlog in order, so the events have to be held somewhere,
# and this bounds what one sender can pin on a thread by typing past the gate.
# Past the cap that sender's own oldest gated message is dropped and never runs;
# per sender, so a looping bot cannot push anyone else's out (ticket 1db4). Not
# an operator setting: fifty turns from one sender is not a resume, though one
# card replays up to fifty for each sender in the thread. The
# mention notice's replay backlog, already kept per person, uses the same cap.
GATED_MSG_BACKLOG_MAX = 50
# Ceiling on the debounce above, timed from the first gated message. Somebody
# firing a message every three seconds would otherwise defer the notice for as
# long as they kept typing, and never learn the thread is gated. Not an operator
# setting: it is a guard on the delay, not a second thing to tune.
REPLY_LIMIT_NOTICE_MAX_HOLD = 30.0
# Channel kinds where a message only reaches the bot if it tags it. The one
# source of truth for the mention gate and for the reminder below.
TAG_REQUIRED_CHANNEL_TYPES = frozenset({"channel", "group"})
# Every channel kind a Slack message event can carry. Anything else -- a
# missing field, a kind Slack adds later, a value some replay path invented --
# is not a DM by default: the mention gate and the bot-DM check both key off
# this field, so an unrecognised value used to fall between them and reach the
# agent with neither check applied. Unknown kinds are resolved against Slack
# (catch-up history carries no channel_type of its own) and dropped if they
# still cannot be named.
KNOWN_CHANNEL_TYPES = frozenset({"channel", "group", "im", "mpim"})
# `slack.unlisted_bots`: what a post from an unlisted bot that tags us gets.
_UNLISTED_BOT_MODES = frozenset({"ask", "allow", "drop"})
# How long an untagged channel message sits unanswered before the bot says why.
# 0, the default, turns the notice off entirely -- nothing is scheduled and no
# per-thread state is recorded, so an install that does not want the bot speaking
# unprompted in a channel pays nothing for it. When set, make it long: the sender
# is watching the thread for the reply they think is coming, and a notice posted
# into that wait is read on arrival and forgotten, while a couple of minutes of
# nothing means they have moved on and it lands as an unread ping.
DEFAULT_MENTION_NOTICE_SECONDS = 0.0
# Abort the in-flight turn. A plain-text prefix (not a slash command) so it
# works inside threads, where Slack blocks custom slash commands.
STOP_COMMAND = "$stop"
# Summarize the thread's history so later turns stop re-paying for all of it.
# Same prefix rationale as $stop, and on by default for the same reason: a
# long-running thread is exactly where nobody thinks to go looking for a setting.
COMPACT_COMMAND = "$compact"
# Pin this thread's conversation to another model or effort. A prefix rather
# than an exact match, unlike the two above, because the argument is the command:
# `$model opus` is the request. Same rationale as $stop for being plain text --
# it has to work inside threads, where Slack blocks custom slash commands, and a
# long thread is where the expensive model hurts most. Telegram spells the same
# command `/model`, because it delivers slash commands in every chat.
MODEL_COMMAND = "$model"
# Background-job trigger. The message tail is queued as a job that survives this
# chat turn — the worker (claude-jobs) runs it in a fresh session and replies
# into this thread when done. A plain-text prefix, same rationale as $stop: it
# works inside threads, where Slack blocks custom slash commands, and like $stop
# it is on by default rather than something each install has to discover.
#
# `SLACK_JOB_COMMAND` renames it; setting it *empty* turns the feature off
# entirely, which is the difference between "absent" and "present but blank" in
# `_resolve_job_command`. `checks._job_command_error` rejects values that cannot
# work as a trigger.
#
# Resolved per-instance in `SlackFrontend.__init__`, deliberately not bound here:
# an import-time constant cannot see a value that only `load_dotenv()` puts in
# the environment, and it made the constructor's job_queue seam unusable on its
# own.
DEFAULT_JOB_COMMAND = "$job"
# Marker on every forwarded mid-turn message. It goes in the message's `text=` as
# well as the block: that is what a mobile push shows, and a context block is
# styling, not a prefix.
INTERIM_PREFIX = "⏳"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

# Progress goes only where the audience asked for this turn. In a shared channel
# there is no reply budget protecting bystanders from it (interim posts do not
# increment one), so narration would land on people who never asked a question.
# Only a 1:1 DM: a group DM has readers other than the asker (ticket c1dc).
_INTERIM_CHANNEL_TYPES = frozenset({"im"})


# Bot-token-only slash command, opt-in: unset registers no command at all, and
# the skill picker is reached from a message's "..." shortcut instead. When set
# it must match the command in the Slack app manifest — Slack does not namespace
# slash commands, so two installs sharing one command means the newest install
# wins and the older silently stops firing. `claude-slack --manifest` renders a
# manifest that agrees with this value. Under a user token the command is never
# received, so the $ prefixes above stay the only control surface.
def _positive_int(name: str, fallback: int) -> int:
    """A numeric setting, read per use so an edit lands without a restart.

    A junk value falls back and says so once per read rather than raising: these are
    a memory bound and a politeness limit, and neither is worth refusing to serve a
    message over.
    """
    raw = settings.get(name).strip()
    if not raw:
        return fallback
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %d", name, raw, fallback)
        return fallback
    if value <= 0:
        logger.warning("%s=%d must be positive; using %d", name, value, fallback)
        return fallback
    return value


def _non_negative_float(name: str, fallback: float) -> float:
    """A duration setting, read per use. Same fallback-and-say-so contract as
    `_positive_int`, but zero is a meaningful value (post with no delay)."""
    raw = settings.get(name).strip()
    if not raw:
        return fallback
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %s", name, raw, fallback)
        return fallback
    if not math.isfinite(value):
        # `float()` takes "nan" and "inf". A NaN hold survives `min()` against the
        # ceiling -- min(nan, 30) is nan -- and `asyncio.sleep(nan)` never wakes,
        # so the notice would be lost for every thread until a restart.
        logger.warning("%s=%s is not a finite number; using %s", name, value, fallback)
        return fallback
    if value < 0:
        logger.warning("%s=%s cannot be negative; using %s", name, value, fallback)
        return fallback
    return value


def reply_soft_limit() -> int:
    """Agent replies allowed per thread before inbound messages are gated."""
    return _positive_int("SLACK_REPLY_SOFT_LIMIT", DEFAULT_REPLY_SOFT_LIMIT)


def reply_limit_notice_seconds() -> float:
    """Seconds to hold the gate notice back before posting it. 0 posts it now."""
    return _non_negative_float(
        "SLACK_REPLY_LIMIT_NOTICE_SECONDS", DEFAULT_REPLY_LIMIT_NOTICE_SECONDS
    )


def mention_notice_seconds() -> float:
    """Seconds an untagged channel message waits for a "you need to tag me"
    notice. 0 disables the notice."""
    return _non_negative_float(
        "SLACK_MENTION_NOTICE_SECONDS", DEFAULT_MENTION_NOTICE_SECONDS
    )


def session_cap() -> int:
    """Live threads whose per-session state is retained before LRU eviction."""
    return _positive_int("SLACK_SESSION_CAP", DEFAULT_SESSION_CAP)


def slash_command() -> str | None:
    """The registered slash command, or None when none is configured.

    Read once, at `start`, because registering it is a handshake with Slack rather
    than a local decision -- which is why `slack.slash_command` is in
    `settings.RESTART_REQUIRED` and an edit to it earns a restart notice instead of
    silently pointing at a command nothing is listening for.
    """
    return settings.get("SLACK_SLASH_COMMAND") or None


# The 185 default spinner verbs Claude Code ships with. Rendered by
# assistant.threads.setStatus as "<bot> is <verb>… (Ns)" while a turn runs, so
# the status is alive rather than a frozen "thinking". Source:
# github.com/wynandw87/claude-code-spinner-verbs (built-in defaults).
SPINNER_VERBS = (
    "Accomplishing",
    "Actioning",
    "Actualizing",
    "Architecting",
    "Baking",
    "Beaming",
    "Beboppin'",
    "Befuddling",
    "Billowing",
    "Blanching",
    "Bloviating",
    "Boogieing",
    "Boondoggling",
    "Booping",
    "Bootstrapping",
    "Brewing",
    "Burrowing",
    "Calculating",
    "Canoodling",
    "Caramelizing",
    "Cascading",
    "Catapulting",
    "Cerebrating",
    "Channeling",
    "Channelling",
    "Choreographing",
    "Churning",
    "Clauding",
    "Coalescing",
    "Cogitating",
    "Combobulating",
    "Composing",
    "Computing",
    "Concocting",
    "Considering",
    "Contemplating",
    "Cooking",
    "Crafting",
    "Creating",
    "Crunching",
    "Crystallizing",
    "Cultivating",
    "Deciphering",
    "Deliberating",
    "Determining",
    "Dilly-dallying",
    "Discombobulating",
    "Doing",
    "Doodling",
    "Drizzling",
    "Ebbing",
    "Effecting",
    "Elucidating",
    "Embellishing",
    "Enchanting",
    "Envisioning",
    "Evaporating",
    "Fermenting",
    "Fiddle-faddling",
    "Finagling",
    "Flambeing",
    "Flibbertigibbeting",
    "Flowing",
    "Flummoxing",
    "Fluttering",
    "Forging",
    "Forming",
    "Frolicking",
    "Frosting",
    "Gallivanting",
    "Galloping",
    "Garnishing",
    "Generating",
    "Germinating",
    "Gitifying",
    "Grooving",
    "Gusting",
    "Harmonizing",
    "Hashing",
    "Hatching",
    "Herding",
    "Honking",
    "Hullaballooing",
    "Hyperspacing",
    "Ideating",
    "Imagining",
    "Improvising",
    "Incubating",
    "Inferring",
    "Infusing",
    "Ionizing",
    "Jitterbugging",
    "Julienning",
    "Kneading",
    "Leavening",
    "Levitating",
    "Lollygagging",
    "Manifesting",
    "Marinating",
    "Meandering",
    "Metamorphosing",
    "Misting",
    "Moonwalking",
    "Moseying",
    "Mulling",
    "Mustering",
    "Musing",
    "Nebulizing",
    "Nesting",
    "Newspapering",
    "Noodling",
    "Nucleating",
    "Orbiting",
    "Orchestrating",
    "Osmosing",
    "Perambulating",
    "Percolating",
    "Perusing",
    "Philosophising",
    "Photosynthesizing",
    "Pollinating",
    "Pondering",
    "Pontificating",
    "Pouncing",
    "Precipitating",
    "Prestidigitating",
    "Processing",
    "Proofing",
    "Propagating",
    "Puttering",
    "Puzzling",
    "Quantumizing",
    "Razzle-dazzling",
    "Razzmatazzing",
    "Recombobulating",
    "Reticulating",
    "Roosting",
    "Ruminating",
    "Sauteing",
    "Scampering",
    "Schlepping",
    "Scurrying",
    "Seasoning",
    "Shenaniganing",
    "Shimmying",
    "Simmering",
    "Skedaddling",
    "Sketching",
    "Slithering",
    "Smooshing",
    "Sock-hopping",
    "Spelunking",
    "Spinning",
    "Sprouting",
    "Stewing",
    "Sublimating",
    "Swirling",
    "Swooping",
    "Symbioting",
    "Synthesizing",
    "Tempering",
    "Thinking",
    "Thundering",
    "Tinkering",
    "Tomfoolering",
    "Topsy-turvying",
    "Transfiguring",
    "Transmuting",
    "Twisting",
    "Undulating",
    "Unfurling",
    "Unravelling",
    "Vibing",
    "Waddling",
    "Wandering",
    "Warping",
    "Whatchamacalliting",
    "Whirlpooling",
    "Whirring",
    "Whisking",
    "Wibbling",
    "Working",
    "Wrangling",
    "Zesting",
    "Zigzagging",
)
# Max live threads whose per-session state we retain. Past this, the
# least-recently-active thread is evicted; it re-hydrates from scratch if it
# ever sees another message. Bounds memory in a long-running daemon.
DEFAULT_SESSION_CAP = 1000
# Retries a rate-limited Slack call gets before it gives up. Slack's own
# Retry-After sets the wait, so this bounds how long one call may block the
# turn's setup rather than how long it sleeps. Three covers the burst a queue of
# turns produces; a limit that outlasts three backoffs is an outage, not a burst.
RATE_LIMIT_RETRIES = 3
# Attempts a Slack call gets when the request itself times out. slack_sdk's
# built-in connection handler covers ServerConnectionError,
# ServerDisconnectedError and ClientOSError, but not asyncio.TimeoutError,
# which is what aiohttp raises when its 30 s ClientTimeout elapses. A timeout
# during a network flap therefore dropped the call on the first try: on
# 2026-10-26 three replies were lost in sixteen minutes this way, each after
# exactly 30 s.
TIMEOUT_RETRIES = 2
# Messages per history or replies page during catch-up. Slack recommends no
# more than 200; the cursor fetches the rest.
CATCHUP_PAGE_SIZE = 200
# A catch-up that leaves the DM pass unfinished (a failed read, a failed DM
# listing, the cap, or a scan that raised) arms one timed retry, so a missed DM
# is not left until the next reconnect, which may not come within the 24 h
# window (ticket 5c26). The wait doubles per unfinished scan, from a minute up
# to fifteen, and goes back to a minute once a pass finishes: a Slack outage
# costs a scan per quarter hour at most, and a missed message waits at most
# that long past its cause. A `hello` replaces a pending retry.
CATCHUP_RETRY_FIRST_S = 60.0
CATCHUP_RETRY_MAX_S = 900.0
# A DM pass unfinished this long alerts the operator, once per episode. Past
# the 24 h read window the messages it held back are lost without a sound
# (ticket 5c26, LOW-C); six hours leaves most of that window to act in.
CATCHUP_STALL_ALERT_S = 6 * 3600.0
# Seconds of elapsed time between spinner-verb changes. The order is shuffled
# once per turn (at message-in); ticks just index into it by elapsed time.
STATUS_VERB_ROTATE_SECS = 4

# One reaction per state of a message, and four distinct states. Named rather
# than written inline at each call site, because the failure mode is two states
# sharing a glyph: an interrupted turn wearing the queue's hourglass cannot be
# told from one that is merely waiting its turn.
#
# `arrows_counterclockwise` for interrupted, because the cause is a restart and
# the recovery is automatic, which is exactly what it says.
#
# `lock` for gated, because the thread is closed to new turns until somebody
# resumes it. It must not be `eyes`: a gated message never runs, and eyes on it
# would say the work is in progress, which is the one thing the gate notice
# exists to deny.
QUEUED_EMOJI = "hourglass_flowing_sand"
RUNNING_EMOJI = "eyes"
INTERRUPTED_EMOJI = "arrows_counterclockwise"
GATED_EMOJI = "lock"

_DOWNLOAD_CHUNK = 64 * 1024

# Per-sender turn quota for the button/slash/picker entry points, which can
# mint a fresh thread (and therefore a fresh per-thread reply budget) on
# every press. Conservative for a human, a hard stop for a script: twenty
# dispatched turns in ten minutes, then those entry points refuse until the
# window slides. Typed messages are charged to the same ledger (see
# `_charge_turn`) but not gated by it -- the per-thread soft limit already
# bounds them, and a person mid-conversation should not lose the keyboard
# because a button quota tripped.
PER_SENDER_TURN_LIMIT = 20
PER_SENDER_TURN_WINDOW_SECONDS = 600.0
# How long a gated/untagged backlog may sit before its replay button stops
# honouring it. A backlog is other people's words held for a later press;
# executing them a day later, in a thread whose context has moved on, is a
# stale instruction, not a resume. Matches the catch-up watermark window.
BACKLOG_MAX_AGE_SECONDS = 24 * 3600.0
# Suggestion menus remembered server-side (channel, ts, block_id) -> labels.
# The cap mirrors the spent-menu cap: a menu nobody taps is evicted, and an
# evicted scoped menu then fails closed on tap rather than trusting the
# label in the payload.
SUGGESTION_LABEL_CAP = 500
# Trigger ids (slash/shortcut/picker-open) already honoured. Slack trigger
# ids are single-use and short-lived; remembering them briefly turns a
# redelivered interaction into a no-op instead of a second modal or turn.
TRIGGER_DEDUPE_CAP = 500
TRIGGER_DEDUPE_TTL_SECONDS = 300.0
# Open first-contact cards: a cap and a lifetime. One card per bot bounds
# a single chatty bot, but a workspace minting bots (or an attacker
# minting app installs) could fill the alert channel and this process's
# memory one distinct bot at a time, and a card nobody answered stayed
# clickable -- and kept its bot from ever being asked about again --
# forever. Past the cap no new card is offered (the post is still
# dropped); past the TTL the card expires and the bot's next tagged
# post may raise a fresh one.
BOT_CARD_CAP = 20
BOT_CARD_TTL_SECONDS = 7 * 24 * 3600.0
# _is_live_person cache lifetimes. A live-person answer is authorization
# state (an account can be deactivated, or turn out to be a bot), so it
# is not cached forever; a failed lookup is cached briefly, so a Slack
# outage does not turn every app post into a fresh API call -- and the
# failure still fails closed for the post that asked.
LIVE_PERSON_TTL_SECONDS = 3600.0
LIVE_PERSON_NEGATIVE_TTL_SECONDS = 300.0
LIVE_PERSON_FAILURE_TTL_SECONDS = 60.0
# Redirect hops a file download may take. Slack serves private files from
# its own hosts and may hand off to a signed CDN URL; a chain longer than
# this is not a file download any more.
DOWNLOAD_MAX_REDIRECTS = 5

# `thread_broadcast` is a thread reply sent with "Also send to channel": the same
# message with the parent attached as `root`, which nothing here reads. It was
# missing until 2026-09-30, when a colleague's reply sent that way was dropped at
# the subtype filter and never reached the relay. Everything downstream treats it
# as the plain reply it is: same sender gates, same @mention gate, same thread.
_ALLOWED_SUBTYPES = {"file_share", "thread_broadcast"}
# A private key on a Continue replay's event dict: the text the sender typed,
# before `_replay_gated` put `$continue` in front of it. Slack never sends it.
_TYPED_TEXT_KEY = "_cotf_typed_text"
_FALLBACK_ERRORS = frozenset({"not_in_channel", "is_archived", "channel_not_found"})
# Slack's answers to a catch-up read that no retry will change: the thread or
# the conversation is gone, or the bot is not in it. A read failing with one of
# these counts as read whole, with nothing in it, and a DM or DM thread that
# gets one is dropped from the targets (ticket 5c26, MED-1). Anything else
# (rate limits, server errors, a dropped connection, a missing scope an
# operator can grant) is a failure the next scan tries again. The two
# conversation codes are the ones `_bot_conversation` already treats as
# definitive.
_CATCHUP_GONE_ERRORS = frozenset(
    {"thread_not_found", "channel_not_found", "not_in_channel"}
)


# Trusted bots normally bypass the channel @mention gate. A per-bot policy can
# narrow that trust before any session or agent process is created, which is
# materially different from `silent_senders`: silence suppresses the reply to a
# plain message (and drops commands and taps), while this gate prevents the agent
# run itself.
_BOT_POLICY_MODES = frozenset({"all", "selective", "drop"})

# The one condition that is not a text match, so the one condition an operator
# cannot express as a pattern: whether this message addresses the agent. Every
# other condition is the operator's own vocabulary, written in their config.
_MENTION_CONDITION = "explicitly_mentions_agent"


@dataclass(frozen=True)
class _BotRule:
    """One operator-named pattern, and the audit reason its match produces."""

    name: str
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class _BotPolicy:
    mode: str
    mentions_agent: bool
    process_if: tuple[_BotRule, ...]
    drop_before_ai: tuple[_BotRule, ...]
    audit_dropped_events: bool
    # Control prefixes ($job/$stop/$model/$compact/$continue) are a human
    # privilege: a trusted bot's message that happens to start with one is
    # an ordinary turn unless the operator explicitly grants commands to
    # this bot here. Default off, and only an explicit `true` turns it on.
    allow_commands: bool = False
    # The mention is a requirement, not one way in among others. Only the
    # narrowed form of a dormant policy carries this (see
    # `_narrow_bot_policy`): a bot admitted by a card or by
    # `unlisted_bots: allow` reaches the agent only by tagging it,
    # whatever its operator-written policy would have allowed a listed
    # bot to do untagged.
    require_mention: bool = False


# What a present-but-unparseable policy parses to. Fail-closed: the operator
# wrote a restriction and got its spelling wrong, so the bot's messages drop
# until the spelling is fixed. The old reading -- ignore the policy, keep the
# trusted-bot bypass -- turned a typo in a narrowing rule into the widest
# possible grant, silently. `invalid` is not an operator mode; it only ever
# comes from this constant, and the decision function names it in the audit
# line so a drop caused by a typo reads differently from a deliberate `drop`.
_INVALID_BOT_POLICY = _BotPolicy(
    mode="invalid",
    mentions_agent=False,
    process_if=(),
    drop_before_ai=(),
    audit_dropped_events=True,
)
_BOT_POLICY_KEYS = frozenset(
    {"mode", "process_if", "drop_before_ai", "audit_dropped_events", "allow_commands"}
)
_BOT_RULE_KEYS = frozenset({"name", "match"})


def _bot_rules(
    value: object, *, field: str, bot_id: str, allow_mention: bool
) -> tuple[bool, tuple[_BotRule, ...]] | None:
    """Validate one list-valued bot-policy field into ordered rules.

    Returning None distinguishes an invalid field from a deliberately empty
    list. Order is preserved and first match wins, so an operator whose patterns
    overlap decides the precedence rather than inheriting a set's iteration
    order.

    Patterns compile with IGNORECASE and nothing else. DOTALL in particular is
    left off: a Slack message flattened from blocks and attachments puts
    unrelated words within a few characters of each other across newlines, and a
    `.` that crossed them matched a routine deal update as a support escalation.
    An operator who wants it writes `(?s)` in their own pattern.
    """
    if value is None:
        return False, ()
    if not isinstance(value, list):
        logger.error(
            "slack: invalid bot policy for %s, dropping its messages: %s must be a list",
            bot_id,
            field,
        )
        return None

    mentions_agent = False
    rules: list[_BotRule] = []
    for item in value:
        if isinstance(item, str):
            if item.strip() == _MENTION_CONDITION and allow_mention:
                mentions_agent = True
                continue
            logger.error(
                "slack: invalid bot policy for %s, dropping its messages: %s entry %r must be a "
                "{name, match} mapping%s",
                bot_id,
                field,
                item,
                f" or {_MENTION_CONDITION!r}" if allow_mention else "",
            )
            return None
        if not isinstance(item, Mapping):
            logger.error(
                "slack: invalid bot policy for %s, dropping its messages: %s entry must be a mapping, got %s",
                bot_id,
                field,
                type(item).__name__,
            )
            return None

        # Cast rather than annotate: `isinstance(item, Mapping)` narrows a bare
        # `object` to a mapping of unknown keys, every `.get` below then fails to
        # match an overload, and a plain assignment cannot fix it because Mapping
        # is invariant in its key type. The check above is the runtime guarantee.
        entry = cast("Mapping[str, Any]", item)
        unknown = set(entry) - _BOT_RULE_KEYS
        if unknown:
            logger.error(
                "slack: invalid bot policy for %s, dropping its messages: "
                "%s entry has unknown keys %s (expected name and match)",
                bot_id,
                field,
                sorted(str(key) for key in unknown),
            )
            return None
        name = str(entry.get("name", "")).strip()
        expression = entry.get("match")
        if not name or not isinstance(expression, str) or not expression.strip():
            logger.error(
                "slack: invalid bot policy for %s, dropping its messages: %s entry needs a non-empty "
                "`name` and `match`",
                bot_id,
                field,
            )
            return None
        try:
            pattern = re.compile(expression, re.IGNORECASE)
        except re.error as exc:
            logger.error(
                "slack: invalid bot policy for %s, dropping its messages: %s entry %r has an invalid "
                "regular expression: %s",
                bot_id,
                field,
                name,
                exc,
            )
            return None
        rules.append(_BotRule(name, pattern))

    return mentions_agent, tuple(rules)


def _parse_bot_policy(bot_id: str, raw: object) -> _BotPolicy | None:
    """Parse a single ``slack.bot_policies.<B...>`` block.

    None means the bot has no policy at all (``raw`` absent), so the existing
    trusted-bot behaviour remains in force. A policy that is present but does
    not parse returns `_INVALID_BOT_POLICY`, which drops the bot's messages:
    the operator asked for a restriction, and a spelling mistake in it must
    not widen back into the unrestricted bypass. Every rejection logs ERROR
    with the reason, so the drop is never silent either.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        logger.error(
            "slack: invalid bot policy for %s, dropping its messages: expected a mapping, got %s",
            bot_id,
            type(raw).__name__,
        )
        return _INVALID_BOT_POLICY
    # See `_bot_rules` for why this is a cast.
    policy = cast("Mapping[str, Any]", raw)
    unknown = set(policy) - _BOT_POLICY_KEYS
    if unknown:
        # A misspelled key (`proces_if:`) used to be silently dropped, leaving
        # mode=all behind -- the restriction vanished and the bypass stayed.
        logger.error(
            "slack: invalid bot policy for %s, dropping its messages: "
            "unknown keys %s (expected one of %s)",
            bot_id,
            sorted(str(key) for key in unknown),
            sorted(_BOT_POLICY_KEYS),
        )
        return _INVALID_BOT_POLICY
    mode = str(policy.get("mode", "all")).strip()
    if mode not in _BOT_POLICY_MODES:
        logger.error(
            "slack: invalid bot policy for %s, dropping its messages: unknown mode %r (expected one of %s)",
            bot_id,
            mode,
            sorted(_BOT_POLICY_MODES),
        )
        return _INVALID_BOT_POLICY

    processed = _bot_rules(
        policy.get("process_if"), field="process_if", bot_id=bot_id, allow_mention=True
    )
    dropped = _bot_rules(
        policy.get("drop_before_ai"),
        field="drop_before_ai",
        bot_id=bot_id,
        allow_mention=False,
    )
    if processed is None or dropped is None:
        return _INVALID_BOT_POLICY
    mentions_agent, process_if = processed
    _, drop_before_ai = dropped

    # Defaults to true. This gate discards work before the agent ever sees it, so
    # the first symptom of a pattern that does not match what the operator
    # expected is "the agent stopped answering my bot". At DEBUG there is nothing
    # in a normal log to explain it.
    audit = policy.get("audit_dropped_events", True)
    if not isinstance(audit, bool):
        logger.error(
            "slack: invalid bot policy for %s, dropping its messages: audit_dropped_events must be true or false",
            bot_id,
        )
        return _INVALID_BOT_POLICY
    allow_commands = policy.get("allow_commands", False)
    if not isinstance(allow_commands, bool):
        logger.error(
            "slack: invalid bot policy for %s, dropping its messages: allow_commands must be true or false",
            bot_id,
        )
        return _INVALID_BOT_POLICY
    return _BotPolicy(
        mode, mentions_agent, process_if, drop_before_ai, audit, allow_commands
    )


def _bot_policy_decision(
    policy: _BotPolicy, *, text: str, user_id: str
) -> tuple[bool, str]:
    """Whether a trusted bot event may create an agent run, plus an audit reason.

    Unmatched drops. `drop_before_ai` therefore does not decide the drop, it
    names one: a matched rule replaces "unmatched" in the audit line so an
    operator reading the log can tell a known routine event from a message no
    rule describes.
    """
    if policy.mode == "all":
        return True, "mode_all"
    if policy.mode == "drop":
        return False, "mode_drop"
    if policy.mode != "selective":
        # `_INVALID_BOT_POLICY`, or a mode nothing validated. Either way the
        # restriction the operator meant to write is not in force, so the
        # message does not run.
        return False, "invalid_policy"

    mentioned = f"<@{user_id}>" in text
    if policy.require_mention:
        # Narrowed dormant policy: the tag is necessary, the operator's
        # process_if rules (when any) must also match, and a drop rule
        # still drops a tagged post it names.
        if not mentioned:
            return False, "mention_required"
    elif policy.mentions_agent and mentioned:
        return True, "explicit_mention"

    for rule in policy.process_if:
        if rule.pattern.search(text):
            return True, rule.name

    for rule in policy.drop_before_ai:
        if rule.pattern.search(text):
            return False, rule.name
    if policy.require_mention and mentioned and not policy.process_if:
        return True, "explicit_mention"
    return False, "unmatched"


def _narrow_bot_policy(policy: _BotPolicy) -> _BotPolicy:
    """A dormant policy capped at the implied mention-only ceiling.

    A `bot_policies` entry written while the bot was unlisted used to
    activate *as written* the moment an approver allowed the bot from a
    first-contact card (or `unlisted_bots: allow` admitted it): mode
    `all` and `allow_commands: true` included, neither of which the
    card mentioned -- its button promised "only when it tags me". The
    operator may have written that policy for a bot they meant to list
    later; a card click is not that listing. So until the bot is in
    `allowed_senders`, its policy can only narrow the implied grant:
    mention required, no commands, drop rules and process_if rules
    still applied, drop/invalid still dropping.
    """
    if policy.mode in ("drop", "invalid"):
        return replace(policy, allow_commands=False)
    return replace(
        policy,
        mode="selective",
        mentions_agent=True,
        require_mention=True,
        allow_commands=False,
        audit_dropped_events=True,
    )


# How many queued jobs a bare-trigger listing shows before it summarises the
# rest. A listing is a glance, not a report, and it competes with the rest of
# the thread for screen.
JOB_LIST_LIMIT = 10
# Cap on remembered tapped suggestion menus. A tap usually retires the menu, so
# the spent set only grows on marks that failed; the cap bounds it regardless.
# An evicted press is still a duplicate: the press ledger remembers it.
SUGGESTION_SPENT_CAP = 500
# Why a tap turn's reply was held out of a shared room, as `shared_room.held_notice`
# names it to the owner: "matched <this>".
TAP_HOLD_REASON = "a turn started by a suggestion-button tap"
# A press cut off by a stop while it was being handed over runs as a turn at the next
# start, unless it is older than this: then its words may answer a question that has
# moved on, and the thread is asked instead.
PRESS_PICKUP_S = 600
# "May": a press whose delivery could not be recorded as done is asked for too.
PRESS_LOST_TEXT = (
    "A restart may have cut off your button press{button}. "
    "Please type your answer here if nobody has acted on it."
)
# The waits between tries of that line, about two and a half minutes in all. A
# judgment: a network that comes back slowly after a reboot, not one that stays away.
PRESS_ASK_PAUSES_S = (5.0, 30.0, 120.0)
# The one line a presser sees, only them, for a press that dispatched nothing.
PRESS_NOT_COUNTED = {
    "duplicate": "This press was not counted: it repeats an earlier press.",
    # Unlike a duplicate, this press did reach the agent: only its record is
    # in doubt (a failed fsync can leave the bytes written).
    "ledger-write-failed": (
        "This press was passed on, but it may not have been recorded."
    ),
}
# Prompt characters per listed row. Long enough to recognise the job you asked
# for, short enough that ten of them stay one screen.
JOB_LIST_PROMPT_CHARS = 80


def _fmt_job_age(enqueued_at: datetime | None, now: datetime) -> str:
    """Coarse age for a listing: `12s`, `4m`, `3h`, `2d`, or `?` when the id
    carried no timestamp."""
    if enqueued_at is None:
        return "?"
    seconds = max(0, int((now - enqueued_at).total_seconds()))
    for size, suffix in ((86400, "d"), (3600, "h"), (60, "m")):
        if seconds >= size:
            return f"{seconds // size}{suffix}"
    return f"{seconds}s"


def _resolve_job_command() -> str | None:
    """The background-job trigger, or None when the feature is switched off.

    Absent means the default; present-but-empty means off. The distinction is
    the opt-out — `SLACK_JOB_COMMAND=` in a `.env` is how an install that does
    not want a background-job trigger says so, and `get(name, default) or None`
    is what keeps those two cases apart.
    """
    configured = settings.lookup("SLACK_JOB_COMMAND")
    return (DEFAULT_JOB_COMMAND if configured is None else configured) or None


def _build_job_queue() -> JobQueue | None:
    """The producer's queue, or None when one cannot be built.

    `make_queue()` raises on an unrecognised `JOBS_QUEUE_KIND`. Now that the
    trigger is on by default, letting that propagate would mean a typo in the
    *jobs* configuration takes down the *Slack* daemon of an install that never
    thought about background jobs. Preflight catches the same mistake earlier
    and more legibly; this is the backstop for the paths that skip it, and it
    degrades to "no background jobs" rather than "no Slack".
    """
    try:
        return make_queue()
    except Exception as exc:
        logger.error(
            "slack: background jobs disabled — could not build the queue: %s", exc
        )
        return None


def _render_job_list(rows: list[QueueRow], channel: str, job_command: str) -> str:
    """The bare-trigger listing, as Slack mrkdwn.

    Scoped to `channel`: a listing prints other people's prompts verbatim, and
    in a shared channel the queue holds work from threads its readers were never
    part of. Jobs elsewhere are counted, never quoted, so the reader still knows
    the worker is busy without being shown what with.
    """
    usage = f"Usage: `{job_command} <task>` — runs in the background, replies here."
    here = [row for row in rows if row.origin.get("channel") == channel]
    elsewhere = len(rows) - len(here)

    lines: list[str] = []
    if not here:
        lines.append("No jobs queued from this channel.")
    else:
        now = datetime.now(UTC)
        shown = here[:JOB_LIST_LIMIT]
        lines.append(f"*{len(here)} job(s) from this channel:*")
        for row in shown:
            state = "running" if row.in_flight else "queued"
            prompt = (row.prompt or "").strip().replace("\n", " ") or "(no prompt)"
            if len(prompt) > JOB_LIST_PROMPT_CHARS:
                prompt = prompt[: JOB_LIST_PROMPT_CHARS - 1] + "…"
            # The prompt is somebody else's text rendered as mrkdwn: escape
            # it so a queued `<@U...>` or `<!channel>` in a prompt cannot
            # ping people from a listing they never asked to be in.
            lines.append(
                f"• `{state}` · {_fmt_job_age(row.enqueued_at, now)} · "
                f"{_escape_markup(prompt)}"
            )
        if len(here) > len(shown):
            lines.append(f"_…and {len(here) - len(shown)} more._")
    if elsewhere:
        lines.append(f"_{elsewhere} job(s) queued from other channels._")
    lines.append(usage)
    return "\n".join(lines)


def _footer_blocks(response: Response) -> list[dict]:
    """The stats and tools lines that close a reply."""
    stats, tools = footer_parts(response, "slack")
    blocks: list[dict] = []
    if stats:
        blocks.append(
            {"type": "context", "elements": [{"type": "mrkdwn", "text": stats}]}
        )
    if tools:
        blocks.append(
            {"type": "context", "elements": [{"type": "mrkdwn", "text": tools}]}
        )
    return blocks


def _suggestion_blocks(labels: list[str]) -> list[dict]:
    """The follow-up buttons under a reply; none when the agent suggested none."""
    if not labels:
        return []
    return [
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": label},
                    "action_id": f"cotf-sugg:{i}",
                }
                for i, label in enumerate(labels)
            ],
        }
    ]


def _reply_messages(body: str, response: Response) -> list[tuple[str, list[dict]]]:
    """Render a Response as the messages Slack will take, in order.

    A message cap sits below the per-block one, so a long reply goes out as
    several messages instead of one oversized post that Slack rejects whole. The
    body goes out as the agent wrote it, in a `markdown` block: Slack parses it
    server-side, so a list becomes a real `rich_text_list` that indents, and a
    table becomes a real `table` block. Converting to mrkdwn first would throw
    both away.

    The stats/tools footer and the suggestion buttons ride the last message only.
    Repeated per message they read as noise, and the buttons would sit above the
    rest of the reply.

    The whole reply is capped at `MAX_REPLY_MESSAGES` messages (D09): the
    body is truncated (with a visible notice) before splitting, so a
    runaway agent output cannot become hundreds of posts, and the splitter
    never runs on an unbounded string.
    """
    capped = truncate_reply(body, MAX_REPLY_MESSAGES * SLACK_MESSAGE_CHAR_LIMIT)
    chunks = _split_blocks(capped, limit=SLACK_MESSAGE_CHAR_LIMIT)
    while len(chunks) > MAX_REPLY_MESSAGES:
        # Block-boundary cuts can make many short chunks from a body that
        # is under the character cap; halve until the message cap holds,
        # keeping the truncation notice on the tail that survives.
        capped = truncate_reply(body, max(1, len(capped) // 2))
        chunks = _split_blocks(capped, limit=SLACK_MESSAGE_CHAR_LIMIT)
    last = len(chunks) - 1
    messages: list[tuple[str, list[dict]]] = []
    for index, chunk in enumerate(chunks):
        blocks: list[dict] = [{"type": "markdown", "text": chunk}]
        if index == last:
            blocks += _footer_blocks(response)
            blocks += _suggestion_blocks(response.suggestions)
        # The markdown block carries the chunk in full; the `text` fallback is
        # fitted under chat.update's 4,000-byte cap, because the suggestion-menu
        # retire re-sends it and Slack counts the cap in bytes, not characters.
        messages.append((fit_text_field(chunk), blocks))
    return messages


CONTINUE_ACTION_ID = "cotf-continue"


def _continue_button_value(channel: str, thread_ts: str | None) -> str:
    """Routing for the gate notice's button: the thread it resumes.

    Carried in the button `value` rather than derived from the tap's `message`
    field. Whether an ephemeral message's block_actions payload carries
    `thread_ts` is not something this code has verified, and deriving it wrong
    resumes the wrong session. Two ids, nothing secret, and the tap survives a
    restart for the same reason `_session_id_for` gives.
    """
    return f"{channel}|{thread_ts or ''}"


def _parse_continue_value(value: str) -> tuple[str, str | None] | None:
    """Split a button `value` back into (channel, thread_ts). None if malformed.

    A card outlives the process that drew it, so this parses what a previous
    build may have written. Anything that is not two fields is dropped by the
    caller rather than guessed at.
    """
    channel, _, thread = value.partition("|")
    if not channel or "|" in thread:
        return None
    return channel, thread or None


def _reply_limit_blocks(note: str, channel: str, thread_ts: str | None) -> list[dict]:
    """The gate notice: what happened, then one button to resume.

    The note goes in a `section` block rather than only in the message `text`.
    Slack renders `blocks` and stops rendering `text` as soon as blocks are
    present, so a card carrying only the actions block showed a bare button and
    never said what the limit was or what the button would do.

    One button, no menu: the notice has exactly one action, and the typed
    `$continue` prefix stays the alternative for anybody who would rather type.
    """
    return [
        {"type": "section", "text": {"type": "mrkdwn", "text": note}},
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Continue"},
                    "action_id": CONTINUE_ACTION_ID,
                    "value": _continue_button_value(channel, thread_ts),
                }
            ],
        },
    ]


REPLAY_ACTION_ID = "cotf-replay"


def _mention_notice_blocks(
    note: str, channel: str, thread_ts: str | None
) -> list[dict]:
    """The forgot-to-tag notice: what happened, then one button that runs the
    untagged messages as if they had carried the tag.

    Same shape as `_reply_limit_blocks`, and the note is in a `section` for the
    same reason. The routing is the thread only: the sender is whoever taps, and
    the card reaches nobody else.
    """
    return [
        {"type": "section", "text": {"type": "mrkdwn", "text": note}},
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Pick it up"},
                    "action_id": REPLAY_ACTION_ID,
                    "value": _continue_button_value(channel, thread_ts),
                }
            ],
        },
    ]


def _retire_suggestion_block(
    blocks: list[dict],
    label: str,
    *,
    mark: str = "✓",
    block_id: str = "",
    display: str = "",
    note: str = "",
) -> list[dict]:
    """Rebuild message blocks with the pressed menu collapsed to a status line.

    The whole pressed block goes on a tap, not just the tapped button: a second
    click must not send a second message. With `block_id`, only that actions
    block retires, and its status line keeps the id as `cotf-retired:<block_id>`
    so a reader can tell which menu was answered; other menus on the message stay
    live. Without one (or when no block carries it), every actions block retires,
    as before. The context block keeps the ✓ pick, and who made it, visible in
    the chat as history. The label is the clicked button's own text rather than
    something parsed out of the message body, so agent-rendered content is never
    re-read out of the payload.
    """
    text = f"{mark} {label} ({display})" if display else f"{mark} {label}"
    if note:
        text = f"{text} — {note}"
    targeted = bool(block_id) and any(
        b.get("type") == "actions" and b.get("block_id") == block_id for b in blocks
    )
    retired: list[dict] = []
    for block in blocks:
        if block.get("type") != "actions" or (
            targeted and block.get("block_id") != block_id
        ):
            retired.append(block)
            continue
        status: dict = {
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": text}],
        }
        if targeted:
            status["block_id"] = f"cotf-retired:{block_id}"
        retired.append(status)
    return retired


# Slack only shows a short single line for an option description; keep it well
# under the 75-char hard cap and truncate on a word boundary with an ellipsis.
SKILL_DESC_MAXLEN = 72


def _one_line(text: str) -> str:
    """Collapse whitespace and truncate to one short line for Slack display."""
    text = " ".join(text.split())
    if len(text) <= SKILL_DESC_MAXLEN:
        return text
    return (
        text[:SKILL_DESC_MAXLEN].rsplit(" ", 1)[0] or text[:SKILL_DESC_MAXLEN]
    ) + "…"


def _literal(text: str) -> str:
    """Make `text` safe to drop inside a mrkdwn code span.

    Slack has no general mrkdwn escape, so the only thing that keeps a code span
    literal is denying it the character that ends it. Newlines go too: a span
    cannot survive one, and the tail would render as ordinary mrkdwn.

    Used for an approval subject, which is partly agent-reachable (a broker
    route-scope request carries the path tail the agent asked for). Without this
    the agent can close the span and style the operator's own prompt.
    """
    return " ".join(text.replace("`", "'").split())


# Slack rejects a section text over 3000 characters, so a long detail has to be
# cut somewhere. Leaves room for the marker below.
_BLOCK_TEXT_LIMIT = 2900


def _fit_block(text: str) -> str:
    """`text` short enough for a Block Kit section, and honest when it was cut.

    An approval detail is the one thing the operator has to read before granting,
    so a silent truncation is the worst possible failure here: the tail is where
    a suspicious path or an unexpected method would sit. Says so instead.
    """
    if len(text) <= _BLOCK_TEXT_LIMIT:
        return text
    dropped = len(text) - _BLOCK_TEXT_LIMIT
    return f"{text[:_BLOCK_TEXT_LIMIT]}\n[{dropped} more characters, see the log]"


def _fit_progress_chunk(text: str) -> str:
    """One chunk, small enough to be a whole progress message on its own.

    Both caps, because a chunk that clears neither has nowhere to go. A body that
    outgrows its message rolls into a NEW one carrying just the newest chunk, so
    an unbounded chunk would arrive over the cap there too and roll again on
    every later chunk — a message per gap, which is the behavior appending exists
    to replace. `_fit_block` alone does not bound it: 2900 CJK characters clear
    its character cap and are 8700 bytes, more than twice the byte one.
    """
    return fit_text_field(_fit_block(text))


def _progress_blocks(text: str) -> list[dict]:
    """The turn's progress message as Slack blocks: one context block."""
    return [{"type": "context", "elements": [{"type": "mrkdwn", "text": text}]}]


def _progress_fits(text: str) -> bool:
    """Whether a grown progress body can still be sent as one edit.

    Two ceilings in two different units, and a body has to clear BOTH: a context
    block's text is capped in characters, and the `text` field the same request
    carries is capped in bytes. Which one binds depends on the script — 2900 CJK
    characters clear the character cap and are 8700 bytes, well over the byte one.
    Checking only bytes (what this did when a message was replaced rather than
    grown) would let `_fit_block` silently cut the tail of a body that is over the
    character cap, and the tail of an append-only timeline is the newest chunk in
    it: the one thing somebody watching a running turn is reading.
    """
    return (
        len(text) <= _BLOCK_TEXT_LIMIT
        and len(text.encode("utf-8")) <= SLACK_TEXT_FIELD_BYTES
    )


def _masked_text(text: str) -> str:
    """Reply/card text with controls stripped and secrets masked.

    Strip first so an escape/zero-width split cannot hide a token
    from the masker. Applied at the send boundary: the agent's reply
    is foreign text, and a credential it quotes must not be
    published into the thread for the thread's retention.
    """
    return mask_secrets(strip_controls(text))[0]


def _masked_response(response: Response) -> Response:
    body = _masked_text(response.body)
    suggestions = [_masked_text(label) for label in response.suggestions]
    if body == response.body and suggestions == response.suggestions:
        return response
    return replace(response, body=body, suggestions=suggestions)


def _approval_headline(request: ApprovalRequest) -> str:
    """The card's first line.

    Leads with `origin` when the requester set one, because those subjects are
    digests: `pty:Bash:f5771755993b` as a headline tells the operator nothing, and
    it pushed the command -- the thing being decided -- onto a second line on a
    phone. A requester whose subject is already readable (a host, a command) sets
    no origin and keeps the subject up here.
    """
    if request.origin:
        return f"*Permission request*  ({_literal(_masked_text(request.origin))})"
    return f"*Permission request*\n`{_literal(_masked_text(request.subject))}`"


def _decided_text(request: ApprovalRequest) -> str:
    """What a retired card should say was decided.

    A digest subject (every tool/pty grant) retires to kind + digest
    prefix only: the scope carries the command arguments, and leaving
    them in the thread after the decision is a standing copy of
    whatever the command carried, credentials included, long after
    the operator needed it to decide. The full scope is in the grant
    log. A readable subject with no digest (an egress host, a legacy
    program scope) keeps its masked scope/subject, which is the
    whole decision and carries no argument payload beyond it.
    """
    match = re.search(r"(?:#|:)([0-9a-f]{32,64})$", request.subject)
    if match:
        kind = re.split(r"[:#]", request.subject, maxsplit=1)[0]
        kind = _masked_text(kind)[:32] or "request"
        return f"{kind} sha256:{match.group(1)[:12]}"
    return _masked_text(request.scope or request.subject)


def _approval_footer(request: ApprovalRequest) -> str:
    """Grant lifetime, and nothing else.

    An earlier version put the subject here, then a `Covers:` line in front of it to
    make a digest subject mean something. Both were duplication: the detail block
    above already *is* the command, so a tool card said the same thing three times --
    `(Bash)`, then `chmod 700 .`, then `Covers: bash:chmod 700 .  bash:chmod`.

    Nothing is lost by dropping them. The grant key and the full command are both on
    the GRANTED line in the log, and a retired card records the command
    (`_decided_text`), so the decision is still traceable without spending three
    lines of a phone screen on it.
    """
    return f"Grant lasts {request.ttl_seconds / 60:.0f} min and dies on restart."


def _skill_option_groups(skills: list[tuple[str, str]]) -> list[dict]:
    """Group (name, description) skills by plugin namespace into Block Kit
    option_groups (label = plugin, or 'user' for un-namespaced names).

    A static_select shows these browsable on open, and option_groups lift the
    flat 100-option cap (up to 100 groups x 100 options), so the whole list is
    reachable without typing. Value stays the full `plugin:skill` name so the
    forward matches what the agent expects.
    """
    grouped: dict[str, list[tuple[str, str, str]]] = {}
    for name, desc in skills:
        plugin, sep, short = name.partition(":")
        if not sep:
            plugin, short = "user", name
        grouped.setdefault(plugin, []).append((name, short, desc))
    groups: list[dict] = []
    for plugin in sorted(grouped):
        options = []
        for name, short, desc in sorted(grouped[plugin], key=lambda t: t[1])[:100]:
            option = {
                "text": {"type": "plain_text", "text": short[:75]},
                "value": name[:75],
            }
            if desc:
                option["description"] = {"type": "plain_text", "text": _one_line(desc)}
            options.append(option)
        groups.append(
            {"label": {"type": "plain_text", "text": plugin[:75]}, "options": options}
        )
    return groups[:100]


def _string_or(value: object, default: str) -> str:
    return value if isinstance(value, str) else default


def _escape_markup(text: object) -> str:
    """Escape text for an XML-ish prompt block or a mrkdwn surface.

    `&` first, then the angle brackets: the result cannot close the tag it
    sits inside, cannot open a forged one, and on a mrkdwn surface cannot
    become a `<@U...>` / `<!channel>` mention or a `<url|label>` link.
    """
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _button_press(row: dict | None) -> ButtonPress | None:
    """The press record a turn is given, read off its press ledger line."""
    row = row or {}
    return ButtonPress.from_dict(
        {
            "press_id": row.get("press_id"),
            "user": row.get("user_id"),
            "display": row.get("display"),
            "channel_id": row.get("channel"),
            "thread_ts": row.get("thread_ts"),
            "menu_ts": row.get("message_ts"),
            "pressed_ts": row.get("action_ts"),
            "label": row.get("label"),
        }
    )


def _button_name(row: dict | None) -> str:
    """` "<label>"` of a press ledger line, or nothing. Letters, digits and hyphens
    only: no mention, link (a bare `a.example` is one), emoji or markup is left."""
    label = (row or {}).get("label")
    words = re.sub(r"[^\w-]|_", " ", label).split() if isinstance(label, str) else []
    return f' "{" ".join(words)[:75]}"' if words else ""


def _dedupe_key(channel: str, ts: str) -> str:
    """The processed-event ledger key: one message, in one channel.

    A bare `ts` is only unique inside its channel -- two channels can carry
    the same timestamp, and keying on it alone let a message in one channel
    suppress (or, read the other way, pre-claim) a different message with
    the same ts in another. Channel ids contain no colon, so the join is
    unambiguous.
    """
    return f"{channel}:{ts}"


def _is_slack_host(host: str) -> bool:
    """Whether `host` is a Slack-operated host a bearer token may go to."""
    host = host.lower()
    return (
        host == "slack.com"
        or host.endswith(".slack.com")
        or host == "slack-files.com"
        or host.endswith(".slack-files.com")
    )


def _valid_https_url(url: object) -> str | None:
    """`url` if it is a plain https URL with no credentials, else None.

    Userinfo and non-default ports are refused outright: both are ways to
    make a URL read as one host while connecting to another, and no Slack
    URL this frontend follows carries either.
    """
    if not isinstance(url, str) or not url:
        return None
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme != "https" or not parsed.hostname:
        return None
    if parsed.username or parsed.password or port not in (None, 443):
        return None
    return url


def _is_response_url(url: object) -> bool:
    """Whether `url` is a Slack interaction `response_url`.

    The payload supplies this URL and the frontend POSTs to it, so an
    unchecked value is a server-side request forgery primitive aimed at
    whatever the payload names. Slack issues these on exactly one host.
    """
    if _valid_https_url(url) is None:
        return False
    return urlparse(cast(str, url)).hostname == "hooks.slack.com"


def _is_slack_download_url(url: object) -> bool:
    """Whether `url` may receive the Slack bearer token as a file download."""
    if _valid_https_url(url) is None:
        return False
    return _is_slack_host(urlparse(cast(str, url)).hostname or "")


def _is_public_https_url(url: object) -> bool:
    """Whether a redirect target is a public https URL.

    A signed CDN hand-off may leave Slack's hosts (without the bearer
    token -- see `_download_file`), but it may not land on loopback, a
    private/link-local/reserved address literal, or `localhost`: those are
    the SSRF targets a forged redirect would aim at. Hostnames are not
    resolved here, so DNS rebinding to a private address remains possible;
    the initial URL is pinned to Slack hosts, which bounds who can choose
    the redirect at all.
    """
    if _valid_https_url(url) is None:
        return False
    host = (urlparse(cast(str, url)).hostname or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return True  # a hostname, not an address literal
    return address.is_global


def _payload_origin(payload: Mapping[str, Any]) -> str:
    """Where a payload came from, for a drop log: type, subtype, channel, user.

    A dropped payload is otherwise invisible: the operator cannot tell a
    shared channel from a stray event. Only routing fields are read, never
    the text, so a foreign workspace's message content stays out of the log.
    """

    def field(key: str) -> str:
        value = payload.get(key)
        if isinstance(value, Mapping):
            value = value.get("id")
        return value if isinstance(value, str) and value else "-"

    return (
        f"type={field('type')} subtype={field('subtype')} "
        f"channel={field('channel')} user={field('user')}"
    )


def _payload_team_ids(payload: Mapping[str, Any]) -> set[str]:
    """Every team id a Slack payload asserts, across its shapes.

    Events carry `team_id`/`team`/`user_team` at the top (when they carry
    any), interactions carry `team.id` and `user.team_id`, slash commands
    carry `team_id`, and an envelope's `authorizations` each name a team.
    All of them are claims about which workspace sent this; the team
    binding check compares every one it finds.
    """
    teams: set[str] = set()
    for key in ("team_id", "team", "user_team"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            teams.add(value)
        elif isinstance(value, Mapping):
            nested = value.get("id")
            if isinstance(nested, str) and nested:
                teams.add(nested)
    user = payload.get("user")
    if isinstance(user, Mapping):
        for key in ("team_id", "team"):
            value = user.get(key)
            if isinstance(value, str) and value:
                teams.add(value)
    authorizations = payload.get("authorizations")
    if isinstance(authorizations, list):
        for entry in authorizations:
            if isinstance(entry, Mapping):
                value = entry.get("team_id")
                if isinstance(value, str) and value:
                    teams.add(value)
    return teams


def _app_id_from_app_token(app_token: str) -> str:
    """The app id embedded in an `xapp-1-A...-...` app-level token, or "".

    Slack's app-token format carries the app id as its third segment. A
    token that does not parse that way yields "" -- no claim, no check --
    rather than a guessed id.
    """
    parts = app_token.split("-")
    if len(parts) >= 4 and parts[0] == "xapp" and parts[2].startswith("A"):
        return parts[2]
    return ""


def _session_key(channel: str, thread_ts: str | None) -> int:
    raw = f"{channel}:{thread_ts or 'root'}"
    return int(hashlib.sha256(raw.encode()).hexdigest()[:16], 16)


class _ConversationLookupError(Exception):
    """conversations.info failed in a way that does not answer membership.

    `error_class` names the failure without any message content: the exception
    type, plus Slack's error code for an API error.
    """

    def __init__(self, error_class: str) -> None:
        super().__init__(error_class)
        self.error_class = error_class


_SILENCED_REF_SUFFIX = ":silenced"


def _message_ref(channel: str, ts: str, *, silenced: bool = False) -> str:
    """The reference a turn carries for the message it answers.

    Opaque to the orchestrator, which only hands it back in `notify_start`.
    A channel id has no colon and a ts is digits and a dot, so the pair cannot
    collide with another pair.

    A silenced sender's message carries the mark in the reference itself, so
    the mark travels with the turn (`Turn.message`) rather than living only in
    the pending queue: a thread evicted past the session cap loses its queue,
    and its silenced turn was then answered when it started (ticket 1db4, a4e0
    Critic r1 finding 6)."""
    ref = f"{channel}:{ts}"
    return ref + _SILENCED_REF_SUFFIX if silenced else ref


def _ref_is_silenced(message: str | None) -> bool:
    """Whether a reference from `_message_ref` carries the silenced mark."""
    return bool(message) and message.endswith(_SILENCED_REF_SUFFIX)


# Set on the copy `_replay_gated` hands to `_ingest_event`. It travels with
# that copy into the failed-event store, so a held message replayed from there
# is still known to be one, and is exempt from the store's age window (ticket
# bef4). Defined in the store's module, which cannot import this one.
GATED_REPLAY_MARK = _FAILED_GATED_REPLAY_MARK


def _gated_sender(event: dict) -> str:
    """Who sent a gated message, the way ingest names a sender: the user id,
    else the bot id. The gated backlog's cap is counted per this value."""
    return str(event.get("user") or event.get("bot_id") or "")


def _ref_message(message: str) -> str:
    """The (channel, ts) part of a reference, without its silenced mark."""
    if message.endswith(_SILENCED_REF_SUFFIX):
        return message[: -len(_SILENCED_REF_SUFFIX)]
    return message


def _log_catchup_failure(task: asyncio.Task) -> None:
    """Log a catch-up task's exception, which nothing else reads."""
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        logger.error("catch-up failed: %s", error, exc_info=error)


def _has_replies_after(msg: dict, floor: str) -> bool:
    """Whether a top-level message read by catch-up has a reply newer than
    `floor`, by the `reply_count` and `latest_reply` history carries."""
    if _event_time(msg.get("ts", "")) is None:
        return False
    try:
        count = int(msg.get("reply_count") or 0)
    except (TypeError, ValueError):
        return False
    latest = _event_time(msg.get("latest_reply", ""))
    return count > 0 and latest is not None and latest > (_event_time(floor) or 0)


def _advance[K](positions: dict[K, str], key: K, event_ts: str) -> None:
    """Move one catch-up position forward, never backward.

    The caller has already checked `event_ts` with `_event_time`.
    """
    previous_time = _event_time(positions.get(key, ""))
    if previous_time is None or float(event_ts) >= previous_time:
        positions[key] = event_ts


def _earlier(ts: str, floor: str | None) -> str:
    """`ts`, or `floor` when that is given and older: where a read starts."""
    if floor is None:
        return ts
    floor_time = _event_time(floor)
    if floor_time is None:
        return ts
    ts_time = _event_time(ts)
    return floor if ts_time is None or floor_time < ts_time else ts


def _flatten_rich_elements(elements: list[dict]) -> str:
    """Flatten rich_text sub-elements into plain text."""
    parts: list[str] = []
    for el in elements or []:
        t = el.get("type")
        if t == "text":
            parts.append(el.get("text", ""))
        elif t == "user":
            parts.append(f"<@{el.get('user_id', '')}>")
        elif t == "link":
            parts.append(el.get("url", ""))
        elif t == "channel":
            parts.append(f"<#{el.get('channel_id', '')}>")
        elif "elements" in el:
            parts.append(_flatten_rich_elements(el.get("elements") or []))
    return "".join(parts)


def _text_from_blocks(blocks: list[dict]) -> str:
    """Extract plain text from block-kit blocks (sections, rich_text)."""
    parts: list[str] = []
    for block in blocks or []:
        btype = block.get("type")
        if btype == "rich_text":
            for element in block.get("elements") or []:
                if "elements" in element:
                    parts.append(_flatten_rich_elements(element.get("elements") or []))
        elif btype == "section":
            txt = block.get("text") or {}
            if txt.get("text"):
                parts.append(txt["text"])
    return "\n".join(p for p in parts if p)


def _text_from_context_block(block: dict) -> str:
    """Extract text from a context block's elements (plain_text/mrkdwn)."""
    parts: list[str] = []
    for el in block.get("elements") or []:
        if el.get("type") in ("plain_text", "mrkdwn"):
            txt = el.get("text")
            if txt:
                parts.append(txt)
    return " ".join(parts)


def _text_from_primary_blocks(blocks: list[dict]) -> str:
    """Extract text from non-rich_text blocks (section, header, context).

    rich_text blocks are skipped because they typically duplicate event.text
    in regular user messages. App posts and rich-block messages use the
    other block types, which is what we want to surface.
    """
    parts: list[str] = []
    for block in blocks or []:
        btype = block.get("type")
        if btype in ("section", "header"):
            txt = (block.get("text") or {}).get("text") or ""
            if txt:
                parts.append(txt)
        elif btype == "context":
            txt = _text_from_context_block(block)
            if txt:
                parts.append(txt)
    return "\n".join(parts)


def _is_forward_attachment(att: dict) -> bool:
    return bool(att.get("is_msg_unfurl")) or bool(
        att.get("channel_id") and att.get("ts")
    )


def _render_attachment(att: dict) -> str:
    """Render a non-forward attachment (app post, link preview) as plain text."""
    lines: list[str] = []
    if att.get("pretext"):
        lines.append(att["pretext"])
    if att.get("title"):
        lines.append(att["title"])
    if att.get("text"):
        lines.append(att["text"])
    if att.get("blocks") and not att.get("text"):
        block_text = _text_from_primary_blocks(att["blocks"])
        if block_text:
            lines.append(block_text)
    for field in att.get("fields") or []:
        title = field.get("title") or ""
        value = field.get("value") or ""
        if title and value:
            lines.append(f"{title}: {value}")
        elif value:
            lines.append(value)
    return "\n".join(lines)


def _flatten_primary_content(event: dict) -> str:
    """Capture block-kit / attachment content from the primary message.

    Surfaces app-bot posts, link unfurls, and rich-block messages that would
    otherwise be lost because event.text is empty or a degraded fallback.
    Skips attachments handled by _extract_forwards to avoid double-rendering.
    """
    parts: list[str] = []
    blocks_text = _text_from_primary_blocks(event.get("blocks") or [])
    if blocks_text:
        parts.append(blocks_text)
    for att in event.get("attachments") or []:
        if _is_forward_attachment(att):
            continue
        rendered = _render_attachment(att)
        if rendered:
            parts.append(rendered)
    return "\n".join(parts)


def _extract_forwards(event: dict) -> list[dict]:
    """Collect forwarded/quoted messages from event attachments and blocks.

    Returns a list of dicts with keys: channel_id, channel_name, ts,
    author_name, author_id, text. Missing fields default to empty strings.
    """
    forwards: list[dict] = []

    # Shape A: legacy attachments[] from "Share message to..." and permalink unfurls.
    for att in event.get("attachments") or []:
        is_unfurl = bool(att.get("is_msg_unfurl"))
        has_ref = bool(att.get("channel_id") and att.get("ts"))
        if not (is_unfurl or has_ref):
            continue
        body = att.get("text") or ""
        if not body and att.get("blocks"):
            body = _text_from_blocks(att["blocks"])
        if not body:
            continue
        forwards.append(
            {
                "channel_id": att.get("channel_id", ""),
                "channel_name": att.get("channel_name", ""),
                "ts": att.get("ts", ""),
                "author_name": att.get("author_name", ""),
                "author_id": att.get("author_id", ""),
                "text": body,
            }
        )

    # Shape B: top-level blocks[] with rich_text_quote elements.
    for block in event.get("blocks") or []:
        if block.get("type") != "rich_text":
            continue
        for element in block.get("elements") or []:
            if element.get("type") != "rich_text_quote":
                continue
            body = _flatten_rich_elements(element.get("elements") or [])
            if not body:
                continue
            forwards.append(
                {
                    "channel_id": "",
                    "channel_name": "",
                    "ts": "",
                    "author_name": "",
                    "author_id": "",
                    "text": body,
                }
            )

    return forwards


def _render_forward(fwd: dict) -> str:
    """Render a forwarded-message dict as a labeled XML block for the prompt.

    Every interpolated value is escaped, the body included: a forwarded
    message is a third party's text relayed by whoever shared it, and an
    unescaped `</body></forwarded_message>` in it would close this block
    early and continue as if it were the sender's own words. The caller
    additionally fences the whole block as untrusted. `author_id` rides
    along beside the display name because the name is chosen by its owner
    and the id is not -- attribution the agent can reason about needs the
    stable half.
    """
    lines: list[str] = ["<forwarded_message>"]
    src_bits: list[str] = []
    if fwd.get("channel_name"):
        src_bits.append(f"#{_escape_markup(fwd['channel_name'])}")
    if fwd.get("author_name"):
        src_bits.append(f"@{_escape_markup(fwd['author_name'])}")
    if fwd.get("ts"):
        src_bits.append(_escape_markup(fwd["ts"]))
    if src_bits:
        lines.append(f"  <source>{' · '.join(src_bits)}</source>")
    if fwd.get("author_id"):
        lines.append(f"  <author_id>{_escape_markup(fwd['author_id'])}</author_id>")
    if fwd.get("channel_id"):
        lines.append(f"  <channel_id>{_escape_markup(fwd['channel_id'])}</channel_id>")
    if fwd.get("ts"):
        lines.append(f"  <thread_ts>{_escape_markup(fwd['ts'])}</thread_ts>")
    lines.append("  <body>")
    lines.append(_escape_markup(fwd.get("text", "")))
    lines.append("  </body>")
    lines.append("</forwarded_message>")
    return "\n".join(lines)


class AsyncTimeoutRetryHandler(AsyncConnectionErrorRetryHandler):
    """Retry a Slack call that raised asyncio.TimeoutError.

    slack_sdk registers a connection-error handler by default, but its error
    types do not include timeouts. aiohttp raises asyncio.TimeoutError when the
    client's 30 s total timeout elapses, and that exception carries no message,
    so the existing log line recorded a blank reason and the reply was dropped.
    The parent is reused only for its retry plumbing; the error list is replaced.
    """

    def __init__(self, max_retry_count: int = TIMEOUT_RETRIES) -> None:
        super().__init__(
            max_retry_count=max_retry_count,
            error_types=[TimeoutError],
        )


# The shape of a user or bot id, for telling a real entry from a malformed one.
_SLACK_ID = re.compile(r"[UWB][A-Z0-9_]+")


class SlackFrontend(Frontend):
    def __init__(
        self,
        app_token: str,
        token: str,
        user_id: str,
        allowed_user_ids: set[str] | None = None,
        blocked_senders: set[str] | None = None,
        allowed_bot_ids: set[str] | None = None,
        silent_sender_ids: set[str] | None = None,
        owner_sender_ids: set[str] | None = None,
        bot_policies: Mapping[str, object] | None = None,
        approver_ids: set[str] | None = None,
        job_command: str | None = None,
        job_queue: JobQueue | None = None,
        team_id: str = "",
        bot_id: str = "",
    ) -> None:
        # The workspace this install belongs to, from preflight's auth.test.
        # Empty means unbound (a directly constructed frontend): payloads are
        # then not team-checked, because there is nothing to check against.
        # Production construction binds it, and from then on a payload that
        # asserts a different team -- or, for interactions, no team at all --
        # is dropped. `bot_id` is this app's own B... id under a bot token,
        # so its own posts can be recognised as its own.
        self._team_id = team_id
        self._own_bot_id = bot_id
        self._identity_mismatch = False
        # One WARNING per process for teamless payloads `_team_ok` lets
        # through (unbound, or bound but a plain message asserting no team):
        # the acceptance is deliberate, but it must not be silent, and
        # per-message would bury the log it is meant to surface in.
        self._teamless_warned = False
        self._app_token = app_token
        self._user_id = user_id
        # Producer side of the background-jobs bridge. Trigger and queue resolve
        # together, here rather than at import: injecting a queue alone could
        # not switch the feature on, since the branch gated on the module
        # global, and a caller had to reach in and patch that too. Resolving at
        # construction also means a SLACK_JOB_COMMAND that only exists in .env
        # works — `main` loads DATA_DIR/.env before this runs, whereas the
        # import-time binding needed the value already in the environment.
        # `None` means "not specified, read the environment"; `""` means off.
        # Without that split a caller could rename the trigger but never
        # disable it, since every falsy override would fall through to the
        # default — the same absent-vs-blank distinction the setting itself makes.
        self._job_command = (
            job_command if job_command is not None else _resolve_job_command()
        ) or None
        # The same file queue the worker reads (make_queue), so the trigger and
        # claude-jobs agree on one inbox.
        self._job_queue: JobQueue | None = job_queue or (
            _build_job_queue() if self._job_command else None
        )
        # Access control is read per message, not pinned here, so adding a sender
        # to config.yaml takes effect on their next message instead of on the next
        # restart. A caller that passes a set is pinning it (every test does), and
        # `None` means "read the config" -- the same absent-vs-empty split the job
        # command makes, because an explicitly empty set is a real answer.
        self._pinned_allowed_user_ids = allowed_user_ids
        self._pinned_blocked_senders = blocked_senders
        self._pinned_allowed_bot_ids = allowed_bot_ids
        # Read by `_allowed_bot_ids`, which the init log below already calls.
        self._bot_approvals_cache: tuple[Path, bot_approvals.BotApprovals] | None = None
        self._pinned_silent_sender_ids = silent_sender_ids
        self._pinned_owner_sender_ids = owner_sender_ids
        self._pinned_bot_policies = bot_policies
        self._pinned_approver_ids = approver_ids
        # bot_id -> (canonical config, parsed policy). Compiling an
        # operator's patterns on every event from a chatty bot is waste, and
        # re-validating one is worse: a typo used to log an error once per
        # message, forever, burying the rest of the Slack log.
        self._bot_policy_cache: dict[str, tuple[str, _BotPolicy | None]] = {}
        logger.debug(
            "init: user_id=%s, allowed_user_ids=%s, allow_all=%s, blocked_senders=%s, allowed_bot_ids=%s, silent_sender_ids=%s",
            user_id,
            self._allowed_user_ids,
            self._allow_all_senders,
            self._blocked_senders,
            self._allowed_bot_ids,
            self._silent_sender_ids,
        )
        # A bot token (xoxb-) replies as the app, so Bolt's own self-event
        # filter correctly drops our reply echoes — let it. A user token (xoxp-)
        # replies as the human, and we deliberately keep self-events so messages
        # typed from another Slack client still reach the agent; dedup of our own
        # replies then falls to _our_sent_timestamps (which _catchup relies on
        # regardless, since fetched history bypasses Bolt's filter).
        self._is_bot_token = token.startswith("xoxb-")
        self._app = AsyncApp(
            token=token, ignoring_self_events_enabled=self._is_bot_token
        )
        # slack_sdk ships one default handler, for connection errors. A 429 is
        # not one: without this, a rate-limited reactions.add or chat_update
        # raises, gets logged, and the mark simply never appears -- a dropped
        # :eyes: or a suggestion menu that stays clickable. Both are Tier 3
        # methods, so a burst of turns can reach the limit. The handler honours
        # Slack's own Retry-After.
        self._app.client.retry_handlers.append(
            AsyncRateLimitErrorRetryHandler(max_retry_count=RATE_LIMIT_RETRIES)
        )
        # The default connection-error handler does not cover timeouts, so a
        # request that waited out the 30 s client timeout was never retried and
        # the reply was lost (2026-10-26: three in sixteen minutes). Retrying a
        # timing-out POST can duplicate a message that did reach Slack; a rare
        # duplicate is the better trade against a reply the user never sees.
        self._app.client.retry_handlers.append(
            AsyncTimeoutRetryHandler(max_retry_count=TIMEOUT_RETRIES)
        )
        self._handler: AsyncSocketModeHandler | None = None
        self._on_message: IncomingMessageHandler | None = None
        self._recovery_task: asyncio.Task | None = None
        self._orchestrator: Orchestrator | None = None
        self._warm_task: asyncio.Task | None = None
        # The catch-up a Socket Mode `hello` starts. Held so it is not
        # collected mid-run, and so a test can await it.
        self._hello_task: asyncio.Task | None = None
        # The timed retry an unfinished catch-up arms (`CATCHUP_RETRY_FIRST_S`),
        # and the wait the next one will use; None is the first wait.
        self._catchup_retry: asyncio.Task | None = None
        self._catchup_retry_delay: float | None = None
        # When the DM pass first stayed unfinished in this episode (wall
        # clock), and whether the operator was told (`CATCHUP_STALL_ALERT_S`).
        self._catchup_unfinished_since: float | None = None
        self._catchup_stall_alerted = False
        # Set by stop(): a scan that ends after it arms no retry.
        self._stopping = False
        # In-flight `slack.direct_forward_command` runs, held so they are not
        # collected mid-run. Never awaited by the message path.
        self._forward_tasks: set[asyncio.Task] = set()
        # In-flight `slack.thread_delivery_command` runs, by (channel, ts), and
        # by (channel, menu ts, block id) for a press. The
        # message is not marked processed until one ends, so a copy that arrives
        # meanwhile is dropped here and one after a restart runs again.
        self._deliveries: dict[tuple[str, ...], asyncio.Task] = {}
        # The presses the last process left, read at start; and the run over them,
        # which the first `hello` starts, held until it ends.
        self._cut_off_presses: list[dict] = []
        self._press_pickup: asyncio.Task | None = None
        # From the Socket Mode `hello` frame. Catch-up skips this app's posts.
        self._app_id = ""
        self._sessions: OrderedDict[int, tuple[str, str | None]] = OrderedDict()
        # Slash commands have a channel but no thread timestamp. Remember the
        # most recent registered session in each channel, plus the one that is
        # currently running, so a slash command targets a real message or
        # command-anchor session instead of an unregistered root.
        self._our_sent_timestamps: deque[str] = deque(maxlen=500)
        self._processed_events_cache: tuple[Path, ProcessedEvents] | None = None
        self._ingesting_events: set[tuple[str, str]] = set()
        self._watermarks_cache: tuple[Path, SlackWatermarks] | None = None
        self._dm_read_through_cache: tuple[Path, DmReadThrough] | None = None
        self._forwarded_cache: tuple[Path, ProcessedEvents] | None = None
        self._gated_seen_cache: tuple[Path, ProcessedEvents] | None = None
        # A `hello` that lands while a catch-up runs starts no second scan; it
        # sets this, and the running task scans once more when it is done.
        self._catchup_again = False
        # When the latest catch-up scan began; a follow-up reads from no later.
        self._catchup_started: str | None = None
        self._watermarks_restored = False
        self._failed_events_cache: tuple[Path, FailedSlackEvents] | None = None
        # Open first-contact cards for unlisted bots: nonce -> card, and the
        # bot's one open nonce, so a chatty bot cannot fill the alert channel.
        # In memory only: after a restart the next tagged post asks again.
        self._bot_cards: dict[str, bot_approvals.BotCard] = {}
        self._bot_card_by_bot: dict[str, str] = {}
        # Unknown `slack.unlisted_bots` values already warned about.
        self._warned_unlisted_modes: set[str] = set()
        self._press_ledger_cache: tuple[Path, button_presses.PressLedger] | None = None
        self._active_channels: dict[str, str] = {}  # channel_id -> last event_ts
        # (channel_id, thread_ts) -> last event_ts. History omits thread replies.
        self._active_threads: dict[tuple[str, str], str] = {}
        self._channel_types: dict[str, str] = {}  # channel_id -> channel_type
        # Conversations, as (channel, thread_ts), that the running catch-up
        # read got a `_CATCHUP_GONE_ERRORS` answer for. Reset by each scan.
        self._catchup_gone: set[tuple[str, str]] = set()
        self._own_dm: dict[str, tuple[bool, float]] = {}
        # Membership is authorization state, not immutable channel metadata.
        # Cache definitive answers briefly, and never cache an answer produced by
        # an API failure.
        self._own_dm_ttl = 60.0
        # Who can read a room, for the shared-room check. The job worker builds
        # its own over its own client, so both mean the same by "shared".
        self._rooms = SlackRooms(
            self._app.client, owners=self._owner_ids, own_id=lambda: self._user_id
        )
        # session -> whether someone besides an owner can read its room, resolved
        # with the session's metadata. Read by `session_facts` for the prompt line.
        self._shared_sessions: dict[int, bool] = {}
        self._connected_once = False
        self._workspace_names: dict[int, str] = {}
        # session -> the per-thread directory name this session had before
        # workspaces were shared, and the key its files move under. Both come
        # from the same resolution as the workspace name, so a thread that was
        # never resolved has neither and migrates nothing.
        self._legacy_workspace_names: dict[int, str] = {}
        self._thread_keys: dict[int, str] = {}
        self._sender_names: dict[int, str] = {}
        self._channel_contexts: dict[int, str] = {}
        # session -> channel name, or "" for a DM/group DM. Set alongside the
        # workspace name and read by `persona_source` to tell a channel (keyed by
        # id or name) from a DM (keyed by whoever is talking).
        self._channel_names: dict[int, str] = {}
        self._user_name_cache: dict[str, str] = {}  # slack user_id -> display name
        # slack user_id -> (live non-bot account, monotonic expiry)
        # (see _is_live_person for the lifetimes)
        self._human_user_cache: dict[str, tuple[bool, float]] = {}
        # One warning per cap episode for first-contact cards.
        self._bot_card_cap_warned = False
        self._account_senders: dict[int, str] = {}
        self._session_sender_ids: dict[int, str] = {}  # session -> slack user_id
        self._dm_channels: dict[str, str] = {}  # slack user_id -> im channel id
        self._pending_msg: dict[
            int, deque[tuple[str, str]]
        ] = {}  # session -> FIFO of (channel, ts)
        self._pending_reply_suppressed: dict[int, deque[bool]] = {}
        # (channel, ts, block_id) -> None for suggestion menus already tapped.
        # The menu retire is a chat_update that can fail; this is the
        # synchronous guard that stops a re-tap from sending twice, and the press
        # ledger is its durable half across a restart or a cap eviction.
        self._spent_menus: dict[tuple[str, str, str], None] = {}
        # `extensions.slack_suggestion`, loaded by `start`. Empty: presses run as before.
        self.suggestion_hooks = extensions.Hooks()
        # `extensions.slack_route` and `extensions.slack_event`, also loaded by
        # `start`. Empty: routes and events go as before.
        self.route_hooks = extensions.Hooks()
        self.event_hooks = extensions.Hooks()
        # The (channel, menu ts) a tap queued as its turn's message, from the tap
        # until that turn completes or is retired. `send` holds such a turn's
        # reply out of a shared room; `route_for` journals the mark, so a turn
        # resumed after a restart is still known to be a tap. A count, not a set:
        # two taps on one menu (different block ids) queue two turns with the
        # same key, and the first to finish must not unmark the second.
        self._tap_turns: Counter[tuple[str, str]] = Counter()
        self._in_flight: dict[int, tuple[str, str]] = {}
        self._in_flight_reply_suppressed: dict[int, bool] = {}
        # session -> (channel, ts, body) of the running turn's progress messages,
        # oldest first. `send_progress` appends each chunk to the last one, so the body
        # it already holds is carried here beside its ts: Slack has no "append"
        # call, only `chat.update` with a whole new body, so the adapter is the
        # only place that can know what that body currently is. `end_progress`
        # pops them at the end of every turn, so a later turn never edits a
        # message an earlier one left behind.
        self._progress_messages: dict[int, list[tuple[str, str, str]]] = {}
        # session -> turns handed to the agent. Counted at dispatch (`_charge_turn`)
        # rather than at the reply, so the gate reads a count that already
        # includes every message queued ahead of the one it is looking at.
        self._reply_counts: dict[int, int] = {}
        # session -> the gate notice waiting out its delay. One per thread, so a
        # sender who fires three messages into a gated thread gets one warning.
        self._gate_notices: dict[int, asyncio.Task[None]] = {}
        # session -> monotonic time the notice can no longer be deferred past.
        # Held across reschedules, which is what bounds the debounce.
        self._gate_deadlines: dict[int, float] = {}
        # session -> the gated messages, oldest first, held as the events
        # themselves so the Continue button can replay them exactly. A list
        # because a burst is several messages, and the card belongs to the thread:
        # one press has to recover everything the gate dropped, not just the last
        # one. Only the newest wears GATED_EMOJI, so a burst leaves one mark. The
        # resume paths pop the list, and that is what removes the reaction.
        self._gated_msgs: dict[int, list[dict]] = {}
        # session -> everyone who has tagged the bot in that thread. A set rather
        # than the last one: a later tagger must not silently take over an earlier
        # tagger's claim. See `_hint_mention_required`.
        self._mention_taggers: dict[int, set[str]] = {}
        # (session, user) -> that person's reminder waiting out its delay. Keyed
        # per person because two of them can be pending in one thread at once.
        self._mention_notices: dict[tuple[int, str], asyncio.Task[None]] = {}
        # (session, user) -> that person's untagged messages since their last tag,
        # oldest first, held as the events so the notice's button can replay them.
        # Kept apart from `_mention_notices` because a new untagged message
        # restarts the notice but must not lose the earlier messages.
        self._untagged_msgs: dict[tuple[int, str], list[dict]] = {}
        # nonce -> future awaiting an approve/deny click. Keyed by nonce so the
        # button's `value` stays opaque and a subject never has to be encoded
        # into a client-supplied field.
        self._pending_approvals: dict[str, asyncio.Future[bool]] = {}
        # nonce -> (channel, message ts, team_id) the approval card was
        # posted to. A click is compared against it: the nonce says which
        # request, this says the click came from the card that asked.
        self._pending_approval_context: dict[str, tuple[str, str, str]] = {}
        # (channel, ts, block_id) -> suggestion labels as rendered. The tap
        # resolves its label from here, never from the payload's copy, so a
        # menu somebody else posted with our action ids cannot put words in
        # an allowed sender's mouth.
        self._suggestion_labels: OrderedDict[tuple[str, str, str], list[str]] = (
            OrderedDict()
        )
        # sender_id -> monotonic dispatch times inside the quota window.
        self._sender_turn_times: dict[str, deque[float]] = {}
        # trigger_id -> monotonic time honoured, for interaction dedupe.
        self._seen_triggers: OrderedDict[str, float] = OrderedDict()
        # (channel, user_id, thread_ts) -> skill names the open picker
        # offered that person, so a submit can only pick from its own menu.
        self._picker_offers: dict[tuple[str, str, str], set[str]] = {}
        # (channel, ts) -> monotonic time a gated/untagged event was held,
        # for the backlog replay age cap.
        self._backlog_held_at: dict[tuple[str, str], float] = {}
        self._status_started: dict[int, float] = {}  # session -> turn start (mono)
        self._status_verbs: dict[int, list[str]] = {}  # session -> shuffled verbs

    @staticmethod
    def _skip(loud: bool, reason: str, *args: object) -> None:
        """Record a message the frontend will not act on.

        Ten branches in `_handle_message` can refuse a message, and every one
        of them logged at DEBUG. A deployed daemon runs at INFO -- measured on
        this install's own log, 0 DEBUG records in a full day -- so a message
        that was silently refused left no record at all, and "it never answered
        me" had nothing to read back. That is why the dedupe path could never
        be traced.

        `loud` marks the refusals that can swallow something a person
        deliberately sent, and those go to INFO. The routine ones stay at
        DEBUG: our own replies come back on every turn, and an untrusted bot
        posted 88 times in one day here. Promoting those too would bury the
        five that matter, and a log nobody can skim is the same as no log.
        """
        logger.log(logging.INFO if loud else logging.DEBUG, "skipped: " + reason, *args)

    def _team_ok(self, payload: Mapping[str, Any], *, require: bool = False) -> bool:
        """Whether a payload belongs to the bound workspace.

        Unbound installs (no team_id from preflight) check nothing. Bound:
        every team id the payload asserts must be ours, and with `require`
        (interactions, slash commands, views -- shapes Slack always stamps
        with a team) asserting none is itself a mismatch. Plain message
        events do not reliably carry a team, so they are checked only on
        what they assert.

        Both teamless acceptances -- unbound, and bound-but-unasserted --
        warn once per process. They are the shapes a foreign workspace's
        payload would take if it ever reached this socket, so the operator
        gets one line naming the origin rather than silence; once, because
        plain messages asserting no team are routine in a bound install.
        """
        if self._identity_mismatch:
            return False
        if not self._team_id:
            if not self._teamless_warned:
                self._teamless_warned = True
                logger.warning(
                    "slack: no team binding; payloads are not team-checked: %s",
                    _payload_origin(payload),
                )
            return True
        teams = _payload_team_ids(payload)
        if not teams:
            if require:
                logger.warning(
                    "slack: dropping payload with no team_id (bound team %s)",
                    self._team_id,
                )
                return False
            if not self._teamless_warned:
                self._teamless_warned = True
                logger.warning(
                    "slack: payload with no team_id accepted (bound team %s): %s",
                    self._team_id,
                    _payload_origin(payload),
                )
            return True
        if teams != {self._team_id}:
            logger.warning(
                "slack: dropping payload for team(s) %s (bound team %s): %s",
                sorted(teams),
                self._team_id,
                _payload_origin(payload),
            )
            return False
        return True

    def _is_processed(self, channel: str, ts: str) -> bool:
        """Whether (channel, ts) is in the dedupe ledger.

        A bare-ts entry is a pre-binding ledger row (or an own-post recorded
        without its channel); it still counts, so an upgrade does not
        re-run the tail of the old ledger. New rows are always composite.
        """
        return _dedupe_key(channel, ts) in self._processed_ts or (
            bool(ts) and ts in self._processed_ts
        )

    def _mark_processed(self, channel: str, ts: str) -> None:
        if ts:
            self._processed_ts.add(_dedupe_key(channel, ts))

    def _sender_quota_ok(self, sender_id: str) -> bool:
        """Whether `sender_id` is inside the per-sender turn quota."""
        if not sender_id:
            return False
        now = time.monotonic()
        times = self._sender_turn_times.get(sender_id)
        if not times:
            return True
        while times and now - times[0] >= PER_SENDER_TURN_WINDOW_SECONDS:
            times.popleft()
        return len(times) < PER_SENDER_TURN_LIMIT

    def _admit_button_turn(self, session_id: int | None, sender_id: str) -> str | None:
        """The shared gate for suggestion/slash/picker dispatch.

        None admits; a string is the refusal reason. The per-thread reply
        soft limit applies where the entry point targets an existing thread
        (a suggestion tap, a picker opened from a message); the per-sender
        quota applies everywhere, because slash/picker turns mint a fresh
        thread whose own budget starts at zero every time.
        """
        if not sender_id or not self._is_allowed(sender_id):
            return "not authorized"
        if (
            session_id is not None
            and self._reply_counts.get(session_id, 0) >= reply_soft_limit()
        ):
            return "thread reply limit reached"
        if not self._sender_quota_ok(sender_id):
            return "per-sender turn quota reached"
        return None

    def _claim_trigger(self, trigger_id: str) -> bool:
        """Claim an interaction trigger id; False for a redelivery.

        An empty id cannot be deduped and is let through (the caller
        separately refuses to open a picker without one).
        """
        if not trigger_id:
            return True
        now = time.monotonic()
        seen = self._seen_triggers
        while seen:
            oldest_id, oldest_at = next(iter(seen.items()))
            if now - oldest_at < TRIGGER_DEDUPE_TTL_SECONDS:
                break
            seen.pop(oldest_id)
        if trigger_id in seen:
            logger.info("slack: dropping redelivered trigger %s", trigger_id)
            return False
        seen[trigger_id] = now
        while len(seen) > TRIGGER_DEDUPE_CAP:
            seen.popitem(last=False)
        return True

    def _senders(self, key: str, pinned: set[str] | None) -> set[str]:
        """One sender set: the pinned override, else the current config.

        Goes through `checks.resolve_slack_ids` so the deprecated split allowlists
        still merge exactly as they did at startup -- one resolver, not two that can
        drift.
        """
        if pinned is not None:
            return pinned
        return checks.resolve_slack_ids(settings.environment(), key)

    def _configured_senders(self) -> set[str]:
        """The one configured allowlist, before the human/bot prefix split."""
        return checks.resolve_slack_ids(
            settings.environment(), "SLACK_ALLOWED_SENDER_IDS"
        )

    @property
    def _allowed_user_ids(self) -> set[str]:
        """Human senders allowed to trigger the agent, plus the token's own id.

        One configured list routes by Slack id prefix: `B…` is a bot and takes the
        trusted-bot path below, everything else (`U…`/`W…`/`*`) is a human. The
        own-id union replaces an `.add(user_id)` mutation of the caller's set. With a
        bot token that id is the BOT's, which is why an operator has to list their own
        U… id (or `*`) for their DMs to get through.
        """
        pinned = self._pinned_allowed_user_ids
        base = (
            pinned
            if pinned is not None
            else {sid for sid in self._configured_senders() if not sid.startswith("B")}
        )
        return base | {self._user_id}

    @property
    def _allow_all_senders(self) -> bool:
        return "*" in self._allowed_user_ids

    @property
    def _blocked_senders(self) -> set[str]:
        """Blocks both humans (U…) and bots (B…) — a single sender denylist."""
        return self._senders("SLACK_BLOCKED_SENDER_IDS", self._pinned_blocked_senders)

    @property
    def _allowed_bot_ids(self) -> set[str]:
        """Bot senders that bypass the @mention gate, by `B…` prefix."""
        # An approver's "allow" on a first-contact card counts as a listing.
        return self._listed_bot_ids() | self._bot_approvals.allowed()

    def _listed_bot_ids(self) -> set[str]:
        """Bots the operator listed in config, before any approval."""
        pinned = self._pinned_allowed_bot_ids
        if pinned is not None:
            return set(pinned)
        return {sid for sid in self._configured_senders() if sid.startswith("B")}

    def _implied_policy_applies(self, bot_id: str) -> bool:
        """Whether admission is by card/allow-mode, under the mention ceiling.

        A listed bot is the operator's explicit trust and takes its
        policy as written (or none); a bot admitted any other way --
        a first-contact allow, or `unlisted_bots: allow` -- is capped
        at mention-only, its own dormant policy narrowed to fit. An
        approver's "ignore" is not overridden by allow mode.
        """
        if bot_id in self._listed_bot_ids():
            return False
        if bot_id in self._bot_approvals.allowed():
            return True
        return (
            self._unlisted_bots_mode() == "allow"
            and self._bot_approvals.decision(bot_id) != bot_approvals.IGNORE
        )

    @property
    def _processed_ts(self) -> ProcessedEvents:
        """Event ids this install has acted on, surviving a restart.

        Cached against its own path rather than rebuilt per call the way
        `orchestrator._journal` is: a journal is a path and nothing else, while
        this reads its file on construction. Re-keying on the path keeps the
        one property `_journal` has, that a later redirection of DATA_DIR is
        still seen, without re-reading the set on every message.
        """
        path = DATA_DIR / "state" / "slack.events.json"
        cached = self._processed_events_cache
        if cached is None or cached[0] != path:
            cached = (path, ProcessedEvents(path))
            self._processed_events_cache = cached
        return cached[1]

    @property
    def _watermarks(self) -> SlackWatermarks:
        """Recent active conversations, surviving a daemon restart."""
        path = DATA_DIR / "state" / "slack.watermarks.json"
        cached = self._watermarks_cache
        if cached is None or cached[0] != path:
            cached = (path, SlackWatermarks(path))
            self._watermarks_cache = cached
        return cached[1]

    @property
    def _bot_approvals(self) -> bot_approvals.BotApprovals:
        """Approver decisions about unlisted bots, surviving a restart."""
        path = DATA_DIR / "state" / bot_approvals.STATE_NAME
        cached = self._bot_approvals_cache
        if cached is None or cached[0] != path:
            cached = (path, bot_approvals.BotApprovals(path))
            self._bot_approvals_cache = cached
        return cached[1]

    @property
    def _dm_read_through(self) -> DmReadThrough:
        """How far catch-up has read each of the bot's DMs, beside the positions."""
        path = DATA_DIR / "state" / "slack.unseen_dms.json"
        cached = self._dm_read_through_cache
        if cached is None or cached[0] != path:
            cached = (path, DmReadThrough(path))
            self._dm_read_through_cache = cached
        return cached[1]

    @property
    def _forwarded(self) -> ProcessedEvents:
        """Messages already handed to the direct forward, as "channel/ts",
        surviving a restart.

        Apart from `_processed_ts` on purpose: that set means a turn was handed
        off, and a skipped sender's message must stay out of it. Catch-up reads
        some spans twice by design (every DM from where catch-up last read it
        through, live messages since included; a follow-up scan; a DM evicted
        from the position store before a restart), and a forwarded message is
        not idempotent for the
        operator. Bounded by `ProcessedEvents`' capacity (the last 1,000
        forwards); a message forwarded longer ago than that and read again is
        forwarded again.
        """
        path = DATA_DIR / "state" / "slack.forwarded.json"
        cached = self._forwarded_cache
        if cached is None or cached[0] != path:
            cached = (path, ProcessedEvents(path))
            self._forwarded_cache = cached
        return cached[1]

    @property
    def _gated_seen(self) -> ProcessedEvents:
        """Messages the reply limit gated, as "channel/ts", surviving a restart.

        A gated message is never marked processed: the Continue button replays
        it from `_gated_msgs`. Its position moved, so a reconnect did not read
        it again; but a DM is read again from its read-through, live messages
        since included, and a re-read gated it again (another notice) or,
        after a restart had reset the reply count, ran it without Continue.
        Catch-up leaves a message in this set alone. Bounded like the
        forwarded set (the last 1,000).
        """
        path = DATA_DIR / "state" / "slack.gated.json"
        cached = self._gated_seen_cache
        if cached is None or cached[0] != path:
            cached = (path, ProcessedEvents(path))
            self._gated_seen_cache = cached
        return cached[1]

    @property
    def _press_ledger(self) -> button_presses.PressLedger:
        """Counted button presses, one JSON line each, surviving a restart."""
        path = DATA_DIR / "state" / button_presses.LEDGER_NAME
        cached = self._press_ledger_cache
        if cached is None or cached[0] != path:
            cached = (path, button_presses.PressLedger(path))
            self._press_ledger_cache = cached
        return cached[1]

    @property
    def _press_marker(self) -> Path:
        return DATA_DIR / "state" / button_presses.MARKER_NAME

    def _record_press(self, record: dict) -> bool:
        """Append one press to the ledger; False when it was not recorded.

        A press with no channel or message ts has nothing to be keyed on and is
        not recorded. A failed write also withdraws the start-up marker, so a
        reader stops trusting a ledger that has stopped recording until a
        restart proves it writable again.
        """
        if not (record["channel"] and record["message_ts"]):
            return False
        try:
            self._press_ledger.append(record)
        except ValueError as exc:
            logger.warning("press ledger: could not record press: %s", exc)
            return False
        except OSError as exc:
            logger.warning("press ledger: could not record press: %s", exc)
            button_presses.withdraw_marker(self._press_marker)
            return False
        return True

    def _open_press_ledger(self) -> None:
        """Create the press ledger if absent, then write the start-up marker.

        The marker is written only once the ledger exists, so its presence says
        this running process records presses. A failure here costs the ledger,
        never the connection: presses still dispatch, and each one logs a
        `ledger-write-failed` drop line. A failure of the marker alone (no
        `ps`) leaves no marker, and presses are still recorded.
        """
        # An old marker goes first, so a failure below leaves none behind.
        button_presses.withdraw_marker(self._press_marker)
        try:
            self._press_ledger.ensure()
        except OSError as exc:
            logger.error("press ledger: cannot open at start: %s", exc)
            return
        try:
            button_presses.write_marker(
                self._press_marker, ledger_name=button_presses.LEDGER_NAME
            )
        except button_presses.StartTimeError as exc:
            logger.error(
                "press ledger: cannot write the start-up marker, which needs `ps` "
                "to read this process's start time: %s; no marker written, "
                "presses are still recorded",
                exc,
            )
        except OSError as exc:
            logger.error(
                "press ledger: cannot write the start-up marker: %s; no marker "
                "written, presses are still recorded",
                exc,
            )

    def _press_seen(self, key: tuple[str, str, str]) -> bool:
        """Whether the ledger already holds `key`.

        A ledger that cannot be read answers False, so duplicate protection is
        off until it reads again; the start-up marker is withdrawn then, exactly
        as for a failed append, so readers stop trusting it until a restart.
        """
        ledger = self._press_ledger
        seen = ledger.has(key)
        if ledger.read_failed:
            button_presses.withdraw_marker(self._press_marker)
        return seen

    @property
    def _failed_events(self) -> FailedSlackEvents:
        """Events whose handler raised before any side effect, for a retry."""
        path = DATA_DIR / "state" / "slack.failed_events.json"
        cached = self._failed_events_cache
        if cached is None or cached[0] != path:
            cached = (path, FailedSlackEvents(path))
            self._failed_events_cache = cached
        return cached[1]

    def _record_watermark(
        self, channel: str, event_ts: str, channel_type: str = "", thread_ts: str = ""
    ) -> None:
        """Advance the in-memory and durable catch-up positions together.

        The thread's position advances too, because the history call never
        returns replies. That includes a thread's root: the reply COTF posts
        under it starts a thread, and the sender's next reply lands there.
        """
        if channel_type in KNOWN_CHANNEL_TYPES:
            self._channel_types[channel] = channel_type
        if _event_time(event_ts) is None:
            return
        # A reply moves only its thread. Moving the channel too let a live reply
        # that lands during catch-up push the channel past a top-level message
        # the outage missed.
        if not thread_ts or thread_ts == event_ts:
            self._advance_position(channel, "", event_ts, channel_type)
        if thread_ts:
            self._advance_position(channel, thread_ts, event_ts, channel_type)

    def _advance_position(
        self, channel: str, thread_ts: str, event_ts: str, channel_type: str = ""
    ) -> None:
        """Move one channel ("" thread) or thread position, in memory and on disk."""
        if thread_ts:
            _advance(self._active_threads, (channel, thread_ts), event_ts)
        else:
            _advance(self._active_channels, channel, event_ts)
        self._watermarks.record(channel, event_ts, channel_type, thread_ts=thread_ts)

    def _restore_watermarks(self) -> int:
        """Merge recent persisted positions before the initial history scan."""
        if self._watermarks_restored:
            return 0
        self._watermarks_restored = True
        restored = 0
        for entry in self._watermarks.recent():
            if entry.thread_ts:
                _advance(
                    self._active_threads, (entry.channel, entry.thread_ts), entry.ts
                )
            else:
                _advance(self._active_channels, entry.channel, entry.ts)
            if entry.channel_type in KNOWN_CHANNEL_TYPES:
                self._channel_types[entry.channel] = entry.channel_type
            restored += 1
        return restored

    def _remember_sent_timestamp(self, event_ts: object, channel: str = "") -> None:
        """Keep one COTF-authored Slack event out of live and restart catch-up.

        The durable ledger row is the composite (channel, ts) key when the
        channel is known; a bare ts is the legacy shape `_is_processed`
        still honours.
        """
        if not isinstance(event_ts, str) or not event_ts:
            return
        self._our_sent_timestamps.append(event_ts)
        if channel:
            self._mark_processed(channel, event_ts)
        else:
            self._processed_ts.add(event_ts)

    @property
    def _silent_sender_ids(self) -> set[str]:
        return self._senders("SLACK_SILENT_SENDER_IDS", self._pinned_silent_sender_ids)

    def _is_silent(self, sender_id: str, bot_id: str | None = None) -> bool:
        """Whether this sender is listed in `silent_senders`.

        A silent sender is heard and never answered: a plain message runs a turn
        whose reply is not posted, and everything else they can send (a `$`
        command, a slash command, a shortcut, a button tap) is dropped where it
        enters, before it posts or reaches the orchestrator. A bot post is listed
        by its bot id, a person by their user id.
        """
        silent = self._silent_sender_ids
        return bool(bot_id and bot_id in silent) or bool(
            sender_id and sender_id in silent
        )

    def _control_command(self, text: str) -> str | None:
        """Name the `$` command `text` is, or None for a plain message.

        The one parser: `_process_event`'s command branches dispatch on it, and
        the silent-sender drop asks it, so a command cannot be answered in one
        place and missed in the other. `$stop` and `$compact` match exactly;
        `$model`, the job trigger and `$continue` take arguments. The trigger is
        a command only while the job queue is on; otherwise it is plain text.
        Checked in the order the branches used to test them.
        """
        stripped = text.strip()

        def takes_args(command: str) -> bool:
            return stripped == command or stripped.startswith(command + " ")

        if stripped == STOP_COMMAND:
            return "stop"
        if stripped == COMPACT_COMMAND:
            return "compact"
        if takes_args(MODEL_COMMAND):
            return "model"
        job_command = self._job_command
        if job_command and self._job_queue is not None and takes_args(job_command):
            return "job"
        if takes_args(CONTINUE_COMMAND):
            return "continue"
        return None

    @staticmethod
    def _ignore_silenced_command(
        channel: str, thread_ts: str | None, command: str, sender_id: str
    ) -> None:
        """The one trace a silenced sender's command leaves: it is not acted on,
        and nothing is posted to say so (ticket a4e0)."""
        logger.info(
            "slack %s/%s: ignored %s from silenced sender %s",
            channel,
            thread_ts,
            command,
            sender_id,
        )

    @property
    def _owner_sender_ids(self) -> set[str]:
        """The ids on the list that can be a Slack id at all.

        `*`, `true`, a blank block entry and a nested list all flatten to a non-empty
        string, and none of them can match a sender. Keeping them would make a list
        admitting nobody look like a working one, in the startup log above all.
        """
        try:
            owners = self._senders(
                "SLACK_OWNER_SENDER_IDS", self._pinned_owner_sender_ids
            )
        except (ValueError, OSError) as exc:
            # Strict settings refuse a broken file. Here that is a list with
            # nobody on it, which closes every owner gate.
            logger.error("slack: slack.owner_senders cannot be read: %s", exc)
            return set()
        return {owner for owner in owners if _SLACK_ID.fullmatch(owner)}

    @property
    def _owner_list_in_force(self) -> bool:
        """Whether `slack.owner_senders` narrows the entrances at all.

        Only a list that is truly absent leaves them open. A value that yields no
        usable id (a mapping, a null left by commenting out its entries, blanks, an
        empty environment variable) and a file that cannot be read both count as in
        force with nobody on it: this gate must not open because its setting broke.
        """
        if self._pinned_owner_sender_ids is not None:
            return bool(self._pinned_owner_sender_ids)
        try:
            if "SLACK_OWNER_SENDER_IDS" in settings.environment():
                return True
        except (ValueError, OSError):
            return True
        return settings.operator_has("slack", "owner_senders") is not False

    def _bot_policy(self, bot_id: str) -> _BotPolicy | None:
        """Return the bot's optional policy, re-reading operator config live.

        None only when the bot has no policy entry and no implied one. A
        malformed table, or an entry present but empty, is a restriction
        the operator tried to write and got wrong, so it parses to the
        drop-everything invalid policy rather than back into the
        unrestricted trusted-bot bypass. A bot admitted by card or by
        `unlisted_bots: allow` gets its own policy narrowed to the
        mention-only ceiling (`_narrow_bot_policy`), never as written.
        """
        policies: object
        if self._pinned_bot_policies is not None:
            policies = self._pinned_bot_policies
        else:
            policies = settings.operator("slack").get("bot_policies", {})
        if not isinstance(policies, Mapping):
            canonical = repr(policies)
            cached = self._bot_policy_cache.get(bot_id)
            if cached is not None and cached[0] == canonical:
                return cached[1]
            logger.error(
                "slack: invalid bot_policies, dropping bot messages: "
                "expected a mapping, got %s",
                type(policies).__name__,
            )
            self._bot_policy_cache[bot_id] = (canonical, _INVALID_BOT_POLICY)
            return _INVALID_BOT_POLICY
        present = bot_id in policies
        raw = policies.get(bot_id)
        narrow = self._implied_policy_applies(bot_id)
        if not present and narrow:
            # Allowed from a card, or admitted by `unlisted_bots: allow`:
            # reach the agent only by tagging it.
            present, raw = True, bot_approvals.IMPLIED_POLICY
        # repr, not a hash: the block is a handful of keys, and an equal repr
        # means an equal parse. A miss costs one re-parse, never a wrong answer.
        # Presence rides along: absent and present-but-null both read as None,
        # and only the first of those means "no policy". Narrowing rides
        # along too: listing the bot (or revoking its allow) changes the
        # effective policy without changing the written one.
        canonical = repr((present, raw, narrow))
        cached = self._bot_policy_cache.get(bot_id)
        if cached is not None and cached[0] == canonical:
            return cached[1]
        if present and raw is None:
            logger.error(
                "slack: invalid bot policy for %s, dropping its messages: "
                "the entry is empty (expected a mapping)",
                bot_id,
            )
            policy: _BotPolicy | None = _INVALID_BOT_POLICY
        else:
            policy = _parse_bot_policy(bot_id, raw)
        if policy is not None and narrow:
            policy = _narrow_bot_policy(policy)
        self._bot_policy_cache[bot_id] = (canonical, policy)
        return policy

    def _bot_policy_summary(self, bot_id: str) -> str:
        """What allowing this bot would actually grant, for its card.

        The dormant-policy half is the point: an approver must see that
        config.yaml already names a policy for this bot, what it says,
        and that Allow activates it only narrowed to mention-only --
        the full policy takes effect if the operator lists the bot.
        """
        policies: object
        if self._pinned_bot_policies is not None:
            policies = self._pinned_bot_policies
        else:
            policies = settings.operator("slack").get("bot_policies", {})
        scope = bot_approvals.DEFAULT_SCOPE
        days = bot_approvals.approval_expiry_days()
        if days:
            scope += f" This allow would expire in {days} day(s)."
        elif days is None:
            scope += (
                " slack.bot_approval_expiry_days is invalid, so allows "
                "are not honoured until it is fixed."
            )
        if not isinstance(policies, Mapping):
            return (
                scope + " config.yaml's slack.bot_policies is not a mapping; "
                "this bot's posts drop until that is fixed."
            )
        if bot_id not in policies:
            return scope + " No bot_policies entry names this bot."
        policy = _parse_bot_policy(bot_id, policies.get(bot_id))
        if policy is None or policy.mode == "invalid":
            return (
                scope + " config.yaml has a bot_policies entry for this bot "
                "that does not parse; its posts drop until it is fixed."
            )
        rules = ", ".join(
            [f"process_if: {rule.name}" for rule in policy.process_if]
            + [f"drop_before_ai: {rule.name}" for rule in policy.drop_before_ai]
        )
        return (
            scope + f" config.yaml already has a bot_policies entry for this bot "
            f"(mode: {policy.mode}, allow_commands: "
            f"{str(policy.allow_commands).lower()}"
            + (f", {rules}" if rules else "")
            + "). Allow does NOT activate it as written: it is narrowed "
            "to the mention-only ceiling above until the bot is listed "
            "in slack.allowed_senders."
        )

    def set_orchestrator(self, orchestrator: object) -> None:
        from claude_on_the_fly.orchestrator import Orchestrator

        if not isinstance(orchestrator, Orchestrator):
            raise TypeError(f"Expected Orchestrator, got {type(orchestrator)}")
        self._orchestrator = orchestrator

    def workspace_name(self, chat_id: int) -> str:
        return f"slack/{self._workspace_names.get(chat_id, str(chat_id))}"

    def display_label(self, chat_id: int) -> str:
        """`slack/channel/C09AB… #general`, `slack/dm/U012… Hoss Huang`.

        The id stays in front: it keys the workspace directory and the tmux
        session, so the cell still matches what the rest of the dashboard
        shows. A group DM has no name of its own, so it is labelled by kind.
        A channel whose `conversations_info` call failed has its own id stored
        as the name, and printing that twice tells the operator nothing.
        """
        name = self.workspace_name(chat_id)
        kind = self._workspace_names.get(chat_id, "").split("/", 1)[0]
        if kind == "dm":
            sender = self._sender_names.get(chat_id, "")
            return f"{name} {sender}" if sender else name
        if kind == "mpim":
            return f"{name} group-dm"
        channel_name = self._channel_names.get(chat_id, "")
        if channel_name and not name.endswith(channel_name):
            return f"{name} #{channel_name}"
        return name

    def legacy_workspace(self, chat_id: int) -> LegacyWorkspace | None:
        name = self._legacy_workspace_names.get(chat_id)
        if name is None:
            return None
        return LegacyWorkspace(f"slack/{name}", self._thread_keys[chat_id])

    def sender_name(self, chat_id: int) -> str:
        return self._sender_names.get(chat_id, "unknown")

    def account_subjects(self, chat_id: int) -> tuple[str, str]:
        """Use immutable Slack identifiers rather than display names."""
        entry = self._sessions.get(chat_id)
        channel = entry[0] if entry is not None else ""
        return channel, self._account_senders.get(
            chat_id, self._session_sender_ids.get(chat_id, "")
        )

    def session_facts(self, chat_id: int) -> dict[str, str]:
        facts: dict[str, str] = {}
        entry = self._sessions.get(chat_id)
        if entry is not None:
            channel, thread_ts = entry
            kind = self._workspace_names.get(chat_id, "").split("/", 1)[0]
            label = {"dm": "dm", "mpim": "group-dm", "channel": "channel"}.get(
                kind, "conversation"
            )
            name = self._channel_names.get(chat_id, "")
            facts["conversation"] = f"{label} {channel}" + (f" #{name}" if name else "")
            facts["thread"] = thread_ts or "root"
        sender_id = self._session_sender_ids.get(chat_id)
        if sender_id:
            facts["sender_id"] = sender_id
        sender_name = self._sender_names.get(chat_id)
        if sender_name:
            facts["sender_name"] = sender_name
        if self._shared_sessions.get(chat_id):
            line = shared_room.prompt_line(self._hold_rules())
            if line:
                facts["audience"] = line
        return facts

    def sender_identity(self, chat_id: int) -> str:
        """Stable Slack user id used for prompt/memory routing."""
        return self._session_sender_ids.get(chat_id, str(chat_id))

    def channel_context(self, chat_id: int) -> str:
        return self._channel_contexts.get(chat_id, "dm")

    def persona_source(self, chat_id: int) -> Path | None:
        """The `slack.personas` file for this thread's channel, or None.

        Candidates are built per call, not cached with the rest of the session
        metadata: a DM's persona may be keyed on the sender, and that id is not
        always known at the moment the workspace name is (a message with no `user`
        field resolves the session without one). Reading it live means the persona
        lands as soon as the id does, and an edited config takes effect on the next
        message.
        """
        entry = self._sessions.get(chat_id)
        channel = entry[0] if entry else ""
        name = self._channel_names.get(chat_id, "")
        if name:
            keys = (channel, name)
        else:
            # DM or group DM. Its channel id is stable per conversation, so it can
            # be keyed directly; the sender id is what makes one person's DMs
            # separable from everyone else's.
            keys = (channel, self._session_sender_ids.get(chat_id, ""), "dm")
        return persona_for("slack", tuple(key for key in keys if key))

    def describe(self) -> dict[str, str]:
        from claude_on_the_fly.orchestrator import _redact_token

        allowed = (
            "*" if self._allow_all_senders else ",".join(sorted(self._allowed_user_ids))
        )
        return {
            "app_token": _redact_token(self._app_token),
            "token_kind": "bot" if self._is_bot_token else "user",
            "user_id": self._user_id,
            "team_id": self._team_id or "<unbound>",
            "allowed_users": allowed or "<none>",
            "blocked_senders": ",".join(sorted(self._blocked_senders)) or "<none>",
            "allowed_bots": ",".join(sorted(self._allowed_bot_ids)) or "<none>",
            "silent_senders": ",".join(sorted(self._silent_sender_ids)) or "<none>",
            "owner_senders": self._describe_owner_senders(),
        }

    def _evict_stale_sessions(self) -> None:
        """Drop the least-recently-active threads once over the session cap.

        _sessions is an OrderedDict moved-to-end on every message, so the front
        is the oldest by last activity. Active threads (in-flight, or replied to
        recently) sit at the back and are never the eviction candidate.
        """
        while len(self._sessions) > session_cap():
            oldest_id = next(iter(self._sessions))
            self._forget_session(oldest_id)
            logger.debug("evicted stale session %s", oldest_id)

    def _remember_session(
        self, session_id: int, channel: str, thread_ts: str | None
    ) -> None:
        """Mark a thread as the most recently active, evicting past the cap.

        Every entry point that routes a turn goes through here, so a thread the
        cap evicted (or a process restart dropped) re-hydrates on next contact
        instead of being unreachable.
        """
        self._sessions[session_id] = (channel, thread_ts)
        self._sessions.move_to_end(session_id)
        self._evict_stale_sessions()

    def route_for(self, chat_id: int, *, message: str | None = None) -> dict:
        """What a pending turn has to be journaled with to be picked back up.

        Two things, and they are different. The thread (`channel`, `thread_ts`) is
        where the *reply* goes: `_session_key` is a one-way hash of that pair, so
        the chat id alone cannot address it again. `message_ts` is the message that
        *asked*, which is where the reactions go -- without it a resumed turn runs
        with no hourglass and no eyes, and the person cannot tell it came back.

        Empty when the session is unknown, which makes the turn unroutable and is
        why `restore_route` treats it as such.

        `message` is the reference the turn was dispatched with, and names the
        message by that reference, the way `notify_start` finds it: "" journals
        no message, and one that is not pending is journaled as silenced, with
        a warning, so neither a replay nor an offer-back can post for it. The
        newest pending entry is NOT this turn's whenever another message was
        ingested while this one's enqueue awaited (ticket a4e0, Critic r1
        finding 2). None, a caller that does not say, keeps that newest-entry
        reading; the orchestrator always says.
        """
        entry = self._sessions.get(chat_id)
        if entry is None:
            return {}
        channel, thread_ts = entry
        route: dict = {"channel": channel, "thread_ts": thread_ts}
        pending = self._pending_msg.get(chat_id)
        suppressed = self._pending_reply_suppressed.get(chat_id) or deque()
        index: int | None = None
        silenced = False
        if message is None:
            if pending:
                index = len(pending) - 1
                # Its silenced mark goes with it, or a restart answers a
                # silenced sender's queued message.
                if len(suppressed) != len(pending):
                    logger.warning(
                        "route_for: chat_id=%s has %d pending messages and %d marks",
                        chat_id,
                        len(pending),
                        len(suppressed),
                    )
                else:
                    silenced = suppressed[-1]
        elif message:
            index = self._pending_index(pending, message)
            if pending is None or index is None:
                logger.warning(
                    "route_for: chat_id=%s message %s is not pending; "
                    "journaled as silenced",
                    chat_id,
                    message,
                )
                silenced = True
            elif index >= len(suppressed):
                logger.warning(
                    "route_for: chat_id=%s message %s has no mark; "
                    "journaled as silenced",
                    chat_id,
                    message,
                )
                silenced = True
            else:
                silenced = suppressed[index] or _ref_is_silenced(message)
        if silenced:
            # Both names for one mark. `suppress_reply` is the one the rest of the
            # code reads; `reply_suppressed` is the one earlier builds of this
            # branch wrote and read, so a rollback still withholds the reply.
            route["suppress_reply"] = True
            route["reply_suppressed"] = True
        if pending and index is not None:
            route["message_ts"] = pending[index][1]
            if pending[index] in self._tap_turns:
                route["via"] = "button"
            self.route_hooks.annotate(chat_id, pending[index][1], route)
        workspace = self._session_metadata(chat_id)
        if workspace is not None:
            route["workspace"] = workspace
        return route

    def _session_metadata(self, chat_id: int) -> dict | None:
        """What `_resolve_session_metadata` filled in, as one journalable dict.

        A replay runs before any message arrives to resolve the thread again,
        and `restore_route` is synchronous with no Slack client to ask. Carrying
        the resolved names with the turn is what keeps a replayed turn in the
        workspace the person was in: without them `workspace_name` falls back to
        `slack/<session key>`, a directory nothing else ever uses, and the turn
        runs in an empty one with no memory of the thread.
        """
        name = self._workspace_names.get(chat_id)
        if name is None:
            return None
        return {
            "name": name,
            "legacy": self._legacy_workspace_names.get(chat_id),
            "thread_key": self._thread_keys.get(chat_id, "root"),
            "sender_id": self._session_sender_ids.get(chat_id),
            "sender_name": self._sender_names.get(chat_id),
            "context": self._channel_contexts.get(chat_id),
            "channel_name": self._channel_names.get(chat_id),
        }

    def _restore_metadata(self, chat_id: int, workspace: object) -> None:
        """Put back what `_session_metadata` journaled. A route from before the
        field existed, or a junk one, leaves the tables alone: the next typed
        message resolves the thread, the same as it always did."""
        if chat_id in self._workspace_names or not isinstance(workspace, dict):
            return
        name = workspace.get("name")
        if not isinstance(name, str) or not name:
            return
        self._workspace_names[chat_id] = name
        self._thread_keys[chat_id] = _string_or(workspace.get("thread_key"), "root")
        self._channel_names[chat_id] = _string_or(workspace.get("channel_name"), "")
        optional = (
            ("legacy", self._legacy_workspace_names),
            ("sender_id", self._session_sender_ids),
            ("sender_name", self._sender_names),
            ("context", self._channel_contexts),
        )
        for key, table in optional:
            value = workspace.get(key)
            if isinstance(value, str) and value:
                table[chat_id] = value

    def restore_route(self, chat_id: int, route: dict) -> str:
        """Re-register a journaled turn so a replay behaves like a fresh message.

        The same move `_handle_suggestion_tap` makes for a button pressed after a
        restart: these tables are in memory and empty now, so what they held has
        to come back from whatever carried it. A route without a channel is dropped
        rather than registered as a half-session that `send` would fail on.

        Restoring `_pending_msg` is what makes the resume visible in the only place
        it should be. `notify_start` pops from it to swap the hourglass for eyes,
        and `notify_complete` clears them when the reply lands, so a resumed turn
        gets the same reaction lifecycle as any other and needs no announcement.

        The message's silenced mark comes back beside it, so a silenced sender's
        replayed message is not answered (ticket a4e0). A route journaled before
        the mark was recorded carries none, and restores as not silenced, which
        is what that build did with it too. Returns the message's reference for
        the replayed turn, or "" when the route names no message.
        """
        channel = route.get("channel")
        if not isinstance(channel, str) or not channel:
            logger.warning(
                "slack: pending turn for chat_id=%s has no channel, cannot restore",
                chat_id,
            )
            return ""
        thread_ts = route.get("thread_ts")
        self._remember_session(
            chat_id, channel, thread_ts if isinstance(thread_ts, str) else None
        )
        self._restore_metadata(chat_id, route.get("workspace"))
        message_ts = route.get("message_ts")
        silent = (
            # `reply_suppressed` is read only from a route an earlier build of
            # this branch journaled, which carries no `suppress_reply`.
            bool(route.get("suppress_reply", route.get("reply_suppressed") is True))
            or self._is_silent(
                route.get("replay_user", ""), route.get("replay_bot", "")
            )
        )
        if isinstance(message_ts, str) and message_ts:
            # Before the append: a hook that refuses the route leaves no
            # half-restored pending entry behind.
            hooked_silent = self.route_hooks.restore(
                chat_id, channel, message_ts, route
            )
            silent = silent or bool(hooked_silent)
        elif silent:
            # Journaled silenced with no message (`route_for` could not find
            # it): an entry with no ts still carries the mark, so the replayed
            # turn starts silenced. Nothing reacts to an empty ts.
            message_ts = ""
        else:
            return ""
        # Appended in replay order, and always as a pair, so the two queues
        # stay the same length.
        self._pending_msg.setdefault(chat_id, deque()).append((channel, message_ts))
        self._pending_reply_suppressed.setdefault(chat_id, deque()).append(silent)
        if route.get("via") == "button":
            self._tap_turns[(channel, message_ts)] += 1
        return _message_ref(channel, message_ts, silenced=silent)

    def _forget_session(self, session_id: int) -> None:
        """Drop every per-session dict entry for one thread. All of this state
        is reconstructable, so a re-hydrating thread just re-resolves it."""
        self._sessions.pop(session_id, None)
        self._workspace_names.pop(session_id, None)
        self._legacy_workspace_names.pop(session_id, None)
        self._thread_keys.pop(session_id, None)
        self._sender_names.pop(session_id, None)
        self._channel_contexts.pop(session_id, None)
        self._channel_names.pop(session_id, None)
        self._shared_sessions.pop(session_id, None)
        self._session_sender_ids.pop(session_id, None)
        if self._forget_gated(session_id):
            # Held owner messages were kept, so the thread stays at the limit:
            # a new owner message is held behind them, not run ahead of them,
            # and Continue replays all of it in typed order (bef4 Critic r1 MED).
            self._reply_counts[session_id] = max(
                self._reply_counts.get(session_id, 0), reply_soft_limit()
            )
        else:
            self._reply_counts.pop(session_id, None)
        self._cancel_thread_mention_notices(session_id)
        self._mention_taggers.pop(session_id, None)
        for key in [key for key in self._untagged_msgs if key[0] == session_id]:
            self._untagged_msgs.pop(key)
        for key in self._pending_msg.pop(session_id, None) or ():
            self._untap(key)
        self._pending_reply_suppressed.pop(session_id, None)
        self.route_hooks.forget(session_id)
        in_flight = self._in_flight.pop(session_id, None)
        if in_flight is not None:
            self._untap(in_flight)
        # `_in_flight_reply_suppressed` stays: the turn is still running, and
        # if the thread comes back before it ends, its reply must still be
        # withheld. `notify_complete` (every started turn reaches it) and the
        # next `notify_start` are what clear it, so it holds at most one entry
        # per running turn (ticket 1db4, a4e0 Critic r1 finding 6).

    def _forget_gated(self, session_id: int) -> bool:
        """The reply gate's part of forgetting a thread: keep the owner's held
        messages, and drop the rest with a log line saying what went. Returns
        whether anything was kept, so the caller keeps the thread at its limit.

        A thread is forgotten when another thread pushes it past the session
        cap, which can happen while its owner has messages held behind the gate.
        Dropping them took the messages and their card with them, and nobody was
        told (ticket bef4, 1db4 Critic r3 LOW-3). The backlog is keyed by the
        thread's hash, which is the same when the thread re-hydrates, and the
        card's button routes by channel and thread, so keeping the entry is all
        it takes for the next press to run them. The pending notice is kept with
        them, since it is the owner's only way to learn the thread stopped; it
        needs nothing that eviction clears.

        "Owner" is `_is_owner`. With `slack.owner_senders` set, that is the ids
        on that list. With it absent, `_is_owner` is `_is_allowed`, so every
        allowed person's held messages are kept, and only a trusted bot's (its
        `B…` id is on a list of its own) are dropped. The entry outlives the
        session cap and is bounded only by the per-sender cap on each kept
        thread; it lives in memory, so a restart clears it. Everyone else's go
        as they did before, now logged.
        """
        held = self._gated_msgs.get(session_id) or []
        kept = [event for event in held if self._is_owner(_gated_sender(event))]
        dropped = [event for event in held if event not in kept]
        if dropped:
            logger.warning(
                "slack: evicted thread dropped %d held message(s) from non-owners: %s",
                len(dropped),
                ", ".join(str(event.get("ts")) for event in dropped),
            )
        if not kept:
            self._cancel_gate_notice(session_id)
            return False
        self._gated_msgs[session_id] = kept
        logger.info(
            "slack: evicted thread keeps %d held owner message(s) for Continue: %s",
            len(kept),
            ", ".join(str(event.get("ts")) for event in kept),
        )
        return True

    # --- Lifecycle ---

    async def start(self, on_message: IncomingMessageHandler) -> None:
        # First, so a configured hook that does not load stops the daemon before
        # it listens for a single press.
        self.suggestion_hooks = _load_suggestion_hooks(self)
        self.route_hooks = _load_slack_hooks(self, extensions.SLACK_ROUTE)
        self.event_hooks = _load_slack_hooks(self, extensions.SLACK_EVENT)
        for hooks in self._slack_hooks():
            await hooks.start()
        self._on_message = on_message
        self._open_press_ledger()
        self._read_cut_off_presses()

        @self._app.event({"type": "message"})
        async def handle_message(event):
            logger.debug("raw slack event: %s", event)
            await self._ingest_event(event)

        # Suggestion buttons render on every reply regardless of token kind,
        # and block_actions payloads reach both installs, so their handler is
        # registered unconditionally. The slash command + skill picker are an
        # app interaction only a bot-token install receives; a user token
        # never sees them, so registering would be dead weight.
        @self._app.action(re.compile(r"^cotf-sugg:"))
        async def handle_suggestion_action(ack, body):
            await ack()
            await self._on_suggestion_action(body)

        # The gate notice's Continue button. Same reasoning as the suggestion
        # buttons above: it renders on an ephemeral message under either token
        # kind, so the handler cannot live in the bot-token-only block.
        @self._app.action(re.compile(r"^cotf-continue$"))
        async def handle_continue_action(ack, body):
            await ack()
            await self._on_continue_action(body)

        # The mention notice's button. Ephemeral too, so registered for both.
        @self._app.action(re.compile(r"^cotf-replay$"))
        async def handle_replay_action(ack, body):
            await ack()
            await self._on_replay_action(body)

        # The approval card too. A click on a user-token message reaches the
        # app over Socket Mode (measured on a live install on 2026-12-19), so
        # gating this on a bot token left user-token installs unable to grant.
        @self._app.action(re.compile(r"^cotf-(grant|deny)$"))
        async def handle_approval_action(ack, body):
            await ack()
            await self._on_approval_action(body)

        # The first-contact card for an unlisted bot. Same reasoning.
        @self._app.action(re.compile(r"^cotf-bot-(allow|ignore)$"))
        async def handle_bot_card_action(ack, body):
            await ack()
            await self._on_bot_card_action(body)

        if self._is_bot_token:
            self._register_app_interactions()
            self._warm_task = asyncio.create_task(self._warm_skills())

        self._handler = AsyncSocketModeHandler(self._app, self._app_token)
        self._handler.client.message_listeners.append(self._on_socket_message)
        from .recover import serve

        self._recovery_task = asyncio.create_task(
            serve(self, DATA_DIR / "state" / "slack-recovery")
        )
        try:
            await self._handler.start_async()
        finally:
            # The listener ended: it failed, was cancelled, or returned. The
            # daemon may not reach `stop`, so the hooks stop here too.
            await self._stop_slack_hooks()
        logger.info("Slack connected via Socket Mode (user_id=%s)", self._user_id)

    def _slack_hooks(self) -> tuple[extensions.Hooks, ...]:
        return (self.suggestion_hooks, self.route_hooks, self.event_hooks)

    async def _stop_slack_hooks(self) -> None:
        for hooks in self._slack_hooks():
            await hooks.stop()

    async def _event_hooked(
        self, stage: str, event: dict, *, bot_id: str, **facts: Any
    ) -> bool:
        """Offer one message event to `extensions.slack_event`; True if handled."""
        if self.event_hooks.empty:
            return False
        channel = str(event.get("channel") or "")
        ts = str(event.get("ts") or "")
        channel_type = facts.pop("channel_type", "") or str(
            event.get("channel_type") or ""
        )
        thread_ts = facts.pop("thread_ts", "") or ts

        def mark_processed() -> None:
            self._mark_processed(channel, ts)
            self._record_watermark(channel, ts, channel_type, thread_ts)

        return await self.event_hooks.pre_dispatch(
            extensions.SlackEvent(
                stage=stage,
                event=event,
                channel=channel,
                ts=ts,
                thread_ts=thread_ts,
                channel_type=channel_type,
                bot_id=bot_id,
                mark_processed=mark_processed,
                **facts,
            )
        )

    def _register_app_interactions(self) -> None:
        """Register the bot-token-only surface: picker, shortcut, and (when
        slack.slash_command is set) the slash command.

        The view and shortcut callback ids are app-scoped, so they can't collide
        with another install and register unconditionally. The slash command is
        workspace-global and therefore opt-in."""
        app = self._app

        command = slash_command()
        if command:

            @app.command(command)
            async def handle_command(ack, command, body, respond):
                await self._handle_slash_command(ack, command, body, respond)

        @app.view("cof_picker")
        async def handle_picker_submit(ack, body, view=None):
            if view is None:  # (ack, view) call shape: no body to verify
                body, view = None, body
            await self._handle_picker_submit(ack, view, body)

        @app.shortcut("cof_run_skill")
        async def handle_run_skill_shortcut(ack, shortcut):
            await self._handle_run_skill_shortcut(ack, shortcut)

        logger.info(
            "slack: skill picker registered (slash command: %s)",
            command or "off, use the message shortcut",
        )

    async def _warm_skills(self) -> None:
        """Populate the backend skill cache before the first picker opens.

        Slack gives an options request 3s; a cold probe spawns the CLI and can
        blow that, so the first picker would show an empty menu. Warming at
        startup makes the first real request hit the cache.
        """
        try:
            # force=True so a restart re-probes and picks up plugin changes,
            # rather than serving a stale (but within-TTL) cached list.
            names = await cached_skills(get_backend(), force=True)
            logger.info("slack: warmed %d skills for picker", len(names))
        except Exception:
            logger.exception("slack: skill warm failed")

    # --- Runtime permission approvals ---

    def _approval_target(self, chat_id: int | None) -> tuple[str, str | None] | None:
        """(channel, thread_ts) for an approval prompt, or None if nowhere to ask.

        The session's own thread, or nothing. There is deliberately no configured
        fallback channel: an approval is an interactive act, so work with no
        conversation behind it (cron, the job queue) has nobody to ask and denies
        instead. That keeps an unattended job from acquiring network access it
        was never granted, which a fallback channel would quietly allow.

        Landing in a shared channel is not a privilege leak: _on_approval_action
        re-checks the clicker against the approvers, so bystanders can read
        the prompt but cannot answer it.
        """
        if chat_id is None:
            return None
        session = self._sessions.get(chat_id)
        if session is None:
            return None
        channel, thread_ts = session
        return channel, thread_ts

    async def ask_approval(
        self, request: ApprovalRequest, chat_id: int | None = None
    ) -> bool | AutoDenied:
        """Post Block Kit approve/deny buttons and wait for a click.

        Works under either token kind: Slack delivers the click on a user-token
        message to the app as well. Under a user token the card is posted as
        that user, and `slack.approvers` still decides who may answer it.
        """
        target = self._approval_target(chat_id)
        if target is None:
            # Labelled `install`, not `bot_token`: the log filter masks any value
            # labelled `token`, and a masked bool hides why the ask was refused.
            logger.warning(
                "slack: approval denied (target=%s, install=%s)",
                target,
                "bot-token" if self._is_bot_token else "user-token",
            )
            return False
        if chat_id is not None and self._in_flight_reply_suppressed.get(chat_id):
            # A silenced sender's turn posts nothing into its room, and the card
            # is a post naming what the agent asked for. Denied rather than
            # sent to the owner's DM: a deny grants nothing and posts nothing,
            # where a DM would let a message nobody answers put prompts in front
            # of the owner without the thread that explains them (ticket a4e0).
            logger.warning(
                "slack: approval denied for a silenced sender's turn in session %s: %s",
                chat_id,
                request.key,
            )
            return AutoDenied("silenced sender")
        if not self._approver_ids():
            # A card nobody may answer would only hang until the caller's
            # timeout. Deny now; `_approver_ids` has already logged why the
            # set is empty when that is a configuration problem (a `*`
            # allowlist with no slack.approvers, or a malformed list).
            logger.warning(
                "slack: approval denied (no approvers configured) subject=%s",
                request.subject,
            )
            return False
        channel, thread_ts = target
        nonce = uuid4().hex[:12]
        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._pending_approvals[nonce] = future
        # Recorded before the post so a click that lands the moment the card
        # appears already has a context to be compared against; the message
        # ts is filled in once Slack names it.
        self._pending_approval_context[nonce] = (channel, "", self._team_id)
        posted = await self._post_approval(channel, thread_ts, request, nonce)
        self._pending_approval_context[nonce] = (
            channel,
            str(posted.get("ts", "")),
            self._team_id,
        )
        granted = False
        try:
            granted = await future
        finally:
            # Also reached when the caller times out and cancels, so a stale
            # nonce cannot linger and be answered later. The prompt is retired in
            # here for the same reason: on the timeout path the cancellation used
            # to skip it, leaving a spent card with live-looking buttons in the
            # thread forever.
            self._pending_approvals.pop(nonce, None)
            self._pending_approval_context.pop(nonce, None)
            try:
                await self._retire_approval(channel, posted["ts"], request, granted)
            except Exception:
                # Never let a cosmetic edit change the answer, but never lose it
                # either: `_retire_approval` already logs the Slack errors it
                # expects, so anything arriving here is a surprise and the one
                # place it would be visible is this log line.
                logger.exception("slack: retiring the approval prompt failed")
        return granted

    async def _post_approval(
        self,
        channel: str,
        thread_ts: str | None,
        request: ApprovalRequest,
        nonce: str,
    ) -> AsyncSlackResponse:
        """Post the approve/deny card. Pops the nonce if the post never lands."""
        try:
            return await self._post_approval_message(channel, thread_ts, request, nonce)
        except Exception:
            # Nothing will ever answer a card that was not posted, so the entry
            # would sit in _pending_approvals for the life of the daemon.
            self._pending_approvals.pop(nonce, None)
            self._pending_approval_context.pop(nonce, None)
            raise

    async def _post_approval_message(
        self,
        channel: str,
        thread_ts: str | None,
        request: ApprovalRequest,
        nonce: str,
    ) -> AsyncSlackResponse:
        return await self._app.client.chat_postMessage(
            channel=channel,
            thread_ts=thread_ts,
            # The detail names the host the agent asked for, so an unfurl would
            # have Slack fetch the very destination being gated, before any
            # decision is made. It also pushes the buttons off the first screen
            # on mobile, which is where these get answered.
            unfurl_links=False,
            unfurl_media=False,
            text=f"Permission request: {_masked_text(request.subject)}",
            blocks=[
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": _approval_headline(request)},
                },
                {
                    # plain_text, so Slack parses no mrkdwn in it. Parts of a
                    # detail are agent-reachable -- a broker route-scope request
                    # carries the path tail the agent asked for -- and mrkdwn here
                    # would let the agent style the operator's own prompt, hiding
                    # the real subject behind formatting or a fake verdict line.
                    "type": "section",
                    "text": {
                        "type": "plain_text",
                        "text": _fit_block(_masked_text(request.detail)),
                    },
                },
                {
                    "type": "context",
                    "elements": [{"type": "mrkdwn", "text": _approval_footer(request)}],
                },
                {
                    "type": "actions",
                    "elements": [
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": "Approve"},
                            "style": "primary",
                            "action_id": "cotf-grant",
                            "value": nonce,
                        },
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": "Deny"},
                            "style": "danger",
                            "action_id": "cotf-deny",
                            "value": nonce,
                        },
                    ],
                },
            ],
        )

    async def _retire_approval(
        self, channel: str, ts: str, request: ApprovalRequest, granted: bool
    ) -> None:
        """Collapse the prompt to a one-line record of the decision.

        Editing rather than deleting keeps the decision visible in the thread
        where it was made. A `context` block rather than a `section` is what
        stops it reading as a second reply: Slack renders context in small grey
        text, so a spent card sits next to the answer as a status line instead of
        competing with it. The buttons go, so the prompt cannot be reused.
        """
        verdict = "approved" if granted else "denied"
        # The scope, not the subject. A subject is the grant key, scoped to the
        # program, so this line used to read "Permission approved: bash:chmod" -- a
        # record of a decision that does not say what was decided. The scope carries
        # the arguments.
        decided = _decided_text(request)
        try:
            await self._app.client.chat_update(
                channel=channel,
                ts=ts,
                text=f"Permission {verdict}: {decided}",
                blocks=[
                    {
                        "type": "context",
                        "elements": [
                            {
                                "type": "mrkdwn",
                                "text": (
                                    f"Permission *{verdict}*: `{_literal(decided)}`"
                                ),
                            }
                        ],
                    }
                ],
            )
        except SlackApiError as exc:
            logger.warning("slack: could not retire approval prompt: %s", exc)

    async def _on_approval_action(self, body: dict) -> None:
        """Resolve a pending approval from a button click."""
        actions = body.get("actions") or []
        if not actions:
            return
        if not self._team_ok(body, require=True):
            return
        sender_id = (body.get("user") or {}).get("id", "")
        # Only an approver may widen policy. Trigger rights are not approval
        # rights: under a `*` allowlist every bystander who can see the
        # message may ask the agent for work, and none of them may grant it
        # a host unless slack.approvers names them.
        # The owner list is asked here as well as inside `_is_approver`, so a
        # later change to the approver rules cannot open this gate by itself.
        if not self._is_approver(sender_id) or (
            self._owner_list_in_force and not self._is_owner(sender_id)
        ):
            logger.warning(
                "slack: ignoring approval click from %s (not an approver)",
                sender_id,
            )
            return
        if self._is_silent(sender_id):
            logger.info("slack: dropping approval click from silent %s", sender_id)
            return
        action = actions[0]
        nonce = action.get("value", "")
        future = self._pending_approvals.get(nonce)
        if future is None or future.done():
            logger.info("slack: approval click for unknown or settled nonce %s", nonce)
            return
        # The click must come from the card that asked: same channel, same
        # message, same team as recorded when the card was posted. A field
        # the payload carries must match; the nonce plus the approver check
        # remain the primary gate for a payload that carries none of them.
        context = self._pending_approval_context.get(nonce)
        if context is not None:
            want_channel, want_ts, want_team = context
            got_channel = (body.get("channel") or {}).get("id", "")
            got_ts = (body.get("message") or {}).get("ts", "")
            if (got_channel and got_channel != want_channel) or (
                want_ts and got_ts and got_ts != want_ts
            ):
                logger.warning(
                    "slack: ignoring approval click from %s/%s for a card "
                    "posted to %s/%s",
                    got_channel,
                    got_ts,
                    want_channel,
                    want_ts,
                )
                return
            if want_team and _payload_team_ids(body) not in (set(), {want_team}):
                logger.warning(
                    "slack: ignoring approval click for team(s) %s, card "
                    "was posted for %s",
                    sorted(_payload_team_ids(body)),
                    want_team,
                )
                return
        future.set_result(action.get("action_id") == "cotf-grant")

    def _unlisted_bots_mode(self) -> str:
        """`slack.unlisted_bots`: ask (default), allow or drop.

        An unknown value asks, with one warning: a typo must not admit bots.
        """
        raw = str(settings.get("SLACK_UNLISTED_BOTS", "") or "").strip().lower()
        if raw in _UNLISTED_BOT_MODES:
            return raw
        if raw and raw not in self._warned_unlisted_modes:
            self._warned_unlisted_modes.add(raw)
            logger.warning(
                "slack: slack.unlisted_bots=%r is not ask, allow or drop; using ask",
                raw,
            )
        return "ask"

    async def _refuse_unlisted_bot(
        self, event: dict, subtype: object, bot_id: str, user_id: str
    ) -> bool:
        """Whether an unlisted bot's post is refused. False admits it.

        Only a post that tags us can get in, and `slack.unlisted_bots` decides
        how: `allow` admits it with the mention-only policy, `ask` drops it and
        offers an approver a card, `drop` only drops it. A tagged drop goes to
        INFO so someone can trace "it never answered"; the rest of bot traffic
        is routine and stays at DEBUG.
        """
        tags_us = f"<@{self._user_id}>" in str(event.get("text") or "")
        mode = self._unlisted_bots_mode()
        blocked = bool({bot_id, user_id} & self._blocked_senders)
        # An approver's Ignore is a decision about this bot; allow mode
        # is a default for bots nobody has decided about. The default
        # must not resurrect a bot a person already refused.
        ignored = self._bot_approvals.decision(bot_id) == bot_approvals.IGNORE
        if tags_us and mode == "allow" and not blocked and not ignored:
            logger.info(
                "slack: admitted unlisted bot %s (slack.unlisted_bots: allow)", bot_id
            )
            return False
        self._skip(tags_us, "untrusted %s bot_id=%s", subtype, bot_id)
        if tags_us and mode == "ask":
            await self._offer_bot_card(event, bot_id, user_id)
        return True

    def _prune_bot_cards(self) -> None:
        """Expire open cards past their TTL, freeing their bots' slots."""
        now = time.monotonic()
        expired = [
            nonce
            for nonce, card in self._bot_cards.items()
            if now - card.created_at > BOT_CARD_TTL_SECONDS
        ]
        for nonce in expired:
            card = self._bot_cards.pop(nonce)
            if self._bot_card_by_bot.get(card.bot_id) == nonce:
                self._bot_card_by_bot.pop(card.bot_id, None)
            logger.info(
                "slack: first-contact card for bot %s expired unanswered",
                card.bot_id,
            )
        if len(self._bot_cards) < BOT_CARD_CAP:
            self._bot_card_cap_warned = False

    def _bot_card_wanted(self, bot_id: str, user_id: str) -> bool:
        """Whether a tagging, unlisted bot should get a first-contact card.

        Not when one is already open for it, when an approver already
        answered, when the operator blocked or silenced it, or when the
        open-card cap is already reached.
        """
        self._prune_bot_cards()
        if not bot_id or bot_id in self._bot_card_by_bot:
            return False
        if len(self._bot_cards) >= BOT_CARD_CAP:
            if not self._bot_card_cap_warned:
                self._bot_card_cap_warned = True
                logger.warning(
                    "slack: %d first-contact cards already open; not "
                    "offering another for bot %s until one is answered "
                    "or expires",
                    len(self._bot_cards),
                    bot_id,
                )
            return False
        if {bot_id, user_id} & self._blocked_senders:
            return False
        if self._is_silent(user_id or bot_id, bot_id):
            return False
        return self._bot_approvals.decision(bot_id) is None

    async def _offer_bot_card(self, event: dict, bot_id: str, user_id: str) -> None:
        """Ask an approver, once per bot, whether it may reach the agent.

        The post itself stays dropped. A card nobody may answer would only
        sit in the channel, so no approvers means no card.
        """
        if not self._bot_card_wanted(bot_id, user_id):
            return
        alert = str(settings.get("SLACK_ALERT_TARGET", "") or "").strip()
        if not alert:
            return
        if not self._approver_ids():
            logger.warning(
                "slack: no approvers configured, so no card for bot %s", bot_id
            )
            return
        profile = event.get("bot_profile")
        profile = profile if isinstance(profile, dict) else {}
        card = bot_approvals.BotCard(
            bot_id=bot_id,
            app_id=_masked_text(str(profile.get("app_id") or ""))[:40],
            name=_masked_text(str(profile.get("name") or event.get("username") or ""))[
                :80
            ],
            channel=str(event.get("channel") or ""),
            event=dict(event),
        )
        nonce = uuid4().hex[:12]
        # Recorded before the post, so a click that lands the moment the card
        # appears is already known; the card's ts is filled in after.
        self._bot_card_by_bot[bot_id] = nonce
        self._bot_cards[nonce] = card
        try:
            posted = await self._post_bot_card(alert, card, nonce)
        except Exception as exc:
            self._bot_card_by_bot.pop(bot_id, None)
            self._bot_cards.pop(nonce, None)
            logger.warning("slack: could not post the card for bot %s: %s", bot_id, exc)
            return
        card.card_channel = str(posted.get("channel") or alert)
        card.card_ts = str(posted.get("ts") or "")
        logger.info(
            "slack: posted a first-contact card for bot %s to %s",
            bot_id,
            card.card_channel,
        )

    async def _post_bot_card(
        self, alert: str, card: bot_approvals.BotCard, nonce: str
    ) -> AsyncSlackResponse:
        permalink = ""
        try:
            result = await self._app.client.chat_getPermalink(
                channel=card.channel, message_ts=str(card.event.get("ts") or "")
            )
            permalink = str(result.get("permalink") or "")
        except SlackApiError as exc:
            logger.info("slack: no permalink for bot %s's post: %s", card.bot_id, exc)
        text = _masked_text(str(card.event.get("text") or ""))
        excerpt = text[: bot_approvals.EXCERPT_CHARS]
        if len(text) > len(excerpt):
            excerpt += " [...]"
        return await self._app.client.chat_postMessage(
            channel=alert,
            text=bot_approvals.card_headline(card),
            blocks=bot_approvals.card_blocks(
                card,
                excerpt,
                permalink,
                nonce,
                scope=self._bot_policy_summary(card.bot_id),
            ),
            unfurl_links=False,
            unfurl_media=False,
        )

    def _bot_card_click(self, body: dict) -> tuple[str, str, str] | None:
        """(nonce, decision, approver) for a click that may decide, else None.

        The same gates as a permission card: our team, an approver who is not
        silenced, and the click must come from the very card that asked.
        """
        actions = body.get("actions") or []
        if not actions or not self._team_ok(body, require=True):
            return None
        approver = str((body.get("user") or {}).get("id", ""))
        if not self._is_approver(approver):
            logger.warning(
                "slack: ignoring bot card click from %s (not an approver)", approver
            )
            return None
        if self._is_silent(approver):
            logger.info("slack: dropping bot card click from silent %s", approver)
            return None
        self._prune_bot_cards()
        nonce = str(actions[0].get("value", ""))
        card = self._bot_cards.get(nonce)
        if card is None:
            logger.info("slack: bot card click for unknown or settled nonce %s", nonce)
            return None
        got_channel = str((body.get("channel") or {}).get("id", ""))
        got_ts = str((body.get("message") or {}).get("ts", ""))
        if got_channel != card.card_channel or got_ts != card.card_ts:
            logger.warning(
                "slack: ignoring bot card click from %s/%s for a card posted to %s/%s",
                got_channel,
                got_ts,
                card.card_channel,
                card.card_ts,
            )
            return None
        allow = actions[0].get("action_id") == bot_approvals.ALLOW_ACTION_ID
        return nonce, bot_approvals.ALLOW if allow else bot_approvals.IGNORE, approver

    async def _on_bot_card_action(self, body: dict) -> None:
        """Record an approver's answer about a bot, then act on it once."""
        click = self._bot_card_click(body)
        if click is None:
            return
        nonce, decision, approver = click
        card = self._bot_cards[nonce]
        # Record first, retire after: popping first meant a failed
        # record (disk full, permissions) lost the approver's decision
        # with the card already gone, and the bot asked again -- or,
        # worse, the click looked answered. On failure the card stays
        # open so the same click can be retried.
        try:
            self._bot_approvals.record(card, decision, approver)
        except Exception as exc:
            logger.error(
                "slack: could not record the decision for bot %s (%s); "
                "the card stays open",
                card.bot_id,
                exc,
            )
            return
        self._bot_cards.pop(nonce, None)
        self._bot_card_by_bot.pop(card.bot_id, None)
        logger.info(
            "slack: bot %s %s by %s from its first-contact card",
            card.bot_id,
            "allowed" if decision == bot_approvals.ALLOW else "ignored",
            approver,
        )
        decided = bot_approvals.decided_text(card, decision, approver)
        try:
            await self._app.client.chat_update(
                channel=card.card_channel,
                ts=card.card_ts,
                text=decided,
                blocks=[
                    {
                        "type": "context",
                        "elements": [{"type": "mrkdwn", "text": decided}],
                    }
                ],
            )
        except SlackApiError as exc:
            logger.warning("slack: could not retire the bot card: %s", exc)
        if decision == bot_approvals.ALLOW:
            await self._replay_bot_trigger(card)

    async def _replay_bot_trigger(self, card: bot_approvals.BotCard) -> None:
        """Answer the post that raised the card, once, while it is fresh."""
        channel = card.channel
        ts = str(card.event.get("ts") or "")
        if not bot_approvals.replay_is_fresh(card.event):
            logger.info("slack: bot %s's post is too old to answer now", card.bot_id)
            return
        if self._is_processed(channel, ts):
            return
        await self._ingest_event(dict(card.event), replayed=True)

    async def _on_suggestion_action(self, body: dict) -> None:
        """Send a suggestion label from a button tap as the next message.

        Same dispatch gate as a typed message: the clicker must be an allowed
        sender, because the button lands in a thread anyone in the channel can
        see.
        """
        actions = body.get("actions") or []
        if not actions:
            return
        if not self._team_ok(body, require=True):
            return
        sender_id = (body.get("user") or {}).get("id", "")
        if not self._is_allowed(sender_id):
            logger.warning("slack: ignoring suggestion click from %s", sender_id)
            return
        # Dropped before the menu is retired: that edit is visible in the thread,
        # and a silent sender's tap must leave no trace there.
        if self._is_silent(sender_id):
            logger.info("slack: dropping suggestion click from silent %s", sender_id)
            return
        if self._on_message is None:
            logger.warning("slack: suggestion click with no message handler wired")
            return
        chat_id = self._session_id_for(body)
        channel = (body.get("channel") or {}).get("id", "")
        # Slack gives a clicked button no selected state, so the pressed menu
        # is retired on any tap: its actions block collapses to a status line,
        # so nothing on it can be clicked twice, and the ✓ names the pick and
        # who made it for anyone scrolling back. The retire can fail (a
        # transient API error, a dropped scope), so the spent set and the press
        # ledger below are what actually enforce one press, one message.
        message = body.get("message") or {}
        ts = message.get("ts", "")
        action = actions[0]
        block_id = action.get("block_id", "")
        action_ts = action.get("action_ts", "")
        response_url = body.get("response_url", "")
        # The label is resolved server-side. A menu this process rendered
        # was stored under (channel, ts, block_id) when it was posted, and
        # the tap's index picks from that list -- the payload's copy of the
        # label is never trusted, so a menu somebody else posted carrying
        # our action ids cannot put arbitrary words in an allowed sender's
        # mouth. A scoped menu (`cotf-menu-...`) with no store entry -- a
        # restart, an eviction -- fails closed for the same reason. Only an
        # unscoped legacy menu whose author is us (or unrecorded, in old
        # payloads) falls back to the payload label.
        payload_label = (action.get("text") or {}).get("text", "")
        stored = self._suggestion_labels.get((channel, ts, block_id))
        if stored is None and block_id:
            stored = self._suggestion_labels.get((channel, ts, ""))
        label = ""
        if stored is not None:
            index = self._suggestion_index(str(action.get("action_id", "")))
            if 0 <= index < len(stored):
                label = stored[index]
                if payload_label and payload_label != label:
                    logger.warning(
                        "slack: suggestion payload label %r does not match "
                        "the stored label %r; using the stored one",
                        payload_label,
                        label,
                    )
            else:
                logger.info(
                    "slack: suggestion click index %s outside the stored "
                    "menu, dropping",
                    index,
                )
                return
        elif block_id.startswith("cotf-menu-"):
            logger.info(
                "slack: suggestion click on an unknown scoped menu %s, dropping",
                block_id,
            )
            return
        else:
            author = message.get("user", "")
            author_bot = message.get("bot_id", "")
            author_app = message.get("app_id", "")
            ours = (
                (author and author == self._user_id)
                or (author_bot and author_bot == self._own_bot_id)
                or (author_app and author_app == self._app_id)
            )
            if (author or author_bot or author_app) and not ours:
                logger.warning(
                    "slack: ignoring suggestion click on a menu authored "
                    "by %s/%s, not this app",
                    author,
                    author_bot,
                )
                return
            label = payload_label
        if not label:
            logger.info("slack: suggestion click without a label, dropping")
            return
        # A tap is a turn: it pays the thread's reply soft limit and the
        # per-sender quota, through the same gate slash/picker use. Refused
        # before the menu is spent, so the presser can resume the thread
        # and tap again.
        refusal = self._admit_button_turn(chat_id, sender_id)
        if refusal is not None:
            logger.info(
                "slack: suggestion click from %s refused: %s", sender_id, refusal
            )
            await self._respond_ephemeral(
                response_url,
                "This thread is at its reply limit. "
                f"Reply `{CONTINUE_COMMAND}` to keep going."
                if refusal == "thread reply limit reached"
                else "Too many turns in a short window; try again shortly.",
            )
            return

        def drop(reason: str) -> None:
            logger.warning(
                button_presses.drop_line(
                    reason,
                    channel=channel,
                    message_ts=ts,
                    block_id=block_id,
                    action_ts=action_ts,
                    user=sender_id,
                )
            )

        # The key is checked and marked before the first `await`, so two
        # presses delivered together cannot both pass: the second finds the
        # first's mark even when the first is suspended later (registering an
        # unknown thread, below). From the ledger append to the dispatch nothing
        # awaits.
        key = (channel, ts, block_id)
        if channel and ts:
            if key in self._spent_menus or self._press_seen(key):
                drop("duplicate")
                await self._respond_ephemeral(
                    response_url, PRESS_NOT_COUNTED["duplicate"]
                )
                return
            self._spent_menus[key] = None
            if len(self._spent_menus) > SUGGESTION_SPENT_CAP:
                self._spent_menus.pop(next(iter(self._spent_menus)))
        thread_ts = message.get("thread_ts")
        display = (body.get("user") or {}).get("name", "")
        menu = f" [menu-ts: {ts}]" if ts else ""
        # The operator's deny rule, checked here because this is the one point
        # every `cotf-sugg:` button reaches, whoever drew it. A refused tap
        # returns before any turn bookkeeping, so it costs no budget and pairs
        # with no reaction; the menu is still spent, so it cannot be re-tapped.
        refusal = suggestion_deny.tap_refusal(label)
        if refusal is not None:
            await self._retire_suggestion_menu(
                body, label, mark="⊘", block_id=block_id, display=display
            )
            # Never ` (button)`: a refused tap must not read as one that ran.
            logger.info(
                "slack %s/%s: %s%s %s (button refused)",
                channel,
                thread_ts or ts,
                sender_marker(sender_id, display),
                menu,
                label,
            )
            logger.warning(
                "%s: tap refused in %s/%s (%s)",
                suggestion_deny.TAG,
                channel,
                thread_ts or ts,
                refusal,
            )
            await self._post_notice(
                channel, thread_ts or ts or None, suggestion_deny.REFUSAL_TEXT
            )
            return
        # A tap can arrive after a restart or a cap eviction emptied _sessions,
        # so the thread is registered here exactly as a typed message registers
        # it: the route, or send() has nowhere to reply, and the workspace, or
        # the turn runs in `slack/<session key>` instead of the conversation's
        # directory. The tap carries who pressed it, which is all a DM needs.
        if chat_id in self._workspace_names:
            self._remember_session(chat_id, channel, thread_ts)
        else:
            await self._enter_command_session(channel, sender_id, thread_ts)
        # Deployment hooks see the press with its thread registered and before
        # the ledger records it. Closed: a refusal, or a hook that raises, sends
        # nothing; the menu stays spent, as for any press past the gate above.
        if not self.suggestion_hooks.empty and not (
            await self.suggestion_hooks.before_record(
                extensions.SuggestionPress(
                    chat_id=chat_id,
                    channel=channel,
                    message_ts=ts,
                    block_id=block_id,
                    sender_id=sender_id,
                    body=body,
                )
            )
        ):
            drop("refused-by-hook")
            return
        # From the append to the dispatch nothing awaits, so a stop or a crash
        # cannot leave a recorded press that never reached the agent; the
        # retire, the one slow Slack call, goes last. A press handed to the
        # thread's holder does await, and `PressDeliveries` covers that gap.
        row = {
            "v": button_presses.LEDGER_VERSION,
            "press_id": uuid4().hex,
            "action_ts": action_ts,
            "recorded_at": datetime.now(UTC).isoformat(),
            "team_id": (body.get("team") or {}).get("id", ""),
            "api_app_id": body.get("api_app_id", ""),
            "user_id": sender_id,
            "display": display,
            "channel": channel,
            "message_ts": ts,
            "thread_ts": thread_ts or ts,
            "message_user": message.get("user", ""),
            "message_bot_id": message.get("bot_id", ""),
            "block_id": block_id,
            "action_id": action.get("action_id", ""),
            "value": action.get("value", ""),
            "label": label,
        }
        recorded = self._record_press(row)
        if not recorded:
            drop("ledger-write-failed")
        # THE INBOUND LOG LINE, in the same shape and at the same moment a typed
        # message writes one: at dispatch, so a tap the gate above dropped leaves
        # no line, exactly as a dropped message leaves none.
        #
        # `(button)` is load-bearing rather than decoration: a tap has no Slack
        # message behind it, so a line that looked exactly like a typed one would
        # send the next reader to a permalink that does not exist. It goes last
        # because the typed path already puts its own suffix there. The prefix
        # names the thread, as a typed line does; `menu-ts` names the menu the
        # tap answered, and is left out when the payload carries no message.
        logger.info(
            "slack %s/%s: %s%s %s (button)",
            channel,
            thread_ts or ts,
            sender_marker(sender_id, display),
            menu,
            label,
        )
        # Provenance rides in the turn's source-event block, not in the text: the
        # dispatched text stays exactly what a tap has always sent, and the block
        # says this turn was a tap on the menu at `ts`, not a message.
        source_event = SourceEvent(
            platform="slack",
            channel_id=channel,
            ts=ts,
            thread_ts=thread_ts or ts,
            text=label,
            user=sender_id,
            via="button",
        )

        async def retire() -> None:
            if not await self._retire_suggestion_menu(
                body,
                label,
                mark="✓" if recorded else "⚠",
                note="" if recorded else "not recorded",
                block_id=block_id,
                display=display,
            ):
                drop("retire-failed")

        if recorded:
            marked = self._start_press_delivery(source_event, key, display, retire)
            if marked is not None:
                await marked
                return
        await self._run_press_turn(
            chat_id, source_event, display, row if recorded else None
        )
        if not recorded:
            await self._respond_ephemeral(
                response_url, PRESS_NOT_COUNTED["ledger-write-failed"]
            )
        await retire()

    async def _run_press_turn(
        self, chat_id: int, source: SourceEvent, display: str, row: dict | None
    ) -> None:
        """Dispatch one press as a turn. Nothing awaits before the dispatch.

        `row` is its press ledger line, or None when it has none."""
        key = (source.channel_id, source.ts)
        # Mirror the typed-message bookkeeping: one (channel, ts) and one
        # suppressed flag per dispatched turn, so notify_start pairs this
        # turn's reactions with its own message instead of the next one's.
        self._pending_msg.setdefault(chat_id, deque()).append(key)
        self._pending_reply_suppressed.setdefault(chat_id, deque()).append(False)
        self._tap_turns[key] += 1
        # Same sender marker a typed message carries, so the agent sees who
        # pressed the button. A tap is a turn like any other, so it pays the
        # thread's budget the same way, and is charged at the same point: a tap
        # queued behind a running turn must be counted before the next gate check.
        self._charge_turn(chat_id, source.user)
        await self._on_message(
            chat_id,
            f"{sender_marker(source.user, display)} {source.text}",
            source_event=source,
            message=_message_ref(*key),
            # Only a recorded press is vouched for: the ledger line is what lets
            # anyone check later who approved what.
            press=_button_press(row),
        )

    @property
    def _press_deliveries(self) -> button_presses.PressDeliveries:
        return button_presses.PressDeliveries(
            DATA_DIR / "state" / button_presses.DELIVERIES_NAME
        )

    def _start_press_delivery(
        self,
        source: SourceEvent,
        key: button_presses.Key,
        display: str,
        retire: Callable[[], Awaitable[None]],
    ) -> asyncio.Task | None:
        """Hand a recorded press to the holder of its thread, as a typed reply is.

        None when it is not one to hand over, and the caller runs the turn. Else
        the delivery is in flight, and the task returned is the ✓ on the menu.
        """
        if not thread_delivery.presses_on():
            return None
        command = self._holder_command(
            source, channel_type="im" if source.channel_id.startswith("D") else ""
        )
        # Not without its record: a stop during the run would lose the press.
        if command is None or not self._press_deliveries.note(
            button_presses.PressDeliveries.STARTED, key, source.thread_ts
        ):
            return None
        source = replace(source, press="button-pressed:" + ":".join(key))
        marked = asyncio.create_task(retire())

        def delivered() -> None:
            self._press_deliveries.note(
                button_presses.PressDeliveries.DELIVERED, key, source.thread_ts
            )

        async def turn(_outcome: str) -> bool:
            await self._relay_press(source, key, display)
            return True

        async def deliver() -> None:
            await asyncio.wait({marked}, timeout=thread_delivery.MARK_WAIT_S)
            await self._deliver_to_thread_holder(command, source, delivered, turn)

        self._track_delivery(key, deliver())
        return marked

    async def _relay_press(
        self, source: SourceEvent, key: button_presses.Key, display: str
    ) -> None:
        """The turn of a press that was offered to the holder and not taken."""
        chat_id = await self._enter_command_session(
            source.channel_id, source.user, source.thread_ts
        )
        # Before the dispatch, with no await between: a turn that began is
        # never started again by the next process.
        self._press_deliveries.note(
            button_presses.PressDeliveries.TURN, key, source.thread_ts
        )
        await self._run_press_turn(
            chat_id, source, display, self._press_ledger.row(key)
        )

    def _read_cut_off_presses(self) -> None:
        """Find the presses the last process was handing over when it stopped.

        Read before this process takes a press, so none of its own is among them.
        Whatever is wrong with the record, the bridge still starts.
        """
        try:
            self._cut_off_presses = self._press_deliveries.unfinished()
        except Exception:
            logger.exception("slack: could not read the presses a stop cut off")

    def _start_press_pickup(self) -> None:
        """Run what `_read_cut_off_presses` found, once, now that Slack answers."""
        left, self._cut_off_presses = self._cut_off_presses, []
        if left:
            self._press_pickup = asyncio.create_task(self._pick_up_presses(left))
            self._press_pickup.add_done_callback(direct_forward.log_task_failure)

    async def _pick_up_presses(self, left: list[dict]) -> None:
        """Run each young press as a turn, once; ask again for the others."""
        asks = []
        for entry in left:
            channel, ts = entry["channel"], entry["message_ts"]
            key = (channel, ts, entry["block_id"])
            thread_ts = entry["thread_ts"]
            try:
                row = self._press_ledger.row(key)
                # The lists may have changed since the press, so the owner check
                # (which reads the blocklist too) is made again.
                runs = (
                    row is not None
                    and time.time() - entry["at"] < PRESS_PICKUP_S
                    and self._is_owner(row["user_id"])
                )
                logger.info(
                    "slack %s/%s: press on %s was cut off by a stop: %s",
                    channel,
                    thread_ts,
                    ts,
                    "starting its turn" if runs else "asking again",
                )
                if row is None or not runs:
                    asks.append(self._ask_again(key, thread_ts, row))
                    continue
                if channel.startswith("D"):
                    # Only DM presses are recorded. Without this a failed lookup
                    # would put the turn in another workspace than the DM's.
                    self._channel_types[channel] = "im"
                source = SourceEvent(
                    platform="slack",
                    channel_id=channel,
                    ts=ts,
                    thread_ts=thread_ts,
                    text=row["label"],
                    user=row["user_id"],
                    via="button",
                    press="button-pressed:" + ":".join(key),
                )
                await self._relay_press(source, key, row["display"])
            except Exception:  # the others still get theirs
                logger.exception("slack: the turn of a cut-off press did not start")
                await self._unreact(channel, ts, RUNNING_EMOJI)
        # Last and side by side, so the pauses of one hold up no other press.
        await asyncio.gather(*asks)

    async def _ask_again(
        self, key: button_presses.Key, thread_ts: str, row: dict | None
    ) -> None:
        """Ask the thread for the answer of a press that may be lost."""
        text = PRESS_LOST_TEXT.format(button=_button_name(row))
        for pause in (0, *PRESS_ASK_PAUSES_S):
            await asyncio.sleep(pause)
            if await self._post_notice(key[0], thread_ts, text):
                self._press_deliveries.note(
                    button_presses.PressDeliveries.ASKED, key, thread_ts
                )
                break
        # Never posted: it stays recorded, and the next start asks.
        await self._unreact(key[0], key[1], RUNNING_EMOJI)

    def _routing_channel_ok(self, body: dict, channel: str) -> bool:
        """Whether a button's routing channel is the channel it was pressed in.

        The routing rides in the button `value`, which is payload-supplied:
        without this, a card pressed in one channel could resume (and
        replay the backlog of) a thread in another. A payload that names no
        channel cannot be checked and is refused -- Slack always stamps the
        channel on a block_actions payload.
        """
        pressed_in = (body.get("channel") or {}).get("id", "")
        if pressed_in != channel:
            logger.warning(
                "slack: ignoring button routing to %s pressed in %s",
                channel,
                pressed_in or "<none>",
            )
            return False
        return True

    def _fresh_backlog(self, events: list[dict]) -> list[dict]:
        """Backlog events young enough to replay, oldest first.

        Age is measured from when the event was held, not its Slack ts: the
        hold is what this process can vouch for, and a message held past
        `BACKLOG_MAX_AGE_SECONDS` is a stale instruction by the time a
        press arrives. Events with no hold record (held before this
        process, or seeded directly) are kept -- the backlog itself is
        in-memory, so an unrecorded entry was not held across a restart.
        """
        now = time.monotonic()
        fresh: list[dict] = []
        for event in events:
            key = (str(event.get("channel", "")), str(event.get("ts", "")))
            held_at = self._backlog_held_at.pop(key, None)
            if held_at is not None and now - held_at > BACKLOG_MAX_AGE_SECONDS:
                logger.info(
                    "slack: dropping stale backlog message %s/%s held for %.0fs",
                    key[0],
                    key[1],
                    now - held_at,
                )
                continue
            fresh.append(event)
        return fresh

    async def _on_continue_action(self, body: dict) -> None:
        """Resume a gated thread from the gate notice's Continue button, and run
        every message the gate dropped.

        `_gated_msgs` holds the thread's backlog and is popped here, so a tap that
        follows a typed `$continue` finds nothing to replay: that is what stops the
        same message from being run twice. The card is the thread's, not the
        sender's, so any allowed person who presses it drains the whole backlog.

        Same dispatch gate as a typed message: the notice reaches one person, but
        the payload is client-supplied, so an allowed sender is checked here
        rather than assumed from who the card was addressed to.
        """
        actions = body.get("actions") or []
        if not actions:
            return
        if not self._team_ok(body, require=True):
            return
        sender_id = (body.get("user") or {}).get("id", "")
        if not self._is_allowed(sender_id):
            logger.warning("slack: ignoring continue click from %s", sender_id)
            return
        if self._is_silent(sender_id):
            logger.info("slack: dropping continue click from silent %s", sender_id)
            return
        routing = _parse_continue_value(actions[0].get("value", ""))
        if routing is None:
            logger.info("slack: continue click with unusable routing, dropping")
            return
        channel, thread_ts = routing
        if not self._routing_channel_ok(body, channel):
            return
        session_id = _session_key(channel, thread_ts)
        self._reply_counts[session_id] = 0
        gated = self._cancel_gate_notice(session_id)
        await self._clear_gate_lock(gated)
        logger.info(
            "slack %s/%s: reply count reset via continue button", channel, thread_ts
        )
        if gated:
            await self._replay_gated(channel, gated)
        # Last, and never fatal: the thread is resumed by this point, and a card
        # that will not go away must not take that back.
        await self._delete_ephemeral(body.get("response_url", ""))

    async def _on_replay_action(self, body: dict) -> None:
        """Run the untagged messages from the mention notice's button, as if each
        had tagged the bot.

        The backlog is the tapper's own, keyed by who pressed rather than by a
        sender carried in the value: the card only reaches the person who forgot,
        and keying by the tapper means a forged payload can only replay the
        forger's own messages. The allowlist is still checked, because the
        payload is client-supplied.

        The backlog is popped, so a second tap is a no-op even when a replay was
        refused on the way through and so never reached the tag that clears it.

        An event that names another channel is dropped, as in `_replay_gated`:
        the press authorized this channel only. An event with no channel field
        is this channel's own backlog and replays.
        """
        actions = body.get("actions") or []
        if not actions:
            return
        if not self._team_ok(body, require=True):
            return
        sender_id = (body.get("user") or {}).get("id", "")
        if not self._is_allowed(sender_id):
            logger.warning("slack: ignoring replay click from %s", sender_id)
            return
        if self._is_silent(sender_id):
            logger.info("slack: dropping replay click from silent %s", sender_id)
            return
        routing = _parse_continue_value(actions[0].get("value", ""))
        if routing is None:
            logger.info("slack: replay click with unusable routing, dropping")
            return
        channel, thread_ts = routing
        if not self._routing_channel_ok(body, channel):
            return
        session_id = _session_key(channel, thread_ts)
        events = self._fresh_backlog(
            self._untagged_msgs.pop((session_id, sender_id), [])
        )
        mention = f"<@{self._user_id}>"
        for event in events:
            # Before the budget reset: a foreign event must neither run nor
            # refill this thread's reply budget on its way past.
            saved_channel = str(event.get("channel") or "")
            if saved_channel and saved_channel != channel:
                logger.warning("replay: saved event channel changed, dropping")
                continue
            # The reply budget is reset for every message, not once before the
            # loop. Each replay charges a turn on its way to the agent, so a
            # backlog longer than the limit would otherwise re-gate its own
            # tail: the first message runs, the rest land in the reply gate's
            # backlog, and this card is already spent. Somebody who has been
            # typing untagged is often at the limit already, which makes that
            # the common case rather than the corner.
            #
            # `_replay_gated` resets the budget the same way. A `$continue`
            # prefix would not do: its branch also empties `_gated_msgs`, so a
            # tap on this card would silently discard the tagged messages the
            # reply card was still holding.
            self._reply_counts[session_id] = 0
            replay = dict(event)
            replay["text"] = f"{mention} {event.get('text') or ''}".strip()
            await self._ingest_event(replay, original_event=event, replayed=True)
            ts = str(event.get("ts") or "")
            logger.info(
                "replay: ran untagged message %s from %s (dispatched=%s)",
                ts,
                channel,
                self._is_processed(channel, ts),
            )
        if not events:
            logger.info(
                "slack %s/%s: replay click found no untagged messages from %s",
                channel,
                thread_ts,
                sender_id,
            )
        await self._delete_ephemeral(body.get("response_url", ""))

    async def _replay_gated(self, channel: str, events: list[dict]) -> None:
        """Run the messages the gate dropped, as if they had been sent again.

        Oldest first, so the backlog reaches the agent in the order it was typed.

        The budget is reset before every replay from a sender who is not
        silenced, not only the first, as `_on_replay_action` does: each replay
        is charged on its way to the agent, and a backlog longer than the limit
        would otherwise re-gate its own tail. A silenced sender's replay is not
        reset: it is charged, and once the count reaches the limit it is gated
        again into the fresh backlog, so one press runs at most the limit of a
        looping silenced bot's backlog, and the rest is held for the next
        Continue (ticket 1db4, Critic r2 MED-A). It used to be reset by putting
        `$continue` in front of each replay, and that prefix is not usable: an
        owner's replay then took the owner-`$continue` branch, which empties
        `_gated_msgs`, so a message gated again while the replay ran was thrown
        away (ticket 1db4, Critic r1 MED-1). For the same reason a `$continue`
        the sender typed is replayed with `continue_replay`, so it never takes
        that branch either (Critic r2 LOW-B). The caller already popped the
        backlog this replay drains, so `_gated_msgs` now holds only what was
        gated after the press, and that waits for the next Continue.

        The stored events are replayed, so the text, the files, the forwards and
        the channel type are the ones the live path saw. The replay goes back
        through `_ingest_event` rather than straight to the agent: that re-runs
        the allowlist, the mention gate, the file downloads and the forwards.

        A copy, because `_ingest_event` is handed a dict the caller still holds
        and mutating the stored one would corrupt a later replay. The copy
        carries `GATED_REPLAY_MARK`, so if it raises and lands in the
        failed-event store, its replay from there after a restart is still read
        as a held message: no `$continue` branch and no job (ticket bef4,
        1db4 Critic r2 LOW-D).

        An event that names another channel is dropped: the press that
        released this backlog authorized this channel only. An event with no
        channel field is this channel's own backlog and replays.

        One message that raises does not stop the rest. The caller popped the
        whole backlog, so an exception leaving this loop would lose every
        message after it: not sent, not held, not stored (ticket bef4, 1db4
        Critic r3 LOW-4). `_ingest_event` has already reported the one that
        raised to the orchestrator and, unless it raised after being marked
        processed, put it in the failed-event store; here it is logged and the
        loop goes on. The store replays it at every catch-up (each reconnect
        and each start) until a replay goes through. The mark exempts it from
        the store's 24-hour window, but not from its 100-event capacity, and an
        event that does not serialize to JSON is not stored (both logged).

        No age limit here, unlike the untagged backlog (`_fresh_backlog`): a
        message held at the limit waits for the press however long that takes.
        """
        for event in events:
            ts = str(event.get("ts") or "")
            saved_channel = str(event.get("channel") or "")
            if saved_channel and saved_channel != channel:
                logger.warning("continue: saved event channel changed, dropping")
                continue
            try:
                if not self._is_silent(_gated_sender(event), event.get("bot_id")):
                    thread_ts = event.get("thread_ts") or ts
                    self._reply_counts[_session_key(channel, thread_ts)] = 0
                replay = dict(event)
                replay[GATED_REPLAY_MARK] = True
            except Exception as exc:
                # Before `_ingest_event`, so nothing stored it yet.
                logger.error(
                    "continue: could not replay gated message %s from %s, "
                    "stored for a catch-up replay: %s",
                    ts,
                    channel,
                    exc,
                    exc_info=exc,
                )
                self._keep_failed_event({**event, GATED_REPLAY_MARK: True})
                continue
            try:
                await self._ingest_event(
                    replay, original_event=event, replayed=True, continue_replay=True
                )
            except Exception as exc:
                logger.error(
                    "continue: replay of gated message %s from %s raised, "
                    "stored for a catch-up replay unless already processed: %s",
                    ts,
                    channel,
                    exc,
                    exc_info=exc,
                )
                continue
            # `_ingest_event` returns nothing whether it ran the message or
            # dropped it, and every drop logs at debug. The ts is marked
            # processed on the one path that reaches the agent, so this is what
            # says which happened.
            logger.info(
                "continue: replayed gated message %s from %s (dispatched=%s)",
                ts,
                channel,
                self._is_processed(channel, ts),
            )

    async def _delete_ephemeral(self, response_url: str) -> None:
        """Take back an ephemeral card through the interaction's `response_url`.

        `delete_original` is the documented way to remove an ephemeral message,
        and it is the only handle available: the notice's `ts` is not kept, and
        an ephemeral message never enters channel history to be found again.

        Best-effort, and loud about failure. A card that outlives the thread it
        resumed is a visible bug, so the reason Slack gave has to reach the log.
        """
        if not response_url:
            logger.warning("delete_ephemeral: no response_url on the payload")
            return
        if not _is_response_url(response_url):
            # The URL is payload-supplied; POSTing to an arbitrary one is
            # SSRF. Slack issues response_urls on hooks.slack.com only.
            logger.warning(
                "delete_ephemeral: refusing non-Slack response_url %r",
                response_url,
            )
            return
        try:
            async with (
                aiohttp.ClientSession() as session,
                session.post(
                    response_url, json={"delete_original": True}, allow_redirects=False
                ) as resp,
            ):
                if resp.status >= 400:
                    logger.warning(
                        "delete_ephemeral: response_url returned %s: %s",
                        resp.status,
                        await resp.text(),
                    )
        except Exception as exc:
            logger.warning("delete_ephemeral: could not reach response_url: %s", exc)

    async def _respond_ephemeral(self, response_url: str, text: str) -> None:
        """Answer a press with one line only the presser sees.

        Through the interaction's `response_url`, under the app's own identity,
        with `replace_original` off so the message pressed stays as it is.
        Best-effort and logged on failure, like `_delete_ephemeral`.
        """
        if not response_url:
            logger.warning("respond_ephemeral: no response_url on the payload")
            return
        if not _is_response_url(response_url):
            logger.warning(
                "respond_ephemeral: refusing non-Slack response_url %r",
                response_url,
            )
            return
        payload = {
            "response_type": "ephemeral",
            "replace_original": False,
            "text": text,
        }
        try:
            async with (
                aiohttp.ClientSession() as session,
                session.post(response_url, json=payload, allow_redirects=False) as resp,
            ):
                if resp.status >= 400:
                    logger.warning(
                        "respond_ephemeral: response_url returned %s: %s",
                        resp.status,
                        await resp.text(),
                    )
        except Exception as exc:
            logger.warning("respond_ephemeral: could not reach response_url: %s", exc)

    async def _retire_suggestion_menu(
        self,
        body: dict,
        label: str,
        *,
        mark: str = "✓",
        block_id: str = "",
        display: str = "",
        note: str = "",
    ) -> bool:
        """Rewrite the clicked message, collapsing the pressed menu to a status line.

        `mark` leads the line: ✓ for a counted pick, anything else for one that
        was not (a refused tap, an unrecorded press), so a reader scrolling back
        never takes one for the other.
        Returns whether the pressed block was retired as asked: False when the
        payload was incomplete, the update failed, or no block carried
        `block_id`. In that last case nothing is retired: collapsing every menu
        would put a check on menus nobody answered.
        """
        message = body.get("message") or {}
        channel = (body.get("channel") or {}).get("id", "")
        ts = message.get("ts", "")
        blocks = message.get("blocks")
        if not (channel and ts and blocks):
            # The one path that used to drop the ✓ with no trace anywhere. The
            # tap still routes, so the only evidence a menu was never retired is
            # this line.
            logger.warning(
                "slack: cannot retire suggestion menu, incomplete payload "
                "(channel=%r ts=%r blocks=%s)",
                channel,
                ts,
                "yes" if blocks else "no",
            )
            return False
        if block_id and not any(
            b.get("type") == "actions" and b.get("block_id") == block_id for b in blocks
        ):
            logger.warning(
                "slack: cannot retire suggestion menu, no block %r on %s",
                block_id,
                ts,
            )
            return False
        try:
            await self._app.client.chat_update(
                channel=channel,
                ts=ts,
                # Slack caps chat.update's text at 4,000 UTF-8 bytes
                # (msg_too_long) even though the character count the reference
                # names still reads fine, so the stored fallback is fitted
                # before it is re-sent. Replies posted since the fit-at-post
                # change carry a text that already fits; this is the backstop
                # for older messages still sitting in history with full-length
                # text.
                text=fit_text_field(message.get("text", "")),
                blocks=_retire_suggestion_block(
                    blocks,
                    label,
                    mark=mark,
                    block_id=block_id,
                    display=display,
                    note=note,
                ),
            )
        except Exception as exc:
            # The label is routed regardless; only the mark failed, and the
            # spent set keeps a re-tap from dispatching twice.
            logger.warning("slack: could not retire suggestion menu: %s", exc)
            return False
        return True

    @staticmethod
    def _suggestion_index(action_id: str) -> int:
        """Index out of a `cotf-sugg:<i>` action id; -1 when unparseable."""
        try:
            return int(action_id.split(":", 1)[1])
        except (IndexError, ValueError):
            return -1

    def _remember_suggestion_labels(
        self, channel: str, ts: str, blocks: list[dict]
    ) -> None:
        """Store a rendered menu's labels under (channel, ts, block_id)."""
        for block in blocks:
            if block.get("type") != "actions":
                continue
            labels = [
                str((element.get("text") or {}).get("text", ""))
                for element in block.get("elements") or []
                if isinstance(element, dict)
            ]
            if not labels:
                continue
            key = (channel, ts, str(block.get("block_id", "")))
            self._suggestion_labels[key] = labels
            self._suggestion_labels.move_to_end(key)
            while len(self._suggestion_labels) > SUGGESTION_LABEL_CAP:
                self._suggestion_labels.popitem(last=False)

    def _session_id_for(self, body: dict) -> int:
        """The chat whose thread a button lives in.

        The button was rendered on a reply that `send` posted at the session's
        (channel, thread_ts), and _session_key is a pure function of that pair,
        so the id is derived from the tap itself. Deriving rather than looking up
        a live session is what makes a button outlive the process that drew it: a
        restart (or a session-cap eviction) empties _sessions, and a scan there
        would find nothing and silently drop the tap.
        """
        channel = (body.get("channel") or {}).get("id", "")
        thread = (body.get("message") or {}).get("thread_ts")
        return _session_key(channel, thread)

    def _is_allowed(self, sender_id: str) -> bool:
        """Single dispatch gate: only allowed senders reach the agent.

        Mirrors the message-path check in _ingest_event so every entry point
        enforces the same policy. The slash command, shortcut and picker ask
        _is_owner, which is this same answer unless owner_senders is set.
        This is the *trigger* gate. Approving a permission request is a
        different privilege and has its own gate, `_is_approver`: an allowlist
        of `*` means anyone may ask the agent for work, and it must not also
        mean anyone may widen what the agent is allowed to do.

        This is the *human* gate. An empty id is nobody, and a `B...` id is
        a bot: neither is admitted here, whatever the allowlist says -- in
        particular `*` admits any human, never a bot and never an absent
        sender. Bots enter only through the trusted-bot path in
        `_process_event`, keyed on `allowed_bot_ids` plus bot policy.
        """
        if not sender_id or sender_id.startswith("B"):
            return False
        if sender_id in self._blocked_senders:
            return False
        return self._allow_all_senders or sender_id in self._allowed_user_ids

    def _approver_ids(self) -> set[str]:
        """Who may answer a permission prompt.

        With `slack.owner_senders` in force the owners are, and nobody else:
        `slack.approvers` cannot add anyone, and its own default (every named
        allowed sender) does not apply. An unusable owner list approves nobody,
        as it does at every other owner gate. With no owner list, the answer is
        `_configured_approver_ids`.
        """
        if self._owner_list_in_force:
            return self._owner_sender_ids
        return self._configured_approver_ids()

    def _configured_approver_ids(self) -> set[str]:
        """The approver list itself, read live from operator config.

        `slack.approvers` in config.yaml is the explicit list, and its env
        spelling `SLACK_APPROVERS` (comma-separated) wins over the file, as
        every migrated setting's environment form does. When both are
        absent, the explicitly named allowed senders approve -- the behaviour
        installs with a named allowlist already have. The one case with no
        safe default is a `*` allowlist: "anyone may trigger" names nobody,
        so approvers must be written out, and until they are, nobody can
        approve. That is a deliberate break for `*` installs, logged as a
        warning on every approval attempt rather than silently granting the
        whole workspace the approve button.

        A present-but-malformed list (not a list, a blank or non-string entry,
        a `*`, a `B...` bot id) approves nobody, for the same reason a
        malformed bot policy drops: a spelling mistake in a restriction must
        not widen it. A bot id in the list is malformed, not merely inert --
        approving is a human act, and a `B...` entry is an operator who
        believes a bot can answer the card. An explicitly empty list is a
        deliberate "nobody approves" and is honoured without complaint.
        """
        _approvers_env = os.environ.get("SLACK_APPROVERS")
        if self._pinned_approver_ids is not None:
            raw: object = sorted(self._pinned_approver_ids)
        elif _approvers_env is not None:
            # The env spelling, read from the process environment directly:
            # settings.lookup would also flatten the file value, and a
            # malformed file value (a bare string, not a list) must keep
            # approving nobody rather than flattening into a valid list.
            # An explicitly empty variable is a deliberate "nobody", like
            # an empty list in the file.
            env_raw = _approvers_env or ""
            raw = (
                [entry.strip() for entry in env_raw.split(",")]
                if env_raw.strip()
                else []
            )
        else:
            section = settings.operator("slack")
            if "approvers" not in section:
                if self._allow_all_senders:
                    logger.warning(
                        "slack: allowed senders contain '*', so nobody may "
                        "approve permission requests until slack.approvers "
                        "names who can"
                    )
                    return set()
                approvers = {
                    sid
                    for sid in self._allowed_user_ids - {"*"}
                    if sid and not sid.startswith("B")
                }
                if self._is_bot_token:
                    # The own-id union in `_allowed_user_ids` is the bot
                    # itself under a bot token, and the bot cannot click its
                    # own card; counting it would post prompts nobody may
                    # answer instead of denying up front. Under a user token
                    # the own id is the operator, who stays an approver.
                    approvers.discard(self._user_id)
                return approvers
            raw = section.get("approvers")
        if not isinstance(raw, list) or any(
            not isinstance(entry, str)
            or not entry.strip()
            or entry.strip() == "*"
            or entry.strip().startswith("B")
            for entry in raw
        ):
            logger.error(
                "slack: invalid slack.approvers %r (expected a list of user "
                "ids, no '*', no bot ids); nobody may approve permission "
                "requests",
                raw,
            )
            return set()
        return {entry.strip() for entry in raw}

    def _is_approver(self, sender_id: str) -> bool:
        """The approval gate, separate from the trigger gate `_is_allowed`.

        An approver need not be an allowed sender -- naming someone in
        `slack.approvers` grants exactly the approve button and nothing else
        -- and an allowed sender is not automatically an approver once the
        list is written out. The blocklist still wins over both. A bot id
        never approves, even if one is written into the list.
        """
        if (
            not sender_id
            or sender_id.startswith("B")
            or sender_id in self._blocked_senders
        ):
            return False
        return sender_id in self._approver_ids()

    def _is_owner(self, sender_id: str) -> bool:
        """Gate for what can spend or widen on its own: the `$job` trigger, the
        slash command, the shortcut and picker, and approval clicks.

        With `slack.owner_senders` absent this is exactly `_is_allowed`. Otherwise
        only the ids listed there count: not a `*` on the allowlist, and not the
        token's own id, which `_allowed_user_ids` always adds. The blocklist still
        wins, as it does over every other list. A list that is present but unusable
        admits nobody, and says so on every refusal until it is fixed.
        """
        if not self._owner_list_in_force:
            return self._is_allowed(sender_id)
        owners = self._owner_sender_ids
        if not owners:
            logger.error(
                "slack: refusing %s: slack.owner_senders is present but holds no "
                "usable id, or the settings file cannot be read, so nobody is owner",
                sender_id,
            )
        return sender_id in owners and sender_id not in self._blocked_senders

    def _describe_owner_senders(self) -> str:
        """The startup log's value for the list; a broken one is an ERROR there too."""
        if not self._owner_list_in_force:
            return "<none>"
        owners = self._owner_sender_ids
        if owners:
            return ",".join(sorted(owners))
        logger.error(
            "slack: slack.owner_senders is present but holds no usable id, or the "
            "settings file cannot be read: nobody can start jobs, run the slash "
            "command or shortcut, or answer approval buttons until it is fixed"
        )
        return "<nobody: unusable>"

    async def _handle_slash_command(self, ack, command, body, respond) -> None:
        text = (command.get("text") or "").strip()
        channel = command.get("channel_id", "")
        user_id = command.get("user_id", "")
        logger.info(
            "slack: slash command text=%s channel=%s", logs.redact(text), channel
        )
        # The command payload and the envelope body both assert a team;
        # either disagreeing with the bound workspace drops the command.
        if not self._team_ok(command, require=True) or not self._team_ok(
            body or {}, require=True
        ):
            await ack()
            await respond("Not authorized.")
            return
        # Before the owner check, as for the `$job` trigger: a silenced owner
        # runs nothing (no picker, no anchor post, no turn), and a silenced
        # non-owner is not told "Not authorized." The bare ack is the receipt
        # Slack requires and shows the sender nothing (ticket a4e0, rebase
        # Critic MED-1).
        if self._is_silent(user_id):
            await ack()
            self._ignore_silenced_command(channel, None, "slash command", user_id)
            return
        if not self._is_owner(user_id):
            logger.info("slack: slash command from %s denied (not owner)", user_id)
            await ack()
            await respond("Not authorized.")
            return
        # A bare command opens the picker; anything else is forwarded verbatim as a
        # `/skill args` prompt. Turn control (stop/continue) is the $stop/$continue
        # text prefix instead, since it must work inside threads where slash
        # commands can't run.
        if not text:
            await ack()
            await self._open_skill_picker(
                (body or {}).get("trigger_id", "") or command.get("trigger_id", ""),
                channel,
                user_id,
            )
            return
        # A slash turn mints a fresh thread, so the per-thread soft limit
        # cannot bound it; the per-sender quota is its gate (shared with
        # suggestion taps and picker submits).
        refusal = self._admit_button_turn(None, user_id)
        if refusal is not None:
            logger.info("slack: slash command from %s refused: %s", user_id, refusal)
            await ack()
            await respond("Too many turns in a short window; try again shortly.")
            return
        if not self._claim_trigger(
            (body or {}).get("trigger_id", "") or command.get("trigger_id", "")
        ):
            await ack()
            return
        await ack()
        prompt = f"/{text}"
        thread_ts = await self._anchor_run(channel, None, f"Running `{prompt}`…")
        session_id = await self._enter_command_session(channel, user_id, thread_ts)
        if self._on_message:
            self._charge_turn(session_id, user_id)
            await self._on_message(session_id, prompt, unmarked=True)

    async def _handle_run_skill_shortcut(self, ack, shortcut) -> None:
        await ack()
        if not self._team_ok(shortcut, require=True):
            return
        channel = (shortcut.get("channel") or {}).get("id", "")
        user_id = (shortcut.get("user") or {}).get("id", "")
        message = shortcut.get("message") or {}
        # A message shortcut carries the message it fired on; use its thread so
        # the run continues that thread (thread_ts for a reply, else its own ts).
        thread_ts = message.get("thread_ts") or message.get("ts")
        # A silenced sender's shortcut opens no picker (ticket a4e0).
        if self._is_silent(user_id):
            self._ignore_silenced_command(
                channel, thread_ts, "run-skill shortcut", user_id
            )
            return
        if not self._is_owner(user_id):
            logger.info("slack: run-skill shortcut from %s denied (not owner)", user_id)
            return
        logger.info(
            "slack: run-skill shortcut channel=%s thread_ts=%s", channel, thread_ts
        )
        await self._open_skill_picker(
            shortcut.get("trigger_id", ""), channel, user_id, thread_ts
        )

    async def _open_skill_picker(
        self, trigger_id: str, channel: str, user_id: str, thread_ts: str | None = None
    ) -> None:
        if not trigger_id:
            return
        # Trigger ids are single-use: a redelivery must not open a second
        # modal (or, via the shortcut, re-target a thread).
        if not self._claim_trigger(trigger_id):
            return
        try:
            skills = await cached_skills(get_backend())
        except Exception:
            logger.exception("skill picker: failed to load skills")
            skills = []
        # Remember exactly what this picker offered this person, so the
        # submit can be checked against its own menu rather than trusting
        # the selected value in the payload.
        self._picker_offers[(channel, user_id, thread_ts or "")] = {
            name for name, _desc in skills
        }
        groups = _skill_option_groups(skills)
        # static_select shows the full grouped list on open (no typing). When
        # there are no skills, drop the select so the modal still renders.
        skill_block = (
            {
                "type": "input",
                "block_id": "skill",
                "label": {"type": "plain_text", "text": "Skill"},
                "element": {
                    "type": "static_select",
                    "action_id": "cof_skill",
                    "placeholder": {"type": "plain_text", "text": "pick a skill"},
                    "option_groups": groups,
                },
            }
            if groups
            else {
                "type": "section",
                "text": {"type": "mrkdwn", "text": "No skills available."},
            }
        )
        view = {
            "type": "modal",
            "callback_id": "cof_picker",
            "private_metadata": f"{channel}:{user_id}:{thread_ts or ''}",
            "title": {"type": "plain_text", "text": "Run a skill"},
            "submit": {"type": "plain_text", "text": "Run"},
            "close": {"type": "plain_text", "text": "Cancel"},
            "blocks": [
                skill_block,
                {
                    "type": "input",
                    "block_id": "args",
                    "optional": True,
                    "label": {"type": "plain_text", "text": "Arguments"},
                    "element": {"type": "plain_text_input", "action_id": "cof_args"},
                },
            ],
        }
        try:
            await self._app.client.views_open(trigger_id=trigger_id, view=view)
        except SlackApiError as exc:
            logger.error("views_open failed: %s", exc)

    async def _handle_picker_submit(self, ack, view, body=None) -> None:
        await ack()
        # The view's private_metadata names who the picker was opened for;
        # the submission body names who actually submitted. They must be
        # the same person -- metadata is routing, not identity.
        if body is not None:
            if not self._team_ok(body, require=True):
                return
            submitter = (body.get("user") or {}).get("id", "")
        else:
            submitter = ""
        values = view.get("state", {}).get("values", {})
        selected = (
            values.get("skill", {}).get("cof_skill", {}).get("selected_option") or {}
        )
        skill = selected.get("value")
        args = values.get("args", {}).get("cof_args", {}).get("value") or ""
        channel, _, rest = (view.get("private_metadata") or "").partition(":")
        user_id, _, thread_ts = rest.partition(":")
        if not skill or not channel:
            return
        if body is not None and submitter != user_id:
            logger.warning(
                "slack: picker submit by %s for a picker opened for %s, dropping",
                submitter,
                user_id,
            )
            return
        # The picker is never opened for a silenced sender, so this is a modal
        # opened before the id was silenced, or a replayed payload: it posts no
        # anchor and dispatches no turn (ticket a4e0).
        if self._is_silent(user_id):
            self._ignore_silenced_command(
                channel, thread_ts or None, "skill picker submit", user_id
            )
            return
        if not self._is_owner(user_id):
            logger.info("slack: picker submit from %s denied (not owner)", user_id)
            return
        # Skill whitelist: the value must be one this picker offered, when
        # the offer is on record, and must look like a skill name either
        # way -- it becomes the head of a `/skill args` prompt, so spaces,
        # slashes, or newlines in it would be prompt injection, not a pick.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_:\-\.]*", str(skill)):
            logger.warning("slack: picker submit with malformed skill %r", skill)
            return
        offered = self._picker_offers.pop((channel, user_id, thread_ts), None)
        if offered is not None and skill not in offered:
            logger.warning(
                "slack: picker submit skill %r was not offered to %s, dropping",
                skill,
                user_id,
            )
            return
        # Same gate as suggestion/slash: the target thread's soft limit
        # when the picker was opened from a message, the per-sender quota
        # always.
        session_id = _session_key(channel, thread_ts or None) if thread_ts else None
        refusal = self._admit_button_turn(session_id, user_id)
        if refusal is not None:
            logger.info("slack: picker submit from %s refused: %s", user_id, refusal)
            await self._post_ephemeral_notice(
                channel,
                thread_ts or None,
                user_id,
                "Too many turns in a short window; try again shortly."
                if refusal != "thread reply limit reached"
                else "This thread is at its reply limit. "
                f"Reply `{CONTINUE_COMMAND}` to keep going.",
            )
            return
        prompt = f"/{skill} {args}".strip()
        thread_ts = await self._anchor_run(
            channel, thread_ts or None, f"Running `{prompt}`…"
        )
        session_id = await self._enter_command_session(channel, user_id, thread_ts)
        if self._on_message:
            self._charge_turn(session_id, user_id)
            await self._on_message(session_id, prompt, unmarked=True)

    async def _enter_command_session(
        self, channel: str, user_id: str, thread_ts: str | None = None
    ) -> int:
        """Register the session a command/shortcut forward targets.

        A slash command carries no thread_ts (channel/DM root); a message
        shortcut does, so it continues that thread. Mirrors _ingest_event's
        session bookkeeping so send() can route the reply and the agent gets a
        workspace + context.
        """
        session_id = _session_key(channel, thread_ts)
        self._remember_session(session_id, channel, thread_ts)
        sender = await self._resolve_sender(user_id) if user_id else "unknown"
        self._sender_names[session_id] = sender
        if user_id:
            self._session_sender_ids[session_id] = user_id
            self._account_senders.setdefault(session_id, user_id)
        channel_type = await self._channel_type(channel)
        await self._resolve_session_metadata(
            session_id, sender, user_id, channel, channel_type, thread_ts or ""
        )
        return session_id

    async def _channel_type(self, channel: str) -> str:
        cached = self._channel_types.get(channel)
        if cached:
            return cached
        try:
            info = await self._app.client.conversations_info(channel=channel)
            ch = info["channel"]
        except Exception as exc:
            logger.warning("channel_type: failed for %s: %s", channel, exc)
            return ""
        if ch.get("is_im"):
            kind = "im"
        elif ch.get("is_mpim"):
            kind = "mpim"
        elif ch.get("is_group") or ch.get("is_private"):
            kind = "group"
        else:
            kind = "channel"
        self._channel_types[channel] = kind
        return kind

    async def _is_bot_conversation(self, channel: str) -> bool:
        """Whether `channel` is a DM/group-DM the bot itself is in.

        A bot-token app that also holds the user-token grant receives the
        authorizing user's *other* DMs (with third parties) too, which are not
        addressed to the bot. conversations.info on the bot token resolves the
        bot's own DMs and returns channel_not_found / not_in_channel for ones it
        isn't in. Cache definitive answers briefly; unexpected API failures fail
        closed and are not cached.
        """
        try:
            return await self._bot_conversation(channel)
        except _ConversationLookupError as exc:
            logger.warning("is_bot_conversation: %s: %s", channel, exc.__cause__)
            return False

    async def _bot_conversation(self, channel: str) -> bool:
        """`_is_bot_conversation`, but a failed lookup raises rather than
        answering False, for a caller that must tell "no" from "could not tell".
        """
        cached = self._own_dm.get(channel)
        now = time.monotonic()
        if cached is not None and cached[1] > now:
            return cached[0]
        result = False
        try:
            info = await self._app.client.conversations_info(channel=channel)
            ch = info["channel"]
            result = bool(ch.get("is_im") or ch.get("is_mpim"))
        except SlackApiError as exc:
            code = exc.response.get("error")
            if code in ("channel_not_found", "not_in_channel"):
                result = False
            else:
                raise _ConversationLookupError(f"SlackApiError:{code}") from exc
        except Exception as exc:
            raise _ConversationLookupError(type(exc).__name__) from exc
        self._own_dm[channel] = (result, now + self._own_dm_ttl)
        return result

    def _forward_app_post(self, event: dict, *, replayed: bool) -> None:
        """Start the direct forward for a post an app made under a user account.

        Only for a post that stayed on the bot path: a live person's own app
        post is taken as that person's and forwarded like a typed message.
        Someone still wrote this one to the bot, so
        the operator's command sees it, from that account. A post that names no
        user account (a plain `bot_message`) is nobody addressing the bot.
        """
        user, channel, ts = (event.get(key) for key in ("user", "channel", "ts"))
        if (
            event.get("subtype") == "bot_message"
            or not isinstance(user, str)
            or not user.startswith(("U", "W"))
            or not isinstance(channel, str)
            or not channel
            or not isinstance(ts, str)
        ):
            return
        self._start_direct_forward(
            event,
            sender_id=user,
            channel=channel,
            channel_type=event.get("channel_type")
            or self._channel_types.get(channel, ""),
            ts=ts,
            replayed=replayed,
        )

    def _start_direct_forward(
        self,
        event: dict,
        *,
        sender_id: str,
        channel: str,
        channel_type: str,
        ts: str,
        replayed: bool,
    ) -> None:
        """Hand a message addressed to the bot to `slack.direct_forward_command`.

        Runs before the sender filters and never holds up the message: the
        membership lookup and the command both run in a task. See
        `direct_forward` for what counts as addressed. Any failure here is
        logged and swallowed, so the forward can never stop a turn.
        """
        try:
            command = direct_forward.resolve_command()
            if command is None:
                return
            if (
                sender_id in (self._user_id, direct_forward.SLACKBOT_ID)
                or sender_id in self._direct_forward_skip
            ):
                return
            thread_ts = event.get("thread_ts") or ""
            in_own_thread = bool(thread_ts) and (
                event.get("parent_user_id") == self._user_id
                or thread_ts in self._our_sent_timestamps
            )
            reason = direct_forward.addressed(
                channel_type=channel_type,
                text=event.get("text", ""),
                own_id=self._user_id,
                ts=ts,
                thread_ts=thread_ts,
                in_own_thread=in_own_thread,
            )
            if reason is None:
                return
            task = asyncio.create_task(
                self._direct_forward(
                    command,
                    event,
                    reason=reason,
                    sender_id=sender_id,
                    channel=channel,
                    channel_type=channel_type,
                    replayed=replayed,
                )
            )
        except Exception:
            logger.exception("direct forward: could not start for %s/%s", channel, ts)
            return
        self._forward_tasks.add(task)
        task.add_done_callback(self._forward_tasks.discard)
        task.add_done_callback(direct_forward.log_task_failure)

    async def _direct_forward(
        self,
        command: str,
        event: dict,
        *,
        reason: str,
        sender_id: str,
        channel: str,
        channel_type: str,
        replayed: bool,
    ) -> None:
        if reason in direct_forward.DM_TYPES and self._is_bot_token:
            # A bot-token install also receives the authorizing user's own DMs
            # with other people. Only the bot's own are forwarded; when that
            # cannot be told, nothing is, and the command gets an alert instead.
            try:
                ours = await self._bot_conversation(channel)
            except _ConversationLookupError as exc:
                await direct_forward.run(
                    command, direct_forward.alert_payload(channel, exc.error_class)
                )
                return
            if not ours:
                return
        # A position for catch-up, whoever sent it. A sender the allowlist
        # skips returns before the turn path records one, so without this a
        # later outage in this conversation or thread was never read back and
        # its messages never forwarded (ticket 290f). It admits nobody: a
        # replayed message meets the sender filters again. A top-level message
        # in a room moves the room only. One in a DM or group DM also opens a
        # thread position under itself: a reply to it is invisible to the
        # history call, so without one a reply sent during a later outage was
        # never read back (290f r1). Rooms stay out to keep the store small.
        # Known gap, accepted: a reply in a room thread that holds no thread
        # position, or a first-ever mention in a room the bridge holds no
        # position for, sent while the bridge is down, is not read back.
        # Known limit: a reply in a DM or group DM thread that holds no thread
        # position, under a root older than where catch-up reads that DM from,
        # sent while the bridge is down, is not read back either; catch-up
        # reads a DM's replies only under the top-level messages it reads.
        ts = event.get("ts", "")
        thread_ts = event.get("thread_ts") or ""
        if not thread_ts and channel_type in direct_forward.DM_TYPES:
            thread_ts = ts
        self._record_watermark(channel, ts, channel_type, thread_ts)
        # A bot's own post names its own bot user. Only an app that used a
        # person's account carries words someone sent to the bot.
        if (event.get("bot_id") or event.get("bot_profile")) and (
            await self._rooms.is_bot(sender_id)
        ):
            logger.info(
                "Direct forward skipped: %s/%s is a bot's own post (%s)",
                channel,
                ts,
                sender_id,
            )
            return
        # Checked and marked with no await between, so a live copy and a
        # catch-up copy of one message cannot both pass.
        if ts:
            forward_key = f"{channel}/{ts}"
            if forward_key in self._forwarded:
                logger.info(
                    "direct forward: %s already forwarded, not again", forward_key
                )
                return
            self._forwarded.add(forward_key)
        payload = direct_forward.message_payload(
            event,
            reason=reason,
            sender_id=sender_id,
            sender_name=await self._resolve_sender(sender_id),
            channel_type=channel_type,
            replayed=replayed,
            forwards=_extract_forwards(event),
            extra=_flatten_primary_content(event),
        )
        await direct_forward.run(command, payload)

    def _start_thread_delivery(
        self, event: dict, source: SourceEvent, *, channel_type: str
    ) -> bool:
        """Hand an owner's reply in a held DM thread to the delivery command.

        True when a run for it is in flight and the caller must stop. Nothing
        waits for the command: the next message is handled while it runs. Only
        a message a person typed counts, from an id on `owner_senders`; with no
        such list nobody is the owner here.
        """
        if thread_delivery.DONE_MARK in event:
            return False
        key = (source.channel_id, source.ts)
        if key in self._deliveries:
            self._skip(True, "delivery in flight for %s/%s", *key)
            return True
        command = self._holder_command(source, channel_type=channel_type)
        if command is None:
            return False
        # Recorded before the run, not after: if the process stops during it, this
        # makes the thread one the next catch-up reads, from its last whole read.
        # Known limit: a scan that finished during the run has read past it.
        self._record_watermark(
            source.channel_id, source.ts, channel_type, source.thread_ts
        )

        async def turn(outcome: str) -> bool:
            # The same message again, down the path it took before this existed.
            await self._ingest_event({**event, thread_delivery.DONE_MARK: outcome})
            return self._is_processed(*key)

        self._track_delivery(
            key,
            self._deliver_to_thread_holder(
                command, source, lambda: self._mark_processed(*key), turn
            ),
        )
        return True

    def _holder_command(self, source: SourceEvent, *, channel_type: str) -> str | None:
        """The command for an owner's own reply or press in a held DM thread."""
        if (
            channel_type != "im"
            or source.thread_ts == source.ts
            or source.bot_id
            or source.app_id
        ):
            return None
        command = thread_delivery.command_for(source.thread_ts)
        if (
            command is None
            or not self._owner_list_in_force
            or not self._is_owner(source.user)
        ):
            return None
        return command

    def _track_delivery(
        self, key: tuple[str, ...], run: Coroutine[Any, Any, None]
    ) -> None:
        task = asyncio.create_task(run)
        self._deliveries[key] = task
        task.add_done_callback(lambda _: self._deliveries.pop(key, None))
        task.add_done_callback(direct_forward.log_task_failure)

    async def _deliver_to_thread_holder(
        self,
        command: str,
        source: SourceEvent,
        delivered: Callable[[], None],
        start_turn: Callable[[str], Awaitable[bool]],
    ) -> None:
        """Run the command; `delivered` records that it took the message, else
        `start_turn` starts the turn and says whether one began."""
        channel, thread_ts, ts = source.channel_id, source.thread_ts, source.ts
        # The eyes a turn's message wears. Beside the run, so a slow or failed
        # reaction call holds up neither the command nor what follows it.
        eyes = asyncio.create_task(self._react(channel, ts, RUNNING_EMOJI))
        outcome, receipt = await thread_delivery.run(
            command,
            channel=channel,
            thread_ts=thread_ts,
            ts=ts,
            press=source.press.removeprefix("button-pressed:"),
        )
        if outcome == thread_delivery.DELIVERED:
            delivered()
        await asyncio.wait({eyes}, timeout=thread_delivery.EYES_WAIT_S)
        eyes.cancel()
        logger.info("slack %s/%s: delivery of %s: %s", channel, thread_ts, ts, outcome)
        if outcome == thread_delivery.DELIVERED:
            if receipt:  # without one the eyes stay, for the command's side to remove
                await asyncio.gather(
                    self._unreact(channel, ts, RUNNING_EMOJI),
                    self._post_notice(channel, thread_ts, receipt),
                )
            return
        # The turn takes the eyes over and removes them; with no turn (held by the
        # reply limit, or it raised) they come off here.
        turn = False
        try:
            turn = await start_turn(outcome)
        finally:
            if not turn:
                await self._unreact(channel, ts, RUNNING_EMOJI)

    @property
    def _direct_forward_skip(self) -> set[str]:
        return self._senders(direct_forward.SKIP_SENDERS_SETTING, None)

    async def _on_socket_message(
        self, client: object, message: dict, raw: str | None
    ) -> None:
        """Start catch-up on each Socket Mode `hello`.

        `hello` is a connection frame, not an Events API event, so Bolt never
        passes it to an `app.event("hello")` handler. Catch-up was registered
        that way and never ran, on a start or a reconnect. The SDK calls every
        message listener for every frame, `hello` included.

        The SDK already runs each frame's listeners under `ensure_future`, so a
        long scan does not hold up live frames. The task is kept for `stop()`:
        a scan can be hundreds of Slack calls, and shutdown cancels it rather
        than waiting. Its failure is logged by the done callback, because a
        task's exception otherwise goes unread.

        The frame also names this app (`connection_info.app_id`). Catch-up uses
        it to skip the app's own posts.
        """
        if message.get("type") != "hello":
            return
        app_id = (message.get("connection_info") or {}).get("app_id")
        if isinstance(app_id, str) and app_id:
            # The socket must belong to the app the app-level token was
            # issued to. A mismatch means the tokens are crossed between
            # installs; fail closed (every payload drops via `_team_ok`)
            # rather than serving another app's events under this
            # install's allowlists.
            token_app_id = _app_id_from_app_token(self._app_token)
            if token_app_id and token_app_id != app_id:
                logger.error(
                    "slack: socket hello app_id %s does not match the "
                    "app token's app %s; refusing all payloads",
                    app_id,
                    token_app_id,
                )
                self._identity_mismatch = True
            self._app_id = app_id
        # Starts before the catch-up, but only starts: a reply typed after the press
        # goes by code and can still arrive first.
        if not self._identity_mismatch:
            self._start_press_pickup()
        # This hello's scan does what a pending retry would; if it too leaves
        # the DM pass unfinished, it arms the next one.
        self._cancel_catchup_retry()
        self._start_catchup(message)

    def _start_catchup(self, message: dict | None) -> None:
        """Run `_run_hello` as `_hello_task`, or, while a scan runs, have that
        task scan once more. `message` is the `hello`; None for a timed retry."""
        running = self._hello_task
        if running is not None and not running.done():
            # One scan at a time (290f r1). Two at once read the same
            # conversations from the same positions and forwarded a message
            # twice. This hello is not dropped: the running task scans once
            # more when it is done, because what was lost in the gap before
            # this hello may lie in a conversation the running scan has already
            # read. Cancelling the running scan instead would lose nothing, but
            # a scan cancelled after a message's forward started and before its
            # position moved forwards that message again.
            self._catchup_again = True
            logger.info(
                "Socket Mode: %s during a running catch-up; one more scan follows it",
                "hello" if message is not None else "retry",
            )
            return
        self._catchup_again = False
        self._hello_task = asyncio.create_task(self._run_hello(message))
        self._hello_task.add_done_callback(_log_catchup_failure)

    async def _run_hello(self, message: dict | None) -> None:
        """`_on_hello`, then one more scan for each hello that came meanwhile.

        Each scan's failure is logged where it happens and does not stop the
        next: a failed first scan still lets the follow-up run, and a hello
        that lands during a follow-up that then fails still gets its scan.

        A follow-up reads every room from no later than where the previous
        scan began (`floor`). The drop that hello reports happened after that,
        and a live message that landed before the follow-up began may have
        moved a room's position past a message sent in the drop. After a scan
        that raised, the earlier floor stays. DMs do not use it: each is read
        from its read-through, which a live message never moves.

        `message` None is a timed retry (`_catchup_retry_after`): its first
        scan is a plain `_catchup`. When the last scan leaves the DM pass
        unfinished, or raised, the next retry is armed (`_after_catchup`).
        """
        self._catchup_started = None
        finished = False
        try:
            if message is None:
                logger.info("catch-up: retrying an unfinished DM pass")
                finished = await self._catchup()
            else:
                finished = await self._on_hello(message, None)
        except Exception as exc:
            logger.error("catch-up failed: %s", exc, exc_info=exc)
        floor = self._catchup_started
        while self._catchup_again:
            self._catchup_again = False
            logger.info(
                "Socket Mode: reconnected during catch-up, running catch-up again"
            )
            try:
                finished = await self._catchup(floor=floor)
            except Exception as exc:
                logger.error("catch-up failed: %s", exc, exc_info=exc)
                finished = False
                continue
            floor = self._catchup_started
        await self._after_catchup(finished is True)

    async def _after_catchup(self, finished: bool) -> None:
        """Arm the next timed retry after a scan that left the DM pass
        unfinished, doubling the wait up to `CATCHUP_RETRY_MAX_S`; after one
        that finished, go back to the first wait.

        Catch-up otherwise runs only on a `hello`, so a DM read that failed
        was read again only at the next reconnect, and its message was lost
        when none came within the 24 h window (ticket 5c26).

        A pass unfinished for `CATCHUP_STALL_ALERT_S` alerts the operator,
        once until a pass finishes: a failure that outlasts the 24 h window
        loses what it held back, and the clamp gives no other sign. After
        stop() nothing is armed: a scan ending during stop's own awaits
        would otherwise leave a retry running past it.
        """
        if finished:
            self._catchup_retry_delay = None
            self._catchup_unfinished_since = None
            self._catchup_stall_alerted = False
            return
        if self._stopping:
            return
        now = time.time()
        if self._catchup_unfinished_since is None:
            self._catchup_unfinished_since = now
        stalled = now - self._catchup_unfinished_since
        if not self._catchup_stall_alerted and stalled >= CATCHUP_STALL_ALERT_S:
            self._catchup_stall_alerted = True
            logger.error(
                "catch-up: DM pass unfinished for %.1f h; alerting", stalled / 3600
            )
            if self._orchestrator is not None:
                await self._orchestrator.note_catchup_stalled(
                    f"Slack DM catch-up has not finished a pass for "
                    f"{stalled / 3600:.1f} h (retrying every "
                    f"{CATCHUP_RETRY_MAX_S / 60:.0f} min at most). A DM message "
                    "it has not read is lost once the failure outlasts the "
                    "24 h read window. See the bridge log for the failing read."
                )
            if self._stopping:
                return
        delay = self._catchup_retry_delay or CATCHUP_RETRY_FIRST_S
        self._catchup_retry_delay = min(delay * 2, CATCHUP_RETRY_MAX_S)
        self._cancel_catchup_retry()
        logger.info("catch-up: DM pass unfinished; retrying in %.0f s", delay)
        self._catchup_retry = asyncio.create_task(self._catchup_retry_after(delay))
        self._catchup_retry.add_done_callback(_log_catchup_failure)

    async def _catchup_retry_after(self, delay: float) -> None:
        await asyncio.sleep(delay)
        if not self._stopping:
            self._start_catchup(None)

    def _cancel_catchup_retry(self) -> None:
        retry = self._catchup_retry
        if retry is not None and not retry.done():
            retry.cancel()
        self._catchup_retry = None

    async def _on_hello(self, event, say) -> bool:
        if not self._connected_once:
            self._connected_once = True
            restored = self._restore_watermarks()
            # Always, even with nothing restored: events that failed before the
            # restart are stored apart from the watermarks, and the restart that
            # ships a handler fix is exactly when they must replay.
            logger.info(
                "Socket Mode: initial connection, running catch-up for %d recent conversation(s) and %d failed event(s)",
                restored,
                len(self._failed_events),
            )
            return await self._catchup()
        logger.info("Socket Mode: reconnected, running catch-up")
        return await self._catchup()

    async def _ingest_event(
        self,
        event: dict,
        *,
        original_event: dict | None = None,
        replayed: bool = False,
        continue_replay: bool = False,
    ) -> None:
        # Reconnects can deliver the same event while its first copy awaits Slack.
        # Keep failed and gated events eligible for a later replay.
        event_key = (event.get("channel", ""), event.get("ts", ""))
        if event_key in self._ingesting_events:
            self._skip(True, "already ingesting channel=%s ts=%s", *event_key)
            return
        self._ingesting_events.add(event_key)
        try:
            await self._process_event(
                event,
                original_event=original_event,
                replayed=replayed,
                continue_replay=continue_replay,
            )
        except Exception as exc:
            # Bolt catches this and keeps the daemon up, so a handler bug fails
            # every message in silence. Keep it for a retry, report it, then
            # re-raise so Bolt still logs its own line for the watchers that
            # match it.
            self._keep_failed_event(event)
            if self._orchestrator is not None:
                await self._orchestrator.note_handler_failure(exc)
            raise
        finally:
            self._ingesting_events.remove(event_key)
        if self._orchestrator is not None:
            self._orchestrator.note_handler_success()

    def _keep_failed_event(self, event: dict) -> None:
        """Store an event that raised, unless part of it already ran.

        `_process_event` marks an event processed at the point it hands off a
        turn or runs a command. Before that point nothing has a side effect, so
        a replay is safe. After it, a replay could run the turn twice.
        """
        channel = event.get("channel", "")
        ts = event.get("ts", "")
        if self._is_processed(channel, ts):
            logger.info(
                "slack %s/%s: handler failed, not kept for retry: already marked processed",
                channel,
                ts,
            )
            # A replayed copy that got this far must not replay again.
            self._failed_events.discard(channel, ts)
            return
        self._failed_events.record_failure(event)

    async def _process_event(
        self,
        event: dict,
        *,
        original_event: dict | None = None,
        replayed: bool = False,
        continue_replay: bool = False,
    ) -> None:
        # `continue_replay` marks a replay by the Continue button
        # (`_replay_gated`): a `$continue` in it was typed before the press, so
        # it is stripped as a command word and never takes the branch that
        # resets the budget and empties `_gated_msgs` (ticket 1db4, Critic r2
        # LOW-B). `replayed` alone is not that signal: the mention card and the
        # catch-up replay set it too, and their behaviour is unchanged. The
        # mark covers the same copy when it comes back from the failed-event
        # store, where it is replayed with `replayed` alone (ticket bef4).
        continue_replay = continue_replay or bool(event.get(GATED_REPLAY_MARK))
        subtype = event.get("subtype")
        # Team binding first: an event from another workspace is not ours
        # to act on, whatever sender it names.
        if not self._team_ok(event) or (
            original_event is not None and not self._team_ok(original_event)
        ):
            return
        profile_raw = event.get("bot_profile")
        profile: dict = profile_raw if isinstance(profile_raw, dict) else {}
        bot_id: str = (
            cast(str, event.get("bot_id"))
            if isinstance(event.get("bot_id"), str)
            else ""
        )
        if not bot_id:
            profile_id = profile.get("id")
            if isinstance(profile_id, str) and profile_id.startswith("B"):
                bot_id = profile_id
        if await self._event_hooked("received", event, bot_id=bot_id):
            return
        user_id: str = (
            cast(str, event.get("user")) if isinstance(event.get("user"), str) else ""
        )
        # Identity routing: the presence of a bot_id or a bot_profile makes
        # this a bot post, full stop -- whatever subtype it carries and
        # whatever `user` rides along. The old routing keyed on subtype, so
        # an app post with no subtype (or a file_share, or a broadcast
        # carrying its bot-user id) took the human path, where a `*`
        # allowlist admitted any bot that tagged us, past allowed_bot_ids
        # and its bot policy. Now `*` admits only a non-empty human sender
        # with no bot identity attached; bots enter only as trusted bots.
        is_bot_post = bool(bot_id or profile) or subtype == "bot_message"
        # Our own app's posts are echoes, not instructions, even if an
        # operator listed our own bot id as trusted.
        if is_bot_post and (
            (bot_id and bot_id == self._own_bot_id)
            or (self._is_bot_token and user_id and user_id == self._user_id)
        ):
            self._skip(False, "our own bot post bot_id=%s", bot_id)
            return
        # Both identities are block-checked: the B... id and any U... id
        # riding with it. A blocked human behind a trusted bot, or a
        # blocked bot behind an allowed human, is still blocked.
        is_trusted_bot = (
            is_bot_post
            and bool(bot_id)
            and bot_id in self._allowed_bot_ids
            and bot_id not in self._blocked_senders
            and user_id not in self._blocked_senders
        )
        # A person's own app (slacker.sh, a client holding their user token)
        # posts with their `user` beside the app's bot_id and no subtype. That
        # is the person asking, so it takes the human path: allowlist,
        # blocklist and mention gate all apply to them. Only a live, non-bot
        # account qualifies: a bot-token app stamps its own bot user as
        # `user`, and that post stays a bot, which is what the identity rule
        # above is for. Our own user is excluded, because the agent's scripts
        # post with its token through other apps. A listed app keeps the bot
        # path its operator chose, with its policy.
        if (
            is_bot_post
            and not is_trusted_bot
            and subtype != "bot_message"
            and user_id
            and user_id != self._user_id
            # A blocked bot does not come back as its user's personal
            # app: the block names the B... id, and this path used to
            # check only the human riding with it.
            and bot_id not in self._blocked_senders
            and user_id not in self._blocked_senders
            and await self._is_live_person(user_id)
        ):
            is_bot_post = False
        if is_bot_post:
            if subtype and subtype not in _ALLOWED_SUBTYPES | {"bot_message"}:
                self._skip(False, "bot subtype=%s bot_id=%s", subtype, bot_id)
                return
            if not is_trusted_bot:
                if await self._refuse_unlisted_bot(event, subtype, bot_id, user_id):
                    # The turn is what an app may not have. The operator's forward
                    # runs none and only reports what was said, so it still sees it.
                    self._forward_app_post(
                        original_event if original_event is not None else event,
                        replayed=replayed,
                    )
                    return
                is_trusted_bot = True
        elif subtype and subtype not in _ALLOWED_SUBTYPES:
            self._skip(False, "subtype=%s", subtype)
            return
        ts = event.get("ts", "") if isinstance(event.get("ts", ""), str) else ""
        channel: str = (
            event.get("channel", "")
            if isinstance(event.get("channel", ""), str)
            else ""
        )
        if not channel:
            self._skip(True, "no channel in event")
            return
        # Decided once, here, ahead of every gate below that can answer. Both
        # ids count: silencing a person also silences an app using the account.
        silent = self._is_silent(user_id or bot_id, bot_id)
        # A bot post's sender is its bot id, listed or not: the same id the
        # allowlist keyed on, and the id the DM workspace is named after. An
        # app on the bot path speaks as itself, never as the user its post
        # names. A human post's sender (a person's own app post included, see
        # above) is its user id, and an empty one is nobody -- never admitted,
        # `*` included.
        sender_id: str = bot_id if is_bot_post else user_id
        # What the sender typed. A Continue replay carries it under a private key,
        # because the bridge puts `$continue` in front of the replay's text, and
        # that key survives the failed-event store with the rest of the dict.
        typed = str(event.get(_TYPED_TEXT_KEY, event.get("text", "")))
        untagged = False
        if ts and ts in self._our_sent_timestamps:
            self._skip(False, "our own message ts=%s", ts)
            return
        if self._is_processed(channel, ts):
            self._skip(True, "already processed channel=%s ts=%s", channel, ts)
            return
        text = event.get("text", "") if isinstance(event.get("text", ""), str) else ""
        thread_ts: str = event.get("thread_ts") or ts
        channel_type: str = event.get("channel_type") or self._channel_types.get(
            channel, ""
        )
        forwards = _extract_forwards(event)
        # Snapshot before any await or routing rewrite. A button replay adds
        # a mention/$continue for routing; neither is original source text.
        source = original_event if original_event is not None else event
        source_profile = source.get("bot_profile")
        profile = source_profile if isinstance(source_profile, dict) else {}
        source_event = SourceEvent(
            platform="slack",
            channel_id=source.get("channel", ""),
            ts=source.get("ts", ""),
            thread_ts=source.get("thread_ts") or source.get("ts", ""),
            text=source.get("text", ""),
            user=source.get("user", ""),
            # A post may name its bot only in the profile. The agent must still
            # see that an app posted it.
            bot_id=source.get("bot_id") or bot_id,
            app_id=source.get("app_id", ""),
            subtype=source.get("subtype") or "",
            bot_profile_app_id=profile.get("app_id", ""),
            bot_profile_user_id=profile.get("user_id", ""),
            is_forwarded=bool(forwards),
            is_replayed=replayed,
        )
        extra_content = _flatten_primary_content(event)
        fwd_refs = ",".join(
            f"{f.get('channel_id') or '?'}/{f.get('ts') or '?'}" for f in forwards
        )
        logger.debug(
            "parsed: sender=%s channel=%s channel_type=%s thread_ts=%s text=%s forwards=%d forward_refs=%s",
            sender_id,
            channel,
            channel_type,
            thread_ts,
            text[:80],
            len(forwards),
            fwd_refs,
        )
        if await self._event_hooked(
            "parsed",
            event,
            bot_id=bot_id,
            sender_id=sender_id,
            is_trusted_bot=is_trusted_bot,
            text=text,
            extra_content=extra_content,
            channel_type=channel_type,
            thread_ts=thread_ts,
            has_forwards=bool(forwards),
        ):
            return

        bot_allow_commands = False
        if is_bot_post:
            self._forward_app_post(source, replayed=replayed)
        else:
            # Before the block and allow lists on purpose: the operator's
            # forward covers everyone who addresses the bot, including senders
            # those lists keep from running a turn. It never waits. `source`,
            # not `event`: a button replay adds a routing mention the sender
            # never typed.
            self._start_direct_forward(
                source,
                sender_id=sender_id,
                channel=channel,
                channel_type=channel_type,
                ts=ts,
                replayed=replayed,
            )

        if is_trusted_bot:
            # A trusted bot in a DM the bot itself is not in is the same
            # foreign-DM shape the human path refuses.
            if (
                self._is_bot_token
                and channel_type in ("im", "mpim")
                and not await self._is_bot_conversation(channel)
            ):
                self._skip(False, "%s is not a DM the bot is in", channel)
                return
            policy = self._bot_policy(bot_id)
            if policy is not None:
                bot_allow_commands = policy.allow_commands
            if policy is not None:
                policy_text = "\n".join(
                    part
                    for part in (
                        text,
                        extra_content,
                        *(str(fwd.get("text", "")) for fwd in forwards),
                    )
                    if part
                )
                process, reason = _bot_policy_decision(
                    policy, text=policy_text, user_id=self._user_id
                )
                if not process:
                    self._mark_processed(channel, ts)
                    self._record_watermark(channel, ts, channel_type, thread_ts)
                    audit_log = (
                        logger.info if policy.audit_dropped_events else logger.debug
                    )
                    audit_log(
                        "slack bot pre-agent gate: decision=drop bot_id=%s channel=%s ts=%s reason=%s",
                        bot_id,
                        channel,
                        ts,
                        reason,
                    )
                    return
                # Same treatment the human mention path gives it below: the
                # agent gets the request, not the routing token that delivered
                # it. A bot accepted by `explicit_mention` used to hand the
                # agent a prompt still carrying the raw `<@U...>`.
                text = re.sub(f"<@{self._user_id}>\\s*", "", text).strip()
                untagged = True
                logger.info(
                    "trusted bot_message accepted: bot_id=%s policy_reason=%s",
                    bot_id,
                    reason,
                )
            else:
                logger.info("trusted bot_message accepted: bot_id=%s", bot_id)
        else:
            # Only humans reach here: a post with no bot identity, or a
            # person's own app post (see above). The sender
            # must be a non-empty human id -- an absent sender or a B... id
            # is refused before the allowlist, so `*` can never admit them.
            if not sender_id or sender_id.startswith("B"):
                self._skip(True, "no human sender in event (sender=%r)", sender_id)
                return
            # Blocklist wins over the allowlist, so "*" can allow all but deny a few.
            if sender_id in self._blocked_senders:
                self._skip(True, "sender %s in blocked_senders", sender_id)
                return

            # Allowlist applies to all channel types, including DMs and group DMs.
            if not self._allow_all_senders and sender_id not in self._allowed_user_ids:
                self._skip(True, "sender %s not in allowed_user_ids", sender_id)
                return

            # The mention gate and the bot-DM check below both key off the
            # channel kind, so a missing or unrecognised kind used to fall
            # between them and be treated as a DM: no mention required, no
            # check that the bot is even in the conversation. Resolve it
            # against Slack first -- catch-up history carries no channel_type
            # of its own, only the cached one -- and drop the message if the
            # kind still cannot be named.
            if channel_type not in KNOWN_CHANNEL_TYPES:
                if self._channel_types.get(channel) not in KNOWN_CHANNEL_TYPES:
                    self._channel_types.pop(channel, None)
                channel_type = await self._channel_type(channel)
            if channel_type not in KNOWN_CHANNEL_TYPES:
                logger.warning(
                    "slack: dropping message from %s in %s: unknown channel_type %r",
                    sender_id,
                    channel,
                    event.get("channel_type"),
                )
                self._skip(
                    True,
                    "unknown channel_type %r in %s",
                    event.get("channel_type"),
                    channel,
                )
                return

            # Channels and groups additionally require an @mention.
            if channel_type in TAG_REQUIRED_CHANNEL_TYPES:
                mention = f"<@{self._user_id}>"
                if mention not in text:
                    self._skip(False, "no mention of %s in text", self._user_id)
                    if not silent:
                        await self._hint_mention_required(
                            channel, thread_ts, sender_id, event
                        )
                    return
                # Remember who tagged, so a later untagged message can be matched
                # against them rather than nudging whoever happened to speak next.
                # Added, never replaced: in a thread two people are both talking to
                # the bot in, whoever tags second must not cancel the first one's
                # standing as somebody who could plausibly forget.
                self._mention_taggers.setdefault(
                    _session_key(channel, thread_ts), set()
                ).add(sender_id)
                text = re.sub(f"<@{self._user_id}>\\s*", "", text).strip()
                untagged = True

            # Under a bot token the app also receives the authorizing user's own
            # DMs with third parties (via the user-token grant); those aren't
            # addressed to the bot. Only act on DMs the bot itself is in.
            if (
                self._is_bot_token
                and channel_type in ("im", "mpim")
                and not await self._is_bot_conversation(channel)
            ):
                self._skip(False, "%s is not a DM the bot is in", channel)
                return

        # A silent sender's control command is dropped here, before it can post an
        # acknowledgement or reach the orchestrator: no abort, compaction, model
        # pin, job or turn. `$continue <text>` goes whole, trailing text included.
        # Marked processed so a reconnect does not read it again. Judged on what
        # the sender typed, with the bot's tag taken off only where the gates
        # above took it off, so a replay or a retry is judged as the live message
        # was.
        said = re.sub(f"<@{self._user_id}>\\s*", "", typed) if untagged else typed
        if silent and self._control_command(said) is not None:
            logger.info(
                "slack %s/%s: dropped a command from silent %s",
                channel,
                thread_ts,
                sender_id,
            )
            self._mark_processed(channel, ts)
            self._record_watermark(channel, ts, channel_type, thread_ts)
            return
        if await self._event_hooked(
            "admitted",
            event,
            bot_id=bot_id,
            sender_id=sender_id,
            is_trusted_bot=is_trusted_bot,
            text=text,
            extra_content=extra_content,
            channel_type=channel_type,
            thread_ts=thread_ts,
            has_forwards=bool(forwards),
        ):
            return

        session_id = _session_key(channel, thread_ts)
        is_new_session = session_id not in self._sessions
        is_mid_thread = bool(event.get("thread_ts")) and event["thread_ts"] != ts
        self._remember_session(session_id, channel, thread_ts)
        # They tagged the bot, so they know how this works: drop their pending
        # "you need to tag me" notice rather than lecturing them about a mistake
        # they have already corrected. Only theirs. Somebody else in the thread who
        # forgot still has, and this message does nothing to fix that.
        self._cancel_mention_notice(session_id, sender_id)
        # And their untagged messages with it: the button replays what they sent
        # since their last tag, and this is that tag.
        self._untagged_msgs.pop((session_id, sender_id), None)
        logger.debug(
            "session: id=%s channel=%s thread_ts=%s", session_id, channel, thread_ts
        )

        # Control prefixes are a human privilege. A trusted bot's message
        # that starts with one is an ordinary turn -- gated, charged, and
        # answered as text -- unless its bot policy explicitly grants
        # commands (`allow_commands: true`). The one exception is the
        # system-added $continue prefix on a gated-backlog replay, which
        # `_replay_gated` no longer adds for bot events; a replayed human
        # event keeps it.
        can_command = not is_trusted_bot or bot_allow_commands

        # $stop aborts this thread's in-flight turn. Checked before the soft-limit
        # gate so a stop lands even when the thread is over budget. Works in
        # threads (it's a message, not a slash command).
        command = self._control_command(text) if can_command else None
        if command == "stop":
            logger.info("slack %s/%s: %s", channel, thread_ts, STOP_COMMAND)
            # Before the abort, like $compact: unmarked, every reconnect re-read
            # this stop and aborted whatever turn ran next.
            self._mark_processed(channel, ts)
            self._record_watermark(channel, ts, channel_type, thread_ts)
            stopped = False
            if self._orchestrator is not None:
                stopped = await self._orchestrator.abort(session_id)
            await self._post_notice(
                channel,
                thread_ts,
                "Stopped the current turn." if stopped else "Nothing was running.",
            )
            return

        # $compact summarizes the thread's history in place. Queued as a turn
        # rather than answered here, so it gets the same reaction and live status
        # a reply would — a compaction is a couple of minutes of silence on a
        # large thread, and silence is indistinguishable from a hung daemon.
        # Ahead of the soft-limit gate for the same reason as $stop: a thread
        # over budget is the one that most needs this to still work.
        if command == "compact":
            logger.info("slack %s/%s: %s", channel, thread_ts, COMPACT_COMMAND)
            # This branch returns before the normal path's catch-up bookkeeping,
            # so mirror it here or a reconnect re-ingests the trigger and
            # compacts a second time.
            self._mark_processed(channel, ts)
            self._record_watermark(channel, ts, channel_type, thread_ts)
            if self._orchestrator is None:
                await self._post_notice(
                    channel, thread_ts, "Not connected to a session yet."
                )
                return
            # Unlike $stop, a compaction needs to know *which workspace* this
            # thread's session lives in, and that name is only resolved here. The
            # normal path does this further down, past the point this branch
            # returns from — skipping it pointed the compaction at
            # `slack/<session_key>`, so every thread looked brand new.
            await self._identify_session(
                session_id,
                event,
                channel,
                channel_type,
                thread_ts,
                bot_id,
                is_trusted_bot,
            )
            self._pending_msg.setdefault(session_id, deque()).append((channel, ts))
            self._pending_reply_suppressed.setdefault(session_id, deque()).append(False)
            await self._orchestrator.on_compact(
                session_id, message=_message_ref(channel, ts)
            )
            return

        # $model pins this conversation to another model or effort. A prefix match
        # rather than the exact equality the two above use, because the argument
        # is the whole point of the command: `$model opus` is a request, and
        # `$model the notes` is refused with the list of names that would work
        # instead of being answered as a message about notes. Ahead of the job
        # branch and the soft-limit gate for the reason the two above are: a
        # thread over budget is exactly one somebody may want to move to a
        # cheaper model. `checks._job_command_error` refuses a job trigger that
        # would collide with this prefix, so the two cannot both claim it.
        if command == "model":
            model_text = text.strip()
            logger.info("slack %s/%s: %s", channel, thread_ts, MODEL_COMMAND)
            # This branch returns before the normal path's catch-up bookkeeping,
            # so mirror it here or a reconnect re-ingests the command.
            self._mark_processed(channel, ts)
            self._record_watermark(channel, ts, channel_type, thread_ts)
            if self._orchestrator is None:
                await self._post_notice(
                    channel, thread_ts, "Not connected to a session yet."
                )
                return
            # No session identification here, unlike $compact: a pin is keyed by
            # the conversation, not by its workspace, so nothing has to be
            # resolved to record which model this thread runs on.
            await self._post_notice(
                channel,
                thread_ts,
                self._orchestrator.on_model(
                    session_id, model_text[len(MODEL_COMMAND) :].split()
                ),
            )
            return

        # The job trigger queues a background job that outlives this chat turn;
        # the worker replies into this thread when done. Opt-in, so the whole
        # branch is skipped unless the trigger is set and a queue was built —
        # with the feature off the message falls through to the normal path and
        # is answered as ordinary text. Placed before the soft-limit
        # gate so enqueue+ack isn't blocked by the reply budget, and before the
        # message reaches self._pending_msg (slack.py) so there's no orphaned
        # pending entry / hourglass. sender_id (raw id) is already resolved and
        # authorized at the allow/block gate above; the resolved display `sender`
        # isn't assigned yet — and the notifier reads neither, so origin carries
        # sender_id.
        #
        # Never for a held message replayed by Continue (`continue_replay`). The
        # trigger was off when it was typed, or this branch would have taken it
        # before the gate, so it was sent as ordinary text and replays as such,
        # even if a restart has since switched the trigger on (ticket bef4,
        # 1db4 Critic r2 LOW-D).
        job_command = self._job_command
        if (
            command == "job"
            and not continue_replay
            and job_command
            and self._job_queue is not None
        ):
            # Unlike $stop, $job is not idempotent — a catchup re-ingest on
            # reconnect would enqueue a second job. Mirror the normal path's
            # catch-up bookkeeping (which this branch returns before reaching):
            # mark the ts processed (dedup), record the channel + watermark so
            # _catchup re-fetches it after a disconnect, and cache the channel
            # type so the recovered messages gate identically to the live path.
            self._mark_processed(channel, ts)
            self._record_watermark(channel, ts, channel_type, thread_ts)
            # Asked only when a list is set. With none this branch stays open to
            # everyone who got here, which `_is_owner` alone would not do: it
            # answers as `_is_allowed`, and that says no to a trusted bot, whose
            # `B…` id lives on a list of its own.
            if self._owner_list_in_force and not self._is_owner(sender_id):
                logger.info(
                    "slack %s/%s: refused %s from %s (not owner)",
                    channel,
                    thread_ts,
                    job_command,
                    sender_id,
                )
                # No notice to a bot. This branch charges no reply budget, so a
                # bot that repeats the trigger when it sees a reply would go round
                # with the notice unbounded. The log line above is the trace.
                if not bot_id:
                    await self._post_notice(
                        channel,
                        thread_ts,
                        f"`{job_command}` is limited to the owner of this bridge.",
                    )
                return
            # The job's prompt reaches the CLI without passing the
            # orchestrator, so its `@<path>` is neutralized here.
            task = neutralize_file_mentions(text.strip()[len(job_command) :].strip())
            if not task:
                # A bare trigger is somebody asking what is already running,
                # which is the one moment the answer is worth more than the
                # usage line — so show both.
                await self._post_notice(
                    channel,
                    thread_ts,
                    _render_job_list(
                        self._read_unfinished_jobs(), channel, job_command
                    ),
                )
                return
            job = Job(
                id=f"{time.time_ns()}-{uuid4().hex[:8]}",
                prompt=task,
                origin={
                    # `kind` names the producer for any reader listing the
                    # queue (the TUI's source column); the rest is routing the
                    # notifier reads back on completion.
                    "kind": "slack",
                    "channel": channel,
                    "thread_ts": thread_ts,
                    "sender_id": sender_id,
                },
            )
            try:
                self._job_queue.enqueue(job)
            except Exception as exc:
                logger.exception(
                    "slack %s/%s: job enqueue failed: %s", channel, thread_ts, exc
                )
                await self._post_notice(
                    channel,
                    thread_ts,
                    "Couldn't queue that job — check the worker logs.",
                )
                return
            logger.info("slack %s/%s: queued job %s", channel, thread_ts, job.id)
            # Promise a reply only if something can produce one. With the
            # trigger on by default, an install that never started the worker
            # would otherwise get "I'll reply here when it's done" on a job that
            # nothing will ever run — a failure that looks exactly like success.
            if live_pid("jobs") is None:
                notice = (
                    f"Queued job `{job.id}`, but no worker is running — it will "
                    "stay queued until one starts (`claude-tui start jobs`)."
                )
            else:
                notice = f"Queued job `{job.id}` — I'll reply here when it's done."
            await self._post_notice(channel, thread_ts, notice)
            return

        # Reply soft-limit gate. CONTINUE_COMMAND resets the counter and any
        # trailing text is processed as the next turn; otherwise, once the
        # thread is over budget we post the warning and stop here (no agent run).
        #
        # A silenced sender's `$continue` never gets here (dropped above). Its
        # turns are charged (below) and its message is gated like anyone's, so a
        # looping silenced bot stays bounded, but no notice is scheduled for it.
        stripped = text.strip()
        is_continue = command == "continue"
        if not is_continue and self._start_thread_delivery(
            event, source_event, channel_type=channel_type
        ):
            # No turn ran, so the next one here still needs the thread's context.
            if is_new_session:
                self._sessions.pop(session_id, None)
            return
        if is_continue and continue_replay:
            # The prefix is still a command word, not something the sender
            # said: the agent gets the text after it (ticket 1db4, a4e0 Critic
            # r2 L1). Every prefix, so a repeated one is stripped too. It goes
            # on to the budget check below: the replay already reset the budget
            # for a sender who is not silenced (Critic r2 LOW-B).
            while stripped == CONTINUE_COMMAND or stripped.startswith(
                CONTINUE_COMMAND + " "
            ):
                stripped = stripped[len(CONTINUE_COMMAND) :].strip()
            text = stripped
        if is_continue and not continue_replay:
            self._reply_counts[session_id] = 0
            # A notice still waiting out its delay would land after the thread
            # has already resumed, telling the user to send what they just sent.
            # The gated messages go with it: typing the command is somebody
            # asking to carry on, and the button is the way to ask for the
            # backlog. See `_on_continue_action` for the other half.
            await self._clear_gate_lock(self._cancel_gate_notice(session_id))
            text = stripped[len(CONTINUE_COMMAND) :].strip()
            logger.info(
                "slack %s/%s: reply count reset via continue", channel, thread_ts
            )
        elif (
            self._reply_counts.get(session_id, 0) >= reply_soft_limit()
            # A reply that could not be delivered is relayed, never held.
            and event.get(thread_delivery.DONE_MARK) != thread_delivery.FAILED
        ):
            logger.info(
                "slack %s/%s: reply soft-limit %d reached, gating message",
                channel,
                thread_ts,
                reply_soft_limit(),
            )
            # The position moves, so a reconnect does not re-read it and post the
            # notice again, and a restart does not run it without Continue. It
            # stays unprocessed: the Continue button replays it from the backlog.
            self._record_watermark(channel, ts, channel_type, thread_ts)
            # A DM is read again from its read-through, past the position:
            # this keeps that re-read from gating it again or running it.
            if ts:
                self._gated_seen.add(f"{channel}/{ts}")
            await self._mark_gated(session_id, event)
            # A silent sender is gated with no notice, and must not replace one
            # already pending for somebody else in the thread.
            if not silent:
                self._schedule_reply_limit_warning(
                    session_id, channel, thread_ts, sender_id
                )
            return

        thread_context = ""
        if is_new_session and is_mid_thread:
            thread_context = await self._fetch_thread_context(channel, thread_ts, ts)

        sender = await self._identify_session(
            session_id, event, channel, channel_type, thread_ts, bot_id, is_trusted_bot
        )

        files = event.get("files") or []
        file_lines: list[str] = []
        if files:
            file_lines = await self._save_files(session_id, files)

        if not text and not forwards and not file_lines and not extra_content:
            self._skip(True, "empty text after processing")
            return

        self._session_sender_ids[session_id] = sender_id
        self._account_senders.setdefault(session_id, sender_id)

        cover_parts: list[str] = []
        if file_lines:
            cover_parts.extend(file_lines)
        if text:
            cover_parts.append(text)
        if extra_content:
            cover_parts.append(extra_content)
        cover = "\n".join(cover_parts)

        segments: list[str] = []
        if thread_context:
            segments.append(thread_context)
        if forwards:
            # Forwarded content is a third party's words relayed by the
            # sender: fenced as untrusted, with the rendered block's own
            # escaping inside it, so it cannot pose as the sender's (or
            # the operator's) instruction.
            from claude_on_the_fly.output_sanitize import wrap_untrusted

            segments.extend(
                wrap_untrusted(_render_forward(f), "slack:forwarded-message")
                for f in forwards
            )
        if cover:
            segments.append(f"{sender_marker(sender_id, sender)} {cover}")
        elif forwards:
            segments.append(sender_marker(sender_id, sender))
        final_text = "\n\n".join(segments)

        # Marked here, once the turn is built, not before building it: a raise
        # up to this point has run nothing, so `_ingest_event` keeps the event
        # for a retry. Past this line the turn is handed off, and a retry could
        # run it twice. Still before the `await` below, so a redelivery that
        # lands while the turn is handed off is a duplicate.
        self._mark_processed(channel, ts)
        self._record_watermark(channel, ts, channel_type, thread_ts)

        self._pending_msg.setdefault(session_id, deque()).append((channel, ts))
        self.route_hooks.record(
            session_id, source, has_forwards=bool(forwards), reply_suppressed=silent
        )
        self._pending_reply_suppressed.setdefault(session_id, deque()).append(silent)
        preview = text[:80] if text else "(forward only)"
        fwd_marker = f" (+{len(forwards)} fwd)" if forwards else ""
        logger.info(
            "slack %s/%s: %s %s%s",
            channel,
            thread_ts,
            sender_marker(sender_id, sender),
            preview,
            fwd_marker,
        )
        if self._on_message:
            # Charged only on the path that reaches the agent, so a message the
            # frontend drops never spends the thread's budget. A silenced turn
            # is charged too: it posts no reply, but uncharged, a looping
            # silenced bot would get agent turns without limit (ticket a4e0).
            self._charge_turn(session_id, sender_id)
            await self._on_message(
                session_id,
                final_text,
                source_event=source_event,
                message=_message_ref(channel, ts, silenced=silent),
            )

    async def _catchup(self, *, floor: str | None = None) -> bool:
        """Retry failed events, then fetch what active conversations missed.

        Returns whether the DM pass finished (`DmReadThrough.complete`), or no
        DM was due this scan; False arms a timed retry (`_after_catchup`).

        Channels are read with `conversations.history`, threads with
        `conversations.replies`, because history never returns thread replies.
        One scan ingests at most `MAX_CATCHUP_MESSAGES`, which keeps it inside
        the processed-event ledger. Every message read moves its position,
        whatever became of it, so the next scan continues past the cap.

        DMs and group DMs, and the threads in them, are read from the earlier
        of their position and their read-through (`DmReadThrough`), never
        older than the 24 h window. A position means "seen up to here", and a
        live message moves it; the read-through means "catch-up read up to
        here", and only a span this method read whole moves it. With one value
        for both, a scan whose read of a DM did not happen (fetch failure,
        listing failure, cap) and a live message in that DM after it left the
        outage message unread for good (290f, three review rounds). What a DM
        read re-reads (live messages since its read-through) is not acted on
        twice: a turn's message is in the processed-event ledger, a forwarded
        one in the forwarded set.

        The bot's DMs that hold no position are listed and read first, from
        their read-through: read last, they were the part the cap cut off. The
        read-through's shared value (`through`) moves only when the whole scan
        read every DM, DM thread and listed DM whole, with no cap and no
        failure; otherwise each one read whole, or read without a gap up to
        where the cap or a failure cut it, moves its own value, and a DM
        thread not read whole keeps where its read began as its own value. A
        DM thread with its own value is read whether or not it still holds a
        position: the DM is read from past the thread's root, so once the
        position is evicted nothing else would read its replies.

        When the read-through's file is there but unreadable, its first value
        is the start of the 24 h window, not the newest position.

        In a DM or group DM, the replies under each top-level message read are
        read too (`_ingest_dm`): history never returns them. A reply under a
        root older than where the DM is read from, in a thread with no
        position, is not read: a known gap.

        Every read stops at `scan_start`. A message sent after it arrives live,
        so reading it as well forwarded it twice; a connection that drops after
        it sends a new `hello`, and the scan that follows reads from there.

        `floor`, given for a follow-up scan, is where the previous scan began:
        every room and room thread is read from no later than it, since a live
        message that landed between the two scans can have moved a position
        past a message sent in the drop. A DM needs no such floor: its
        read-through is never later than where the previous scan began.
        """
        # Everything the scan reads from is taken before its first await (290f
        # r1). A live event that lands meanwhile moves a position, or the
        # newest position, past a message the outage missed.
        scan_start = f"{time.time():.6f}"
        self._catchup_started = scan_start
        self._catchup_gone = set()
        cutoff = float(scan_start) - DEFAULT_MAX_AGE_SECONDS

        def clamp(ts: str) -> str:
            ts_time = _event_time(ts)
            if ts_time is None or ts_time < cutoff:
                return f"{cutoff:.6f}"
            return ts

        positions = self._catchup_targets()
        marker = self._dm_read_through
        read_unseen = True
        if marker.through is None:
            # The first scan with no read-through: today's floor, the newest
            # position. With none, no DM is read this time (a fresh install
            # does not replay a day of DMs), and the next scan reads from now.
            # A DM position older than that keeps its own value: nothing says
            # it was read through the newest position.
            # A file that is there but unreadable lost a `through` that may
            # lie before a span no pass read; the newest position may since
            # have moved past it, so the whole window is read instead.
            fallback = f"{cutoff:.6f}" if marker.unreadable else self._unseen_floor()
            read_unseen = fallback is not None
            seed = fallback if fallback is not None else scan_start
            held = {
                (channel, thread_ts): last_ts
                for channel, thread_ts, last_ts in positions
                if self._may_be_dm(channel)
            }
            if not marker.seed(seed, held):
                # Unwritten, a restart would seed it again from the newest
                # position, which this scan or a live message may by then have
                # moved past what an unseen DM missed. The position file keeps
                # it instead, and every later write of that file carries it.
                self._watermarks.keep_unseen_seed(seed)
        targets: list[tuple[str, str, str]] = []
        for channel, thread_ts, last_ts in positions:
            if self._may_be_dm(channel):
                read_from = _earlier(last_ts, marker.floor(channel, thread_ts))
            else:
                read_from = _earlier(last_ts, floor)
            targets.append((channel, thread_ts, clamp(read_from)))
        # A DM thread whose read a scan cut short keeps its own read-through
        # value (`DmReadThrough.hold`). Its position may since have been
        # evicted, and the DM itself is read from past the thread's root, so
        # that value is the only thing left that names it.
        held_keys = {(channel, thread_ts) for channel, thread_ts, _ in positions}
        for channel, thread_ts, own in marker.threads():
            if (channel, thread_ts) not in held_keys:
                targets.append((channel, thread_ts, clamp(own)))
        known = {channel for channel, thread_ts, _ in targets if not thread_ts}
        held_threads = {
            (channel, thread_ts) for channel, thread_ts, _ in targets if thread_ts
        }
        await self._replay_failed_events()
        left: int | None = MAX_CATCHUP_MESSAGES
        reads: list[tuple[str, str, str]] = []
        unseen_finished = False
        if read_unseen:
            unseen, listed = await self._unseen_dm_targets(known)
            unseen_targets = [
                (channel, "", clamp(marker.floor(channel) or scan_start))
                for channel in unseen
            ]
            if unseen_targets:
                logger.info(
                    "catch-up: %d DM(s) with no position, read from their read-through",
                    len(unseen_targets),
                )
            left, unseen_whole, unseen_reads = await self._read_targets(
                unseen_targets,
                left,
                until=scan_start,
                held_threads=held_threads,
                still_queued=len(targets),
            )
            reads.extend(unseen_reads)
            unseen_finished = (
                left is not None and listed and len(unseen_whole) == len(unseen_targets)
            )
        known_whole: set[tuple[str, str]] = set()
        if left is not None:
            left, known_whole, known_reads = await self._read_targets(
                targets, left, until=scan_start, held_threads=held_threads
            )
            reads.extend(known_reads)
        # A DM or DM thread Slack said is gone was read whole, with nothing in
        # it, so it holds no pass open. It also stops being a target: its
        # position and its own read-through value go, or a held value that no
        # read can clear would be read on every scan for good (ticket 5c26).
        gone = {key for key in self._catchup_gone if self._may_be_dm(key[0])}
        for channel, thread_ts in gone:
            if thread_ts:
                self._active_threads.pop((channel, thread_ts), None)
            else:
                self._active_channels.pop(channel, None)
        marker.forget(sorted(gone))
        reads = [read for read in reads if (read[0], read[1]) not in gone]
        if not read_unseen:
            # No DM is read this scan by design; a retry would read none either.
            return True
        dm_targets = [
            (channel, thread_ts)
            for channel, thread_ts, _ in targets
            if self._may_be_dm(channel)
        ]
        if (
            unseen_finished
            and left is not None
            and all(target in known_whole for target in dm_targets)
        ):
            marker.complete(scan_start)
            return True
        # A DM thread this scan did not read whole keeps where its read began,
        # so it is read again from there even after its position is evicted.
        marker.hold(
            [
                (channel, thread_ts, start)
                for channel, thread_ts, start in targets
                if thread_ts
                and self._may_be_dm(channel)
                and (channel, thread_ts) not in known_whole
            ]
        )
        marker.mark([read for read in reads if self._may_be_dm(read[0])])
        return False

    def _may_be_dm(self, channel: str) -> bool:
        """A DM or group DM, or a conversation whose type is not known."""
        channel_type = self._channel_types.get(channel, "")
        return not channel_type or channel_type in direct_forward.DM_TYPES

    def _log_cap(self, left_here: int, where: str, not_scanned: int) -> None:
        logger.warning(
            "catch-up: cap of %d messages reached; %d message(s) left in %s and %d conversation(s) not scanned until the next catch-up",
            MAX_CATCHUP_MESSAGES,
            left_here,
            where,
            not_scanned,
        )

    async def _read_targets(
        self,
        targets: list[tuple[str, str, str]],
        budget: int,
        *,
        until: str,
        held_threads: set[tuple[str, str]],
        still_queued: int = 0,
    ) -> tuple[int | None, set[tuple[str, str]], list[tuple[str, str, str]]]:
        """Read and ingest each target in order, inside the message budget.

        Returns three things. The budget left, or None once the cap stopped
        the scan. The targets read whole, as (channel, thread_ts): every page
        fetched, none failed, in a DM the replies under it too. And how far
        each target was read without a gap, as (channel, thread_ts, ts):
        `until` for one read whole; for one the cap or a failed page cut
        short, the last message of the unbroken run from where it was read
        from (both calls give the oldest page first, so what came back is that
        run). Nothing after `until` is read. `held_threads` are the threads
        this scan reads from their own position. `still_queued` counts
        conversations after these, for the cap's log.
        """
        whole: set[tuple[str, str]] = set()
        reads: list[tuple[str, str, str]] = []

        def finish(
            channel: str, thread_ts: str, read_through: str, read_whole: bool
        ) -> None:
            if read_whole:
                whole.add((channel, thread_ts))
                reads.append((channel, thread_ts, until))
            elif read_through:
                reads.append((channel, thread_ts, read_through))

        for index, (channel, thread_ts, last_ts) in enumerate(targets):
            messages, complete = await self._fetch_missed(
                channel, thread_ts, last_ts, budget, until=until
            )
            if not messages:
                finish(channel, thread_ts, "", complete)
                continue
            where = f"{channel}/{thread_ts}" if thread_ts else channel
            if not await self._channel_type(channel):
                # Read with no type, a DM message is not seen as one, so the
                # direct forward never gets it, and the read still moved past
                # it: a held DM thread after a restart whose positions were
                # evicted and whose DM listing failed (ticket 5c26, LOW-2).
                # Left unread, it keeps its position and read-through value,
                # and the pass does not finish, so a later scan reads it.
                logger.warning(
                    "catch-up: cannot tell what kind of conversation %s is; "
                    "left for the next scan",
                    where,
                )
                continue
            not_scanned = len(targets) - index - 1 + still_queued
            logger.info("catch-up: %d new messages in %s", len(messages), where)
            in_dm = self._channel_types.get(channel, "") in direct_forward.DM_TYPES
            if not thread_ts and in_dm:
                left, replies_whole, done, thread_reads = await self._ingest_dm(
                    channel,
                    last_ts,
                    messages,
                    budget,
                    until=until,
                    held_threads=held_threads,
                    not_scanned=not_scanned,
                )
                reads.extend(thread_reads)
                if left is None:
                    finish(channel, "", done, False)
                    return None, whole, reads
                budget = left
                finish(channel, "", done, complete and replies_whole)
                continue
            if len(messages) > budget:
                self._log_cap(len(messages) - budget, where, not_scanned)
                await self._ingest_missed(channel, thread_ts, messages[:budget])
                last = messages[budget - 1].get("ts", "") if budget > 0 else ""
                finish(channel, thread_ts, last, False)
                return None, whole, reads
            budget -= len(messages)
            await self._ingest_missed(channel, thread_ts, messages)
            finish(channel, thread_ts, messages[-1].get("ts", ""), complete)
        return budget, whole, reads

    async def _ingest_dm(
        self,
        channel: str,
        floor: str,
        messages: list[dict],
        budget: int,
        *,
        until: str,
        held_threads: set[tuple[str, str]],
        not_scanned: int,
    ) -> tuple[int | None, bool, str, list[tuple[str, str, str]]]:
        """Ingest one DM's top-level messages, each followed by its replies.

        A message with replies newer than `floor` has them read with
        `conversations.replies` and ingested the same way, unless this scan
        reads that thread from its own position. Covers a root and a reply
        sent in one outage, and a reply under a post no forward recorded (one
        made by another process). A root older than `floor` is not read, so a
        reply under it is read only from a thread position: in a thread with
        none, it is not read (a known gap).

        The thread gets a position at its root before its replies are read: the
        channel's own position has already moved past the root, so a reply the
        cap or a failed read leaves unread is read next time from there.
        Replies count against the same budget.

        Returns the budget left, or None once the cap stopped the scan; False
        when a replies read failed; the last top-level message through which
        every message and every reply needed was read without a gap ("" for
        none), so a DM cut short is read again from no later than that; and
        how far each thread read here was read, as `_read_targets` gives it.
        """
        whole = True
        done = ""
        unbroken = True
        thread_reads: list[tuple[str, str, str]] = []
        channel_type = self._channel_types.get(channel, "")
        for index, msg in enumerate(messages):
            if budget <= 0:
                self._log_cap(len(messages) - index, channel, not_scanned)
                return None, False, done, thread_reads
            await self._ingest_missed(channel, "", [msg])
            budget -= 1
            root = msg.get("ts", "")
            if (channel, root) in held_threads or not _has_replies_after(msg, floor):
                if unbroken:
                    done = root
                continue
            self._advance_position(channel, root, root, channel_type)
            replies, ok = await self._fetch_missed(
                channel, root, floor, budget, until=until
            )
            if len(replies) > budget:
                self._log_cap(
                    len(replies) - budget,
                    f"{channel}/{root}",
                    not_scanned + (1 if index + 1 < len(messages) else 0),
                )
                await self._ingest_missed(channel, root, replies[:budget])
                if budget > 0:
                    thread_reads.append(
                        (channel, root, replies[budget - 1].get("ts", ""))
                    )
                return None, False, done, thread_reads
            budget -= len(replies)
            await self._ingest_missed(channel, root, replies)
            if ok:
                thread_reads.append((channel, root, until))
                if unbroken:
                    done = root
            else:
                whole = False
                unbroken = False
                if replies:
                    thread_reads.append((channel, root, replies[-1].get("ts", "")))
        return budget, whole, done, thread_reads

    def _catchup_targets(self) -> list[tuple[str, str, str]]:
        """Positions inside the restore window, as (channel, thread_ts, ts).

        The window is the one startup restore uses. Positions outside it are
        dropped from memory too, so the maps cannot grow for the life of the
        process.
        """
        cutoff = time.time() - DEFAULT_MAX_AGE_SECONDS
        targets: list[tuple[str, str, str]] = []
        for channel, last_ts in list(self._active_channels.items()):
            if (_event_time(last_ts) or 0) < cutoff:
                del self._active_channels[channel]
                continue
            targets.append((channel, "", last_ts))
        for key, last_ts in list(self._active_threads.items()):
            if (_event_time(last_ts) or 0) < cutoff:
                del self._active_threads[key]
                continue
            targets.append((key[0], key[1], last_ts))
        return targets

    async def _unseen_dm_targets(self, known: set[str]) -> tuple[list[str], bool]:
        """DMs and group DMs of the bot that hold no channel position.

        A conversation gets a position only once the bridge has seen a message
        in it. A colleague who opens a DM with the bot while the bridge is down
        has none, so `_catchup_targets` never names it and the message is never
        read, not even by the direct forward (ticket 290f). `_catchup` reads
        each one from its read-through (`DmReadThrough`).

        Returns the DMs not in `known` (the channel positions taken before the
        scan's first await), and whether the listing finished: False when a
        page failed, so the pass does not count as finished.

        DMs only. Reading every channel the bot is in on each reconnect is a
        Slack call per channel, most of them for chatter. Known gap, accepted:
        a reply in a room thread that holds no thread position, or a first-ever
        mention in a room the bridge holds no position for, sent while the
        bridge is down, is not read back. Known limit: nor is a reply in a DM
        thread with no thread position under a root older than where that DM
        is read from (`_ingest_dm`).
        """
        known = set(known)
        unseen: list[str] = []
        cursor = ""
        while True:
            page = {"cursor": cursor} if cursor else {}
            try:
                resp = await self._app.client.users_conversations(
                    types="im,mpim",
                    exclude_archived=True,
                    limit=CATCHUP_PAGE_SIZE,
                    **page,
                )
                rows = list(resp.get("channels") or [])
                cursor = (resp.get("response_metadata") or {}).get("next_cursor", "")
            except Exception as exc:
                # The positions already held are still read; a page listed
                # before the failure is too. The pass does not finish, so a
                # DM not listed keeps its read-through, and the next scan
                # reads it from there again.
                logger.warning("catch-up: could not list the bot's DMs: %s", exc)
                return unseen, False
            for conversation in rows:
                if not isinstance(conversation, dict):
                    continue
                channel = conversation.get("id")
                if not isinstance(channel, str) or not channel or channel in known:
                    continue
                known.add(channel)
                # History messages carry no channel_type, and the direct
                # forward needs it to know a DM is addressed to the bot.
                self._channel_types.setdefault(
                    channel, "mpim" if conversation.get("is_mpim") else "im"
                )
                unseen.append(channel)
            if not cursor:
                break
        return unseen, True

    def _unseen_floor(self) -> str | None:
        """The DM read-through's first `through`, or None to read no DM this time.

        Used once, when no read-through is on record yet; from then on it is
        the floor.

        The newest position on record: a message addressed to the bot that the
        bridge saw live recorded a position at least that new (the direct
        forward records one for every message it hands over), so nothing older
        than it is missing. Never older than the restore window, the same 24 h
        every position is held to. With nothing on record there is no sign of
        when the bridge was last up, and a fresh install must not replay a day
        of every DM, so none is read; the read-through then starts at that scan.

        A first value its file could not hold was kept in the position
        file (`SlackWatermarks.keep_unseen_seed`); it is used as it was, since
        the newest position may since have moved past what it covered.
        """
        kept = self._watermarks.unseen_seed
        if kept is not None:
            cutoff = time.time() - DEFAULT_MAX_AGE_SECONDS
            return kept if float(kept) >= cutoff else f"{cutoff:.6f}"
        candidates = [
            *self._active_channels.values(),
            *self._active_threads.values(),
        ]
        on_disk = self._watermarks.newest()
        if on_disk is not None:
            candidates.append(on_disk)
        newest: str | None = None
        newest_time = 0.0
        for ts in candidates:
            ts_time = _event_time(ts)
            if ts_time is not None and ts_time > newest_time:
                newest, newest_time = ts, ts_time
        if newest is None:
            return None
        cutoff = time.time() - DEFAULT_MAX_AGE_SECONDS
        if newest_time < cutoff:
            return f"{cutoff:.6f}"
        return newest

    async def _fetch_missed(
        self,
        channel: str,
        thread_ts: str,
        last_ts: str,
        budget: int,
        *,
        until: str | None = None,
    ) -> tuple[list[dict], bool]:
        """Messages after `last_ts`, and none after `until`, in one channel or
        thread, oldest first, and False when a call failed, so what came back
        may be short.

        Paging stops once more than `budget` messages are held: the rest is past
        the cap anyway. Both calls give the oldest page first when only `oldest`
        is set (history lists each page newest first), so what is kept is the
        oldest, and the position never passes a message nobody read.

        `until` is applied here, not sent as Slack's `latest`: only the
        `oldest`-only page order above was checked against Slack, and with
        `latest` set too a call that stops paging early could keep the newest
        messages and move the position past older unread ones. A page holding
        a message past `until` is the last one read; every later page is newer.
        """
        until_time = _event_time(until) if until else None
        messages: list[dict] = []
        complete = True
        cursor = ""
        while True:
            page = {"cursor": cursor} if cursor else {}
            try:
                if thread_ts:
                    resp = await self._app.client.conversations_replies(
                        channel=channel,
                        ts=thread_ts,
                        oldest=last_ts,
                        inclusive=False,
                        limit=CATCHUP_PAGE_SIZE,
                        **page,
                    )
                else:
                    resp = await self._app.client.conversations_history(
                        channel=channel,
                        oldest=last_ts,
                        inclusive=False,
                        limit=CATCHUP_PAGE_SIZE,
                        **page,
                    )
            except Exception as exc:
                logger.warning(
                    "catch-up: failed to fetch %s for %s: %s",
                    "replies" if thread_ts else "history",
                    f"{channel}/{thread_ts}" if thread_ts else channel,
                    exc,
                )
                code = (
                    exc.response.get("error")
                    if isinstance(exc, SlackApiError)
                    else None
                )
                if code in _CATCHUP_GONE_ERRORS:
                    # Nothing left to read, and no retry will change that:
                    # read whole, so it holds no pass open (ticket 5c26).
                    self._catchup_gone.add((channel, thread_ts))
                else:
                    complete = False
                break
            past_until = False
            for msg in resp.get("messages", []):
                # Slack returns the thread root on every replies page.
                if msg.get("ts") == thread_ts:
                    continue
                msg_time = _event_time(msg.get("ts", ""))
                if (
                    until_time is not None
                    and msg_time is not None
                    and msg_time > until_time
                ):
                    past_until = True
                    continue
                messages.append(msg)
            cursor = (resp.get("response_metadata") or {}).get("next_cursor", "")
            if not cursor or past_until or len(messages) > budget:
                break
        ordered = sorted(messages, key=lambda msg: _event_time(msg.get("ts", "")) or 0)
        return ordered, complete

    async def _ingest_missed(
        self, channel: str, thread_ts: str, messages: list[dict]
    ) -> None:
        """Ingest one conversation's missed messages, then move its position.

        The position moves past every message read: one that ran, was skipped,
        was gated, or raised. A raise is already in the failed store, so
        stopping here would only strand the messages after it, and a skip that
        left the position behind was read again by every later scan.

        A message that names another channel is dropped like the other
        replays -- this scan was authorized for `channel` only -- but its
        position still advances, or every later scan would re-read it. A
        message with no channel field is this channel's own and is filled in.
        """
        cached_type = self._channel_types.get(channel, "")
        for msg in messages:
            # Read before the fill-in below overwrites the distinction
            # between "no channel asserted" and "this channel".
            saved_channel = str(msg.get("channel") or "")
            if "channel" not in msg:
                msg["channel"] = channel
            if "channel_type" not in msg:
                msg["channel_type"] = cached_type
            ts = msg.get("ts", "")
            event_time = _event_time(ts)
            if self._is_own_post(msg):
                self._skip(False, "catch-up: our own post ts=%s", ts)
            elif f"{channel}/{ts}" in self._gated_seen:
                self._skip(False, "catch-up: gated, left to Continue ts=%s", ts)
            elif event_time is not None and (
                time.time() - event_time > DEFAULT_MAX_AGE_SECONDS
            ):
                # Replay age cap, checked here as well as by the watermark
                # window: a position restored from a manipulated or stale
                # store must not resurrect day-old instructions.
                self._skip(
                    True,
                    "catch-up: message %s/%s is older than the replay window, dropping",
                    channel,
                    ts,
                )
            elif saved_channel and saved_channel != channel:
                # Not a `continue`: the position advance below must still
                # run, or this message is re-read by every later scan.
                logger.warning(
                    "catch-up: saved event channel changed, dropping %s/%s",
                    saved_channel,
                    ts,
                )
            else:
                try:
                    await self._ingest_event(msg, replayed=True)
                except Exception as exc:
                    logger.warning("catch-up: %s/%s raised: %s", channel, ts, exc)
            if _event_time(ts) is not None:
                self._advance_position(
                    channel, thread_ts, ts, msg.get("channel_type", "")
                )

    def _is_own_post(self, msg: dict) -> bool:
        """Whether a message read back by catch-up was posted by this app.

        Catch-up only. Live delivery has Bolt's own self-event filter. Here the
        dedupe ledger and `_our_sent_timestamps` are the only guards, both roll
        over, and a job result posted by the worker's bot token never enters
        this process's ledger at all.
        """
        app_id = msg.get("app_id") or (msg.get("bot_profile") or {}).get("app_id")
        if self._app_id and app_id == self._app_id:
            return True
        if self._own_bot_id and msg.get("bot_id") == self._own_bot_id:
            return True
        return self._is_bot_token and msg.get("user") == self._user_id

    async def _replay_failed_events(self) -> None:
        """Run stored failed events again, oldest first.

        `_ingest_event` counts a repeat failure and drops an event that failed
        after it was marked processed. The store's 24-hour window drops the
        rest. A clean
        return, whether it ran a turn or skipped a duplicate, clears it.
        """
        for event in self._failed_events.pending():
            channel = event.get("channel", "")
            ts = event.get("ts", "")
            event_time = _event_time(ts)
            if event_time is not None and (
                time.time() - event_time > DEFAULT_MAX_AGE_SECONDS
            ):
                logger.info(
                    "catch-up: failed event %s/%s is older than the replay "
                    "window, dropping",
                    channel,
                    ts,
                )
                self._failed_events.discard(channel, ts)
                continue
            try:
                await self._ingest_event(event, replayed=True)
            except Exception as exc:
                logger.warning(
                    "catch-up: replay of failed event %s/%s raised: %s",
                    channel,
                    ts,
                    exc,
                )
                continue
            logger.info("catch-up: replayed failed event %s/%s", channel, ts)
            self._failed_events.discard(channel, ts)

    async def stop(self) -> None:
        # First, before any await: a scan that ends during one arms no retry.
        self._stopping = True
        retry = self._catchup_retry
        self._cancel_catchup_retry()
        if retry is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await retry
        if self._recovery_task is not None:
            self._recovery_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._recovery_task
        hello_task = self._hello_task
        if hello_task is not None and not hello_task.done():
            hello_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await hello_task
        await self._stop_slack_hooks()
        for session_id in list(self._gate_notices):
            self._cancel_gate_notice(session_id)
        for key in list(self._mention_notices):
            self._cancel_mention_notice(*key)
        if self._handler:
            await self._handler.close_async()

    # --- Sending ---

    async def send(self, chat_id: int, response: Response) -> list[Path] | None:
        response = _masked_response(response)
        route = self._sessions.get(chat_id)
        if not route:
            logger.error("No channel found for session %s", chat_id)
            return []
        channel, thread_ts = route
        if self._in_flight_reply_suppressed.get(chat_id, False):
            logger.info(
                "slack %s/%s => reply omitted for silenced sender",
                channel,
                thread_ts,
            )
            return response.attachments
        checking = await self._shared_room(channel)
        if checking is not None:
            rules, room = checking
            reason = shared_room.check(response.body, rules, room)
            if reason is not None:
                return await self._hold_reply(
                    chat_id, channel, thread_ts, response, reason
                )
            # A button label is the agent's text too. One that matches takes the
            # whole menu off the post; the reply itself still goes out.
            for label in response.suggestions:
                label_reason = shared_room.check(label, rules, room)
                if label_reason is not None:
                    logger.warning(
                        "slack %s/%s => suggestions dropped in a shared room: %s",
                        channel,
                        thread_ts,
                        label_reason,
                    )
                    response = replace(response, suggestions=[])
                    break
        if await self._holds_tap_turn(chat_id, channel):
            return await self._hold_reply(
                chat_id, channel, thread_ts, response, TAP_HOLD_REASON
            )
        if response.suggestions and not await self._shows_suggestions(channel):
            logger.info(
                "slack %s/%s => suggestions dropped outside an owner's DM",
                channel,
                thread_ts,
            )
            response = replace(response, suggestions=[])
        logger.info("slack %s/%s => %s", channel, thread_ts, logs.redact(response.body))

        messages = _reply_messages(response.body, response)
        for index, (text, blocks) in enumerate(messages, start=1):
            error = await self._post_reply_part(
                channel,
                thread_ts,
                text,
                blocks,
                index,
                len(messages),
                prompt=response.body,
            )
            if error is None:
                continue
            if error in _FALLBACK_ERRORS:
                return await self._fallback_dm(chat_id, response, channel, error)
            await self._notify_send_failure(
                channel, thread_ts, error, index, len(messages)
            )
            return []
        await self._upload_attachments(channel, thread_ts, response.attachments)
        return response.attachments

    async def _notify_send_failure(
        self, channel: str, thread_ts: str | None, error: str, index: int, total: int
    ) -> None:
        """Tell the user in-thread that the reply did not go out, and why.

        They cannot see the daemon log, and a reply that never arrives reads as
        the agent ignoring them. Naming the code is what makes the failure
        reportable instead of a mystery."""
        where = f" (part {index} of {total})" if total > 1 else ""
        note = f"_(couldn't deliver my reply{where}: `{error}`. Please report this.)_"
        try:
            resp = await self._app.client.chat_postMessage(
                channel=channel, text=note, thread_ts=thread_ts
            )
        except Exception as exc:
            logger.error("send: failed to post the failure notice: %s", exc)
            return
        if resp.get("ok"):
            self._remember_sent_timestamp(resp["ts"], channel)

    async def _post_reply_part(
        self,
        channel: str,
        thread_ts: str | None,
        text: str,
        blocks: list[dict],
        index: int,
        total: int,
        *,
        prompt: str | None = None,
    ) -> str | None:
        """Post one part of a reply. `None` means it landed; anything else is the
        error code, with the part number in the log line so a reply that stops
        half way is diagnosable from the log alone."""
        # Bind every suggestion to the full response before displaying it.
        scoped = any(b.get("type") == "actions" for b in blocks)
        if scoped:
            for block in blocks:
                if block.get("type") == "actions":
                    block["block_id"] = "cotf-menu-" + uuid4().hex
        initial = (
            [b for b in blocks if b.get("type") != "actions"] if scoped else blocks
        )
        try:
            resp = await self._app.client.chat_postMessage(
                channel=channel,
                text=text,
                blocks=initial,
                thread_ts=thread_ts,
                # A reply's links are for the user to click, not for Slack to
                # fetch; an unfurl adds noise and pushes buttons off-screen.
                unfurl_links=False,
                unfurl_media=False,
            )
        except SlackApiError as exc:
            error = exc.response.get("error", "unknown_error")
            logger.error(
                "send: slack api error %s on part %s/%s: %s", error, index, total, exc
            )
            return error
        except Exception as exc:
            # These exceptions often carry an empty str(), so name the class
            # too; "TimeoutError()" is diagnosable where "" was not.
            logger.error(
                "send: failed to post part %s/%s: %s: %r",
                index,
                total,
                type(exc).__name__,
                exc,
            )
            # Not a Slack error code, so it never matches _FALLBACK_ERRORS.
            return "transport_error"

        if resp.get("ok"):
            self._remember_sent_timestamp(resp["ts"], channel)
            if scoped:
                registered = slack_decisions.register(
                    DATA_DIR / "state",
                    self._user_id,
                    channel,
                    thread_ts,
                    resp["ts"],
                    blocks,
                    prompt or text,
                )
                if not registered:
                    return "approval_registration_failed"
                try:
                    updated = await self._app.client.chat_update(
                        channel=channel, ts=resp["ts"], text=text, blocks=blocks
                    )
                    if not updated.get("ok"):
                        return "approval_display_failed"
                except Exception:
                    return "approval_display_failed"
                # The menu is live; remember its labels server-side so a
                # tap resolves from this store, not the payload.
                self._remember_suggestion_labels(channel, resp["ts"], blocks)
            logger.debug("send: ok ts=%s", resp["ts"])
            return None
        error = resp.get("error", "unknown_error")
        logger.warning(
            "send: slack responded not ok on part %s/%s: %s", index, total, resp
        )
        return error

    async def _upload_attachments(
        self, channel: str, thread_ts: str | None, attachments: list[Path]
    ) -> None:
        """Upload outbox files into the same thread. On a per-file failure, log
        and continue so one bad file doesn't drop the rest, then post one
        in-thread heads-up so the user isn't left guessing. A missing files:write
        scope surfaces here as `missing_scope` and is shown to the user."""
        failures: list[str] = []
        for path in attachments:
            try:
                data = await asyncio.to_thread(read_attachment, path)
                resp = await self._app.client.files_upload_v2(
                    channel=channel,
                    thread_ts=thread_ts,
                    file=data,
                    filename=path.name,
                )
            except SlackApiError as exc:
                code = exc.response.get("error", "unknown_error")
                logger.error("upload: failed to send %s: %s", path.name, code)
                failures.append(f"{path.name} (`{code}`)")
                continue
            except Exception as exc:
                logger.error("upload: failed to send %s: %s", path.name, exc)
                failures.append(path.name)
                continue
            self._record_upload_ts(resp)
            logger.info("uploaded %s to %s", path.name, channel)
        if failures:
            await self._notify_upload_failure(channel, thread_ts, failures)

    async def _notify_upload_failure(
        self, channel: str, thread_ts: str | None, failures: list[str]
    ) -> None:
        """Tell the user in-thread which files couldn't be attached and why,
        since they can't see the daemon log."""
        note = "_(couldn't attach " + ", ".join(failures) + ")_"
        try:
            resp = await self._app.client.chat_postMessage(
                channel=channel, text=note, thread_ts=thread_ts
            )
        except Exception as exc:
            logger.error("upload: failed to post failure notice: %s", exc)
            return
        if resp.get("ok"):
            self._remember_sent_timestamp(resp["ts"], channel)

    def _schedule_reply_limit_warning(
        self,
        session_id: int,
        channel: str,
        thread_ts: str | None,
        sender_id: str,
    ) -> None:
        """Queue the gate notice, held back by `reply_limit_notice_seconds`.

        Deliberately not awaited by the caller: the message is already gated, and
        sitting on the delay inside `_ingest_event` would stall the events behind
        it (`_catchup` ingests serially).

        Each further gated message restarts the wait (debounce), so the quiet gap
        falls after the sender stopped typing instead of in the middle of their
        burst — a notice that lands mid-burst is read on arrival, which is the
        whole failure this delay exists to avoid. `REPLY_LIMIT_NOTICE_MAX_HOLD`
        keeps a fast talker from deferring it forever: the ceiling is set by the
        *first* gated message and survives every reschedule.
        """
        deadline = self._gate_deadlines.setdefault(
            session_id, time.monotonic() + REPLY_LIMIT_NOTICE_MAX_HOLD
        )
        self._drop_gate_task(session_id)
        self._gate_notices[session_id] = asyncio.create_task(
            self._warn_reply_limit_later(
                session_id, channel, thread_ts, sender_id, deadline
            )
        )

    def _drop_gate_task(self, session_id: int) -> None:
        """Cancel a pending notice, leaving its ceiling in place for a reschedule."""
        task = self._gate_notices.pop(session_id, None)
        if task is not None:
            task.cancel()

    def _charge_turn(self, session_id: int, sender_id: str = "") -> None:
        """Count a message as a turn, the moment it is handed to the agent.

        Charged here rather than where the reply posts, which is where it used
        to be. The reply lands when the agent finishes, so the count the gate
        read at ingest was stale by exactly the depth of the queue: with the
        limit at one, a message already running and a second one queued behind
        it both saw a count of zero, and the thread went over budget without the
        gate ever firing.

        The per-sender quota ledger is charged at the same moment, for every
        entry point that names its sender, so the button/slash/picker gate
        reads a count that includes typed turns too.
        """
        self._reply_counts[session_id] = self._reply_counts.get(session_id, 0) + 1
        if sender_id:
            now = time.monotonic()
            times = self._sender_turn_times.setdefault(sender_id, deque())
            while times and now - times[0] >= PER_SENDER_TURN_WINDOW_SECONDS:
                times.popleft()
            times.append(now)

    def _cancel_gate_notice(self, session_id: int) -> list[dict]:
        """Drop a pending notice and forget the thread's ceiling with it.

        Returns the thread's gated events, oldest first, and an empty list when
        there were none, so an async caller can take the lock off and replay
        them. Returning instead of unreacting here keeps this callable from the
        synchronous teardown paths (`stop`, `_forget_session`), where a Slack
        call can hang the loop.
        """
        self._drop_gate_task(session_id)
        self._gate_deadlines.pop(session_id, None)
        return self._gated_msgs.pop(session_id, [])

    async def _clear_gate_lock(self, gated: list[dict]) -> None:
        """Take GATED_EMOJI off a thread's gated messages.

        Only the newest one wears it, because `_mark_gated` moves the mark there
        as each message arrives, so only the newest is asked to give it up.
        """
        if not gated:
            return
        newest = gated[-1]
        await self._unreact(newest["channel"], newest["ts"], GATED_EMOJI)

    async def _mark_gated(self, session_id: int, event: dict) -> None:
        """Lock a gated message, moving the mark off the previous one.

        The whole event is kept, not just its timestamp. The Continue button
        replays these exact messages, and the event carries everything the live
        path had: the text, the files, the forwards, the channel type. Fetching
        the message back from Slack instead was tried and abandoned. Both
        `conversations.history` and `conversations.replies` return the thread's
        parent when asked for one reply (`history` omits replies altogether, and
        `replies` is oldest-first, so a `limit` of one lands on the parent), and
        the fetch bought nothing anyway: this dict is in memory, so a restart
        empties it and the tap can only resume either way.

        The list is oldest-first, which is the order the Continue button drains
        it in. One lock per thread: only the newest gated message wears
        GATED_EMOJI, so a burst leaves one mark, on the message the notice is
        about. Both reaction calls are best-effort -- `_react` and `_unreact`
        already swallow the already-reacted and not-reacted errors.
        """
        backlog = self._gated_msgs.setdefault(session_id, [])
        if any(stored.get("ts") == event.get("ts") for stored in backlog):
            # The same message arriving twice. A gated message returns before the
            # `_processed_ts` bookkeeping, so nothing else stops it: `_catchup`
            # re-reads a channel after a reconnect and hands it back. One entry
            # per message, or the button runs the same one twice.
            logger.debug("slack: gated message %s is already held", event.get("ts"))
            return
        if backlog:
            newest = backlog[-1]
            await self._unreact(newest["channel"], newest["ts"], GATED_EMOJI)
        backlog.append(event)
        # The cap is per sender, and past it the sender's own oldest goes.
        # A thread-wide cap dropped the thread's oldest, so a looping sender
        # (a bot, silenced or not) pushed everyone else's gated messages out
        # before anyone pressed Continue (ticket 1db4, a4e0 Critic r2 L4).
        sender = _gated_sender(event)
        own = [i for i, held in enumerate(backlog) if _gated_sender(held) == sender]
        if len(own) > GATED_MSG_BACKLOG_MAX:
            dropped = backlog.pop(own[0])
            logger.warning(
                "slack %s/%s: gated backlog over %d, dropped the oldest (%s) "
                "from sender %s",
                event["channel"],
                event.get("thread_ts"),
                GATED_MSG_BACKLOG_MAX,
                dropped.get("ts"),
                sender,
            )
        await self._react(event["channel"], event["ts"], GATED_EMOJI)

    async def _warn_reply_limit_later(
        self,
        session_id: int,
        channel: str,
        thread_ts: str | None,
        sender_id: str,
        deadline: float,
    ) -> None:
        try:
            hold = min(
                reply_limit_notice_seconds(),
                max(0.0, deadline - time.monotonic()),
            )
            await asyncio.sleep(hold)
        finally:
            # Deregister before posting, not after: while this task is still the
            # thread's notice, the next gated message cancels it, and a cancel
            # landing inside `chat_postMessage` aborts the request with the
            # notice half-sent. Only clean up if this task is still the thread's
            # notice — a debounce cancels us *after* the replacement is stored,
            # and popping blind would throw away that reschedule.
            if self._gate_notices.get(session_id) is asyncio.current_task():
                self._gate_notices.pop(session_id, None)
                self._gate_deadlines.pop(session_id, None)
        await self._warn_reply_limit(channel, thread_ts, sender_id)

    async def _hint_mention_required(
        self, channel: str, thread_ts: str | None, sender_id: str, event: dict
    ) -> None:
        """Say, in a thread the bot is already in, that a channel message without
        a tag is invisible to it.

        Scoped to threads with a live session because those are the ones where
        somebody is talking *to* the bot and the missing tag is a slip. Without
        that check this fires on ordinary channel chatter the bot was never part
        of. Called from inside the channel/group branch, so a DM (where no tag is
        needed) can never reach it.

        Narrowed further to people who have tagged. A thread the bot has been
        pulled into carries other conversations: two people answering each other,
        or another app posting. Those are not addressed to the bot and their
        authors never forgot anything, so nudging them is both wrong and, for an
        app, unreadable. Only an untagged message from somebody who tagged in this
        thread is a plausible slip.

        Everyone who tagged counts. Two people can be mid-conversation with the
        bot in one thread, and both can forget; the one who tagged more recently
        has no better claim to the reminder than the other. So the tagger set only
        grows.

        Each slip is told, not only the first. A reminder that gets used up leaves
        the next slip unanswered in a thread the person believes the bot is
        reading, and that thread just stalls. The delay below is what keeps the
        repeats quiet: a burst of untagged messages still collapses into one.
        That makes the delay the only cap on volume, and the cost is deliberate:
        somebody who tagged and then keeps chatting in the thread untagged is
        told after every pause.

        Posted as an ephemeral message, so only the person who forgot sees it.
        The thread stays clean for everyone else, which matters because this fires
        on a mistake and a public correction reads as the bot telling somebody off
        in front of their colleagues. The cost is real and deliberate: Slack drops
        an ephemeral message unless the recipient is active, and clears it when
        they reload, so the one who forgot *and* walked away never gets it. That
        was the case the delay below was built for. Privacy won.

        Opt-in (`slack.mention_notice_seconds`, off by default) and, when on, held
        for that many seconds rather than posted now. Each further untagged
        message restarts the wait: while they are still typing they are also
        still watching, and a notice read on arrival is one they never register.
        While it is off nothing is scheduled and no per-thread state is recorded. A tagged message cancels it outright -- somebody who got
        it right does not need telling -- so this only reaches the person who
        forgot *and* walked away, which is exactly who comes back to an unread
        thread.
        """
        delay = mention_notice_seconds()
        if delay <= 0:
            return
        session_id = _session_key(channel, thread_ts)
        if session_id not in self._sessions:
            return
        if sender_id not in self._mention_taggers.get(session_id, frozenset()):
            logger.debug(
                "mention notice: %s did not tag in %s/%s, staying quiet",
                sender_id,
                channel,
                thread_ts,
            )
            return
        self._hold_untagged(session_id, sender_id, event)
        self._cancel_mention_notice(session_id, sender_id)
        self._mention_notices[(session_id, sender_id)] = asyncio.create_task(
            self._notice_mention_later(session_id, channel, thread_ts, sender_id, delay)
        )

    def _hold_untagged(self, session_id: int, user: str, event: dict) -> None:
        """Keep an untagged message so the notice's button can replay it.

        Deduplicated by `ts` for the reason `_mark_gated` gives: a skipped message
        is never marked processed, so `_catchup` can hand it back after a
        reconnect, and one entry per message stops the button running it twice.
        """
        backlog = self._untagged_msgs.setdefault((session_id, user), [])
        if any(stored.get("ts") == event.get("ts") for stored in backlog):
            logger.debug("slack: untagged message %s is already held", event.get("ts"))
            return
        backlog.append(event)
        self._backlog_held_at[
            (str(event.get("channel", "")), str(event.get("ts", "")))
        ] = time.monotonic()
        if len(backlog) > GATED_MSG_BACKLOG_MAX:
            dropped = backlog.pop(0)
            logger.warning(
                "slack %s/%s: untagged backlog over %d, dropped the oldest (%s)",
                event.get("channel"),
                event.get("thread_ts"),
                GATED_MSG_BACKLOG_MAX,
                dropped.get("ts"),
            )

    def _cancel_mention_notice(self, session_id: int, user: str) -> None:
        """Drop one person's notice in one thread, if it has not fired yet."""
        task = self._mention_notices.pop((session_id, user), None)
        if task is not None:
            task.cancel()

    def _cancel_thread_mention_notices(self, session_id: int) -> None:
        """Drop every pending notice in a thread, whoever each was for. For the
        cases where the thread itself is going away, not a correction by one
        person."""
        for key in [key for key in self._mention_notices if key[0] == session_id]:
            self._cancel_mention_notice(*key)

    async def _notice_mention_later(
        self,
        session_id: int,
        channel: str,
        thread_ts: str | None,
        sender_id: str,
        delay: float,
    ) -> None:
        # Read at schedule time and carried in, so switching the notice off does
        # not leave a task that wakes minutes later and posts anyway.
        try:
            await asyncio.sleep(delay)
        finally:
            # Deregister before posting, for the same reason the gate notice
            # does: a cancel landing inside `chat_postMessage` aborts a half-sent
            # request. Only if this task is still this person's notice — a restart
            # cancels us *after* the replacement is stored.
            key = (session_id, sender_id)
            if self._mention_notices.get(key) is asyncio.current_task():
                self._mention_notices.pop(key, None)
        logger.info("slack %s/%s: told the thread it needs a tag", channel, thread_ts)
        # The leading `<@sender_id>` is cosmetic here, unlike on the other notices
        # where it turns a thread reply into a notification: an ephemeral message
        # has no `ts` and never enters channel history, so nothing can ping. It
        # stays because it renders as a normal mention and marks at a glance who
        # the bot is answering.
        note = (
            f"<@{sender_id}> I only see messages in a channel that tag me. "
            f"Add <@{self._user_id}> and I'll pick it up."
        )
        await self._post_ephemeral_notice(
            channel,
            thread_ts,
            sender_id,
            note,
            blocks=_mention_notice_blocks(note, channel, thread_ts),
        )

    async def _warn_reply_limit(
        self, channel: str, thread_ts: str | None, sender_id: str = ""
    ) -> None:
        """Tell the sender the thread hit the reply soft-limit, and offer a way out.

        Posted as an ephemeral message, so the thread is not notified: a thread
        reply reaches every participant, and the budget belongs to one person.
        The cost is deliberate. An ephemeral message does not badge and does not
        reach somebody who has left the thread, so a sender who walked away
        learns nothing. The lock reaction on the gated message is the only trace
        left in the thread.

        Ingest passes `user or bot_id`, so a trusted bot arrives here with its
        `B…` id and is sent an ephemeral addressed to that id (whether Slack
        delivers one to a bot id is unverified). The thread notice below is
        reached only by a caller that passes no id at all. A silenced sender
        never reaches this: ingest schedules no notice for it (ticket a4e0).
        """
        who = f"<@{sender_id}> " if sender_id else ""
        note = (
            f"{who}Hit the {reply_soft_limit()}-message limit for this thread. "
            f"Reply `{CONTINUE_COMMAND}` to keep going, or "
            f"`{CONTINUE_COMMAND} <your next message>` to continue and ask in one go."
        )
        if not sender_id:
            await self._post_notice(channel, thread_ts, note)
            return
        await self._post_ephemeral_notice(
            channel,
            thread_ts,
            sender_id,
            note,
            blocks=_reply_limit_blocks(note, channel, thread_ts),
        )

    async def _anchor_run(
        self, channel: str, thread_ts: str | None, label: str
    ) -> str | None:
        """Return the thread a command/picker run should live in.

        A message shortcut already carries a thread, so reuse it. A slash
        command / bare picker has none, so post a real anchor message and thread
        the run under it — that both contains the run and gives the progress
        status a thread to attach to (setStatus is thread-scoped). Falls back to
        channel-root (no status) if the anchor post fails.
        """
        if thread_ts:
            return thread_ts
        return await self._post_anchor(channel, label)

    async def _post_anchor(self, channel: str, text: str) -> str | None:
        text = _masked_text(text)
        try:
            resp = await self._app.client.chat_postMessage(channel=channel, text=text)
        except Exception as exc:
            logger.error("anchor: failed to post %r: %s", text, exc)
            return None
        if resp.get("ok"):
            ts = resp["ts"]
            self._remember_sent_timestamp(ts, channel)
            return ts
        return None

    def _read_unfinished_jobs(self) -> list[QueueRow]:
        """What is queued or running, or [] if the queue cannot say.

        A listing is a courtesy: the queue lives on a filesystem (or, for
        another adapter, across a network) that a chat turn has no business
        failing over, so a read error degrades to "nothing to show" and is
        logged. The limit is asked for before filtering, so a busy queue can
        still fill a channel's page.
        """
        if self._job_queue is None:
            return []
        try:
            return self._job_queue.list_unfinished(JOB_LIST_LIMIT * 4)
        except Exception as exc:
            logger.warning("slack: could not read the job queue: %s", exc)
            return []

    async def _post_notice(
        self, channel: str, thread_ts: str | None, text: str
    ) -> bool:
        """Post a short notice into the thread; False when the call failed.

        Control-command acknowledgements, and the gate notice when its sender is
        a trusted bot with no user id to address an ephemeral message to.

        Records the ts so a user-token deploy doesn't re-ingest our own notice
        as an inbound message (same echo guard as send/_warn_reply_limit)."""
        text = _masked_text(text)
        try:
            resp = await self._app.client.chat_postMessage(
                channel=channel, text=text, thread_ts=thread_ts
            )
        except Exception as exc:
            logger.error("post_notice: failed to post %r: %s", text, exc)
            return False
        if resp.get("ok"):
            self._remember_sent_timestamp(resp["ts"], channel)
        return True

    async def _post_ephemeral_notice(
        self,
        channel: str,
        thread_ts: str | None,
        user: str,
        text: str,
        blocks: list[dict] | None = None,
    ) -> None:
        """Post a notice only `user` can see.

        No echo-guard bookkeeping, unlike `_post_notice`: an ephemeral message has
        no `ts` to record and Slack never delivers it back as an inbound event, so
        there is nothing a user-token deploy could re-ingest.

        `text` is required even when `blocks` carries the real content: it is what
        a client that cannot render blocks shows, and what a screen reader reads.
        """
        text = _masked_text(text)
        try:
            await self._app.client.chat_postEphemeral(
                channel=channel,
                user=user,
                text=text,
                blocks=blocks,
                thread_ts=thread_ts,
            )
        except Exception as exc:
            logger.error("post_ephemeral_notice: failed to post %r: %s", text, exc)

    async def send_progress(self, chat_id: int, text: str) -> None:
        """Append one chunk of the turn's progress to its message in the thread.

        The first call posts the message and later calls edit it with everything
        it already held plus the new chunk, so a long turn leaves behind a
        timeline of itself rather than a snapshot of its last moment or one
        message per gap. A chunk that no longer fits starts a new message and
        carries only itself, and so does an edit that fails (the message is gone,
        or Slack refuses the edit). Later calls append to the newest message.

        Its own `chat_postMessage` rather than `send()`, for two reasons that are
        both about not spending the user's allowance: a progress line is a context
        block, not a reply with a stats footer; and `send` is the tail of a turn,
        so routing progress through it would put narration and the answer on the
        same path for no gain. The budget is charged at dispatch instead, where a
        message becomes a turn, and a progress line is not one.

        A 1:1 DM that only an owner can read, and nowhere else. That exemption
        from the reply budget is one reason — in a channel, nothing at all would
        cap how much narration a heavy turn pushes at people who are not in the
        conversation. The other is who can read the room: narration is the
        agent's text before the final reply is checked, so in a room a non-owner
        can read (a group DM, a colleague's DM with the bot) it would leak what
        the reply would be held for. That check is on the room's membership
        itself, not on the hold names and patterns, so it is stricter than the
        final reply's: with no hold rules configured, a colleague's DM still gets
        no progress. Without `slack.owner_senders` every human counts as a
        non-owner, so progress posts nowhere at all; that is intended (fail
        closed). Each skip logs one INFO line saying why.

        Records the ts for the same reason every other post here does — under a
        user token our own message comes back as an event, and `_catchup` re-reads
        it after a reconnect without passing Bolt's self-event filter at all.
        """
        route = self._sessions.get(chat_id)
        if not route:
            logger.debug("progress: no channel for session %s", chat_id)
            return
        channel, thread_ts = route
        if self._in_flight_reply_suppressed.get(chat_id, False):
            logger.debug("progress: omitted for silenced sender in %s", channel)
            return
        # Async, after the sync guards, so a cheap sync check never pays for a
        # lookup. `_channel_type` is cache-first and returns "" when
        # conversations_info fails — "" is not in the set, so a failed lookup
        # means no post. Fail-closed on purpose: a missed progress line costs one
        # silent turn, a wrong one puts narration in a team channel.
        if await self._channel_type(channel) not in _INTERIM_CHANNEL_TYPES:
            logger.info("progress: omitted in %s: not a 1:1 DM", channel)
            return
        # Then who can read the room, from its membership alone. Not
        # `_shared_room`, which answers None whenever no hold rules are set,
        # before it looks at the room: narration is not checked text, so it must
        # not post where a non-owner can read, rules or no rules. `is_shared`
        # fails toward shared, and without an owner list every human is a
        # non-owner, so then nothing posts. After the type check on purpose, so
        # the cheap check runs first.
        if await self._rooms.is_shared(channel):
            logger.info("progress: omitted in %s: readable by a non-owner", channel)
            return
        text = _masked_text(text)
        logger.info("slack %s/%s ~> %s", channel, thread_ts, logs.redact(text))
        chunk = _fit_progress_chunk(f"{INTERIM_PREFIX} {to_mrkdwn(text)}")
        messages = self._progress_messages.get(chat_id)
        if messages:
            edit_channel, edit_ts, body = messages[-1]
            grown = f"{body}\n{chunk}"
            if not _progress_fits(grown):
                logger.info("progress: message is full, starting a new one")
            else:
                try:
                    await self._app.client.chat_update(
                        channel=edit_channel,
                        ts=edit_ts,
                        text=grown,
                        blocks=_progress_blocks(grown),
                    )
                    messages[-1] = (edit_channel, edit_ts, grown)
                    return
                except Exception as exc:
                    logger.warning(
                        "progress: could not edit %s, posting a new message: %s",
                        edit_ts,
                        exc,
                    )
        try:
            resp = await self._app.client.chat_postMessage(
                channel=channel,
                text=chunk,
                blocks=_progress_blocks(chunk),
                thread_ts=thread_ts,
            )
        except Exception as exc:
            logger.error("progress: failed to post: %s", exc)
            return
        if resp.get("ok"):
            self._remember_sent_timestamp(resp["ts"], channel)
            tracked = self._progress_messages.setdefault(chat_id, [])
            tracked.append((channel, resp["ts"], chunk))
            # Bound the in-memory timeline (D09): only the newest message
            # is ever edited, so older entries are pure retention.
            del tracked[:-MAX_REPLY_MESSAGES]

    async def end_progress(self, chat_id: int, *, succeeded: bool) -> None:
        """Forget the turn's progress messages, and leave them in the thread.

        Kept whatever the outcome, `succeeded` included. They were deleted on a
        successful turn while each one was a snapshot of the turn's last moment,
        which the reply then said better. They are now a timeline of how the turn
        reached that reply — which tools ran, what was retried, where a long turn
        spent its time — and the reply says none of that. Deleting it would throw
        away the only record anybody outside the host can read.

        With `slack.progress_end_label` on, the newest message also gets a last
        line saying how the turn ended. Without it, a timeline whose last line is
        "Running for" reads as a turn that is still running.
        """
        messages = self._progress_messages.pop(chat_id, None)
        if not messages:
            return
        if settings.get("SLACK_PROGRESS_END_LABEL").strip().lower() not in _TRUTHY:
            return
        channel, ts, body = messages[-1]
        label = "✓ Completed" if succeeded else "■ Stopped"
        closed = f"{body}\n{label}"
        if not _progress_fits(closed):
            logger.info("progress: message is full, leaving %s without a label", ts)
            return
        try:
            await self._app.client.chat_update(
                channel=channel, ts=ts, text=closed, blocks=_progress_blocks(closed)
            )
        except Exception as exc:
            logger.warning("progress: could not label %s: %s", ts, exc)

    def _record_upload_ts(self, resp: AsyncSlackResponse) -> None:
        """Record the ts of file-share messages we just posted so our own upload
        isn't re-ingested as an inbound message."""
        for f in resp.get("files") or []:
            for visibility in (f.get("shares") or {}).values():
                for share_channel, share_list in visibility.items():
                    for share in share_list:
                        ts = share.get("ts")
                        if ts:
                            self._remember_sent_timestamp(ts, share_channel)

    async def send_typing(self, chat_id: int) -> None:
        """Live progress tick. The orchestrator calls this every ~4s while a
        turn runs; repurpose it to refresh the bot status with a rotating verb
        and elapsed seconds, so a long turn visibly stays alive."""
        start = self._status_started.get(chat_id)
        seq = self._status_verbs.get(chat_id)
        if start is None or not seq:
            return
        elapsed = int(time.monotonic() - start)
        verb = seq[(elapsed // STATUS_VERB_ROTATE_SECS) % len(seq)]
        await self._set_status(chat_id, f"is {verb}… ({elapsed}s)")

    async def notify_queued(self, chat_id: int, position: int) -> None:
        """React with hourglass on the most recently ingested message."""
        pending = self._pending_msg.get(chat_id)
        if not pending:
            logger.debug("notify_queued: no pending msg for chat_id=%s", chat_id)
            return
        channel, ts = pending[-1]
        await self._react(channel, ts, QUEUED_EMOJI)

    async def retire_failed_turn(self, chat_id: int, route: dict) -> None:
        """Do not let an early intake failure consume the next message's marker."""
        channel, message_ts = route.get("channel"), route.get("message_ts")
        if not isinstance(channel, str) or not isinstance(message_ts, str):
            return
        target = (channel, message_ts)
        pending = self._pending_msg.get(chat_id)
        suppressed = self._pending_reply_suppressed.get(chat_id)
        if pending:
            while target in pending:
                index = pending.index(target)
                del pending[index]
                if suppressed is not None and index < len(suppressed):
                    del suppressed[index]
        # A retired tap keeps its `_tap_turns` mark (one count, rare): only
        # another tap on the same spent menu could carry the same key.
        if self._in_flight.get(chat_id) == target:
            await self.notify_complete(chat_id)
            return
        # A retired message never starts, so nothing else clears its waiting marks.
        await self._unreact(channel, message_ts, QUEUED_EMOJI)
        await self._unreact(channel, message_ts, INTERRUPTED_EMOJI)

    async def notify_nudge(self, chat_id: int, source: SourceEvent | None) -> None:
        """Post a fixed notice in the parked turn's own thread, never its text.

        A turn with no source event (a suggestion tap, a gated or untagged
        replay, a journal entry from before source events) still gets the
        notice, in the thread the journal restored, but without a link.
        """
        target = self._nudge_target(chat_id, source)
        if target is None:
            return
        channel, thread = target
        body = nudge_notice()
        link = await self._original_link(source) if source is not None else None
        if link:
            body += f" <{link}|Original request>"
        # Do not fall back to another conversation if the thread is unavailable.
        receipt = await self._app.client.chat_postMessage(
            channel=channel,
            thread_ts=thread,
            text=body,
            unfurl_links=False,
            unfurl_media=False,
        )
        self._remember_sent_timestamp(receipt["ts"])

    def _nudge_target(
        self, chat_id: int, source: SourceEvent | None
    ) -> tuple[str, str] | None:
        """The (channel, thread) a parked-turn notice may go to, or None.

        The restored session must hash back to this chat, so a corrupt or
        swapped journal route cannot aim the notice at another conversation.
        A source event must name that same thread. Silent and blocked senders
        get nothing, because a notice is a reply they did not ask for.
        """
        route = self._sessions.get(chat_id)
        if route is None:
            return None
        channel, thread = route
        if (
            not isinstance(thread, str)
            or not re.fullmatch(r"[CDG][A-Z0-9]+", channel)
            or not re.fullmatch(r"[0-9]+\.[0-9]+", thread)
            or _session_key(channel, thread) != chat_id
        ):
            return None
        if source is None:
            senders = {self._session_sender_ids.get(chat_id, "")}
        elif (
            source.platform != "slack"
            or not (source.user or source.bot_id)
            or (source.channel_id, source.thread_ts) != route
            or not re.fullmatch(r"[0-9]+\.[0-9]+", source.ts)
        ):
            return None
        else:
            senders = {source.user, source.bot_id}
        if (senders - {""}) & (self._silent_sender_ids | self._blocked_senders):
            return None
        return channel, thread

    async def _original_link(self, source: SourceEvent) -> str | None:
        """A permalink to the message that asked, only if it is exactly that."""
        try:
            result = await self._app.client.chat_getPermalink(
                channel=source.channel_id, message_ts=source.ts
            )
            link = result.get("permalink")
        except Exception:
            # A failed lookup must never put the exception or prompt in Slack.
            logger.warning("slack: no permalink for a parked turn's source message")
            return None
        channel, thread = source.channel_id, source.thread_ts
        stamp = source.ts.replace(".", "")
        if isinstance(link, str) and re.fullmatch(
            rf"https://[a-z0-9-]+\.slack\.com/archives/{channel}/p{stamp}"
            rf"(?:\?thread_ts={re.escape(thread)}&cid={channel})?",
            link,
        ):
            return link
        return None

    async def notify_interrupted(
        self, chat_id: int, *, running: bool, queued: int
    ) -> None:
        """Mark the affected messages as interrupted, and say nothing.

        A stop no longer costs anybody an answer: every pending turn is journaled
        and resumes on the next start. So prose here would be the daemon narrating
        its own lifecycle, and it would do it once per stop -- twice if you press
        `r`, which is a stop and a start.

        The reaction says it in the vocabulary this thread already speaks, with its
        own glyph: `QUEUED_EMOJI` already means "waiting behind other work", so
        reusing it here would make a restart indistinguishable from a queue. The
        resume clears this one and moves the message to `RUNNING_EMOJI` by itself.

        A turn with no message behind it (a slash command, the picker) has nothing
        to react to, and falls back to the base class's line.
        """
        targets: list[tuple[str, str]] = []
        in_flight = self._in_flight.get(chat_id)
        if in_flight is not None:
            targets.append(in_flight)
        targets.extend(self._pending_msg.get(chat_id) or ())
        if not targets:
            await super().notify_interrupted(chat_id, running=running, queued=queued)
            return
        for channel, ts in targets:
            await self._unreact(channel, ts, RUNNING_EMOJI)
            await self._react(channel, ts, INTERRUPTED_EMOJI)

    async def notify_start(self, chat_id: int, *, message: str | None = None) -> None:
        """Start the live status, then (for message-driven turns) flip the
        hourglass reaction to eyes and take that message's silenced mark.

        The status runs for every path: slash commands and picker runs have no
        pending reaction message but still get a status via their session's
        thread, so it must not sit behind the pending-msg guard.

        `message` says which pending message this turn answers, by the
        reference it was dispatched with. "" means none, and the turn takes
        nothing: before this, every turn took the head of the queue, so a turn
        that answered no message (the compaction queued ahead of one, a slash
        command queued before one) took that message's reaction and its
        silenced mark, and the silenced sender's own reply then went out
        (ticket a4e0). None is a caller that did not say, and keeps the old
        head-of-queue pairing; the orchestrator always says.
        """
        self._status_started[chat_id] = time.monotonic()
        # Shuffle the verb order once here; ticks walk it by elapsed time.
        seq = [v.lower() for v in random.sample(SPINNER_VERBS, len(SPINNER_VERBS))]
        self._status_verbs[chat_id] = seq
        await self._set_status(chat_id, f"is {seq[0]}…")
        if message == "":
            logger.debug("notify_start: chat_id=%s turn answers no message", chat_id)
            return
        # The reference carries the silenced mark (`_message_ref`), so it holds
        # even when the pending entry is gone: a thread evicted past the
        # session cap drops its queue, and the turn still starts (ticket 1db4).
        ref_silenced = _ref_is_silenced(message)
        pending = self._pending_msg.get(chat_id)
        index = self._pending_index(pending, message)
        if pending is None or index is None:
            # Warning, not debug: a turn that names a message should find it,
            # and only a lost entry costs somebody their :eyes:. At debug it
            # left no trace at all, which is what made a dropped reaction
            # impossible to tell from a Slack API failure.
            logger.warning(
                "notify_start: no pending reaction msg for chat_id=%s", chat_id
            )
            self._in_flight_reply_suppressed[chat_id] = ref_silenced
            return
        channel, ts = pending[index]
        del pending[index]
        suppressed_queue = self._pending_reply_suppressed.get(chat_id)
        suppress_reply = ref_silenced
        if suppressed_queue is not None and index < len(suppressed_queue):
            # Either mark withholds, as in `route_for`: fail closed when the
            # two disagree (ticket 1db4, Critic r1 LOW-3).
            suppress_reply = ref_silenced or suppressed_queue[index]
            del suppressed_queue[index]
        if suppressed_queue is not None and not suppressed_queue:
            self._pending_reply_suppressed.pop(chat_id, None)
        # Before any await, so nothing this turn sends can run unmarked.
        self._in_flight[chat_id] = (channel, ts)
        self._in_flight_reply_suppressed[chat_id] = suppress_reply
        # Both waiting marks, because a turn reaching here may have been queued
        # behind other work, interrupted by a restart, or both in either order.
        await self._unreact(channel, ts, QUEUED_EMOJI)
        await self._unreact(channel, ts, INTERRUPTED_EMOJI)
        await self._react(channel, ts, RUNNING_EMOJI)

    @staticmethod
    def _pending_index(
        pending: deque[tuple[str, str]] | None, message: str | None
    ) -> int | None:
        """Where the message a turn answers sits in the pending queue.

        None for `message` is the head, the old pairing for a caller that does
        not say. A reference that is not queued is None, never the head."""
        if not pending:
            return None
        if message is None:
            return 0
        target = _ref_message(message)
        for index, (channel, ts) in enumerate(pending):
            if _message_ref(channel, ts) == target:
                return index
        return None

    async def notify_complete(self, chat_id: int) -> None:
        """Remove :eyes: from the in-flight message and clear the status."""
        self._status_started.pop(chat_id, None)
        self._status_verbs.pop(chat_id, None)
        await self._set_status(chat_id, "")
        in_flight = self._in_flight.pop(chat_id, None)
        self._in_flight_reply_suppressed.pop(chat_id, None)
        if not in_flight:
            logger.debug("notify_complete: no in-flight msg for chat_id=%s", chat_id)
            return
        self._untap(in_flight)
        channel, ts = in_flight
        await self._unreact(channel, ts, RUNNING_EMOJI)

    # --- Helpers ---

    async def _react(self, channel: str, timestamp: str, emoji: str) -> None:
        if not timestamp:
            # A restored silenced entry with no message (`restore_route`).
            return
        try:
            await self._app.client.reactions_add(
                channel=channel, timestamp=timestamp, name=emoji
            )
        except Exception as exc:
            # `already_reacted` is the normal case for a resumed turn: the eyes a
            # force-killed daemon left behind are still on the message. Logged at
            # debug so the recovery path is not noisy about working correctly.
            if "already_reacted" in str(exc):
                logger.debug("react: :%s: already on %s", emoji, timestamp)
                return
            logger.warning("react: failed to add :%s: to %s: %s", emoji, timestamp, exc)

    async def _unreact(self, channel: str, timestamp: str, emoji: str) -> None:
        """Remove a reaction. Silently ignores 'no_reaction' (it wasn't there)."""
        if not timestamp:
            return
        try:
            await self._app.client.reactions_remove(
                channel=channel, timestamp=timestamp, name=emoji
            )
        except Exception as exc:
            if "no_reaction" not in str(exc):
                logger.warning(
                    "unreact: failed to remove :%s: from %s: %s", emoji, timestamp, exc
                )

    async def _set_status(self, chat_id: int, status: str) -> None:
        """Bot-only 'is thinking…' indicator via assistant.threads.setStatus.

        No-op under a user token (the method is bot-only) and when the session
        has no thread to attach to. Guarded: if Slack rejects it (e.g. the
        thread isn't an assistant thread), it degrades silently to the emoji
        reaction that's already shown. Pass "" to clear.
        """
        if not self._is_bot_token:
            return
        route = self._sessions.get(chat_id)
        if not route:
            return
        channel, thread_ts = route
        if not thread_ts:
            return
        try:
            await self._app.client.assistant_threads_setStatus(
                channel_id=channel, thread_ts=thread_ts, status=status
            )
        except Exception as exc:
            logger.warning(
                "set_status: %r not applied (%s/%s): %s",
                status,
                channel,
                thread_ts,
                exc,
            )

    async def _open_dm_channel(self, user_id: str) -> str | None:
        """Resolve a user_id to their IM channel id. Cached after first call."""
        cached = self._dm_channels.get(user_id)
        if cached:
            return cached
        try:
            dm = await self._app.client.conversations_open(users=user_id)
        except Exception as exc:
            logger.error("open_dm: cannot open DM with %s: %s", user_id, exc)
            return None
        channel_id = dm["channel"]["id"]
        self._dm_channels[user_id] = channel_id
        return channel_id

    async def _fallback_dm(
        self, chat_id: int, response: Response, channel: str, error: str
    ) -> list[Path]:
        """Deliver a response via DM when the original channel post fails.
        Returns the attachments actually handed off (empty if the DM failed)."""
        sender_id = self._session_sender_ids.get(chat_id)
        if not sender_id:
            logger.warning(
                "fallback_dm: no sender_id for session %s, response lost", chat_id
            )
            return []
        dm_channel = await self._open_dm_channel(sender_id)
        if not dm_channel:
            return []

        prefix = (
            f"_(I couldn't post my reply in <#{channel}>: `{error}`. "
            f"Here it is via DM instead.)_\n\n"
        )
        body = prefix + response.body
        if not await self._post_to_dm(
            dm_channel, body, response, "fallback_dm", sender_id
        ):
            return []
        await self._upload_attachments(dm_channel, None, response.attachments)
        logger.info(
            "fallback_dm: delivered response to %s for session %s", sender_id, chat_id
        )
        return response.attachments

    async def _post_to_dm(
        self, dm_channel: str, body: str, response: Response, tag: str, who: str
    ) -> bool:
        """Post `body` into a DM as a reply would be posted. False if any part
        failed, which leaves the rest unsent. `tag` and `who` name the caller and
        the recipient in the log line."""
        for text, blocks in _reply_messages(body, response):
            # A fallback DM has a different audience and no approval context.
            blocks = [b for b in blocks if b.get("type") != "actions"]
            try:
                resp = await self._app.client.chat_postMessage(
                    channel=dm_channel,
                    text=text,
                    blocks=blocks,
                    unfurl_links=False,
                    unfurl_media=False,
                )
            except Exception as exc:
                logger.error("%s: DM to %s failed: %s", tag, who, exc)
                return False
            if not resp.get("ok"):
                logger.error("%s: DM post failed for %s: %s", tag, who, resp)
                return False
            self._remember_sent_timestamp(resp["ts"], dm_channel)
        return True

    # --- Shared rooms: what a reply may say where others can read it ---

    def _hold_rules(self) -> shared_room.HoldRules:
        return hold_rules_from_settings()

    def _owner_ids(self) -> frozenset[str]:
        """The owners whose rooms are private to them. Empty without an owner
        list, which makes every room with a human in it shared."""
        if not self._owner_list_in_force:
            return frozenset()
        return frozenset(self._owner_sender_ids)

    async def _holds_tap_turn(self, chat_id: int, channel: str) -> bool:
        """Whether the turn in flight was started by a tap in a room someone
        besides an owner can read, so its reply must not post there.

        A tap is one press on text the agent wrote: whatever the turn it starts
        says, it is not the owner's word to the people in the room. Independent of
        the hold names and patterns, but only with `slack.owner_senders` set:
        without it every room with a human counts as shared and there is no
        owner DM to hold into, so nothing configured holds nothing."""
        in_flight = self._in_flight.get(chat_id)
        if in_flight is None or not self._tap_turns[in_flight]:
            return False
        if not self._owner_list_in_force:
            return False
        return await self._rooms.is_shared(channel)

    def _untap(self, key: tuple[str, str]) -> None:
        """Drop one tap mark on `key`; the key goes when its last mark does."""
        if self._tap_turns[key] > 1:
            self._tap_turns[key] -= 1
        else:
            self._tap_turns.pop(key, None)

    async def _shows_suggestions(self, channel: str) -> bool:
        """Whether a reply into `channel` may carry suggestion buttons.

        A tap sends the button's label as the next turn, so a button is a one-press
        approval of text the agent wrote. With `slack.owner_senders` set, buttons
        render only in an owner's 1:1 DM with the bot, the same DM a held reply
        goes to; a list that yields no DM renders them nowhere. With no list, every
        room keeps them, as before."""
        if not self._owner_list_in_force:
            return True
        return channel in await self._rooms.owner_dm_channels()

    async def _shared_room(
        self, channel: str
    ) -> tuple[shared_room.HoldRules, shared_room.RoomFacts] | None:
        """The rules and facts for checking a reply into `channel`, or None when
        nothing needs checking (no rules, or only an owner can read it).

        Membership is read here rather than taken from the session: a colleague
        added after the thread began is a reader of this reply."""
        rules = self._hold_rules()
        if not rules.enabled:
            return None
        room = await self._rooms.facts(channel)
        if room is None:
            return None
        return rules, room

    async def _hold_reply(
        self,
        chat_id: int,
        channel: str,
        thread_ts: str | None,
        response: Response,
        reason: str,
    ) -> list[Path]:
        """Post the fixed line in the room; send the reply to the owners' DM.

        The room gets the line as plain text: no footer and no suggestion
        buttons, since a button label is the agent's text too. Returns the
        attachments handed to an owner, so the outbox archives only what landed.
        """
        logger.warning(
            "slack %s/%s => held from a shared room: %s", channel, thread_ts, reason
        )
        try:
            resp = await self._app.client.chat_postMessage(
                channel=channel, text=shared_room.HELD_REPLY, thread_ts=thread_ts
            )
        except Exception as exc:
            logger.error("shared_room: held line not posted in %s: %s", channel, exc)
        else:
            if resp.get("ok"):
                self._remember_sent_timestamp(resp["ts"], channel)
            else:
                logger.error("shared_room: held line not ok in %s: %s", channel, resp)
        label = self.session_facts(chat_id).get("conversation", channel)
        notice = shared_room.held_notice(label, reason, response.body)
        held = Response(body=notice, attachments=response.attachments)
        dm_channels = sorted(await self._rooms.owner_dm_channels())
        if not dm_channels:
            logger.error(
                "shared_room: reply held from %s has no owner DM to go to "
                "(slack.owner_senders unset or unusable); it stays in the session "
                "transcript only",
                channel,
            )
            return []
        delivered = False
        for dm_channel in dm_channels:
            if await self._post_to_dm(
                dm_channel, notice, held, "shared_room", dm_channel
            ):
                await self._upload_attachments(dm_channel, None, held.attachments)
                delivered = True
        return response.attachments if delivered else []

    def _workspace_path(self, session_id: int) -> Path:
        return workspace_path(self.workspace_name(session_id), DATA_DIR)

    async def _save_files(self, session_id: int, files: list[dict]) -> list[str]:
        """Download Slack files into the workspace's `inbox/`. Returns
        '[File saved: inbox/name]' lines, relative to the workspace, which is
        the agent's cwd. Every thread of the conversation shares the inbox, so
        a name already taken gets a numeric suffix (`agent.inbox_path`).
        """
        workspace = self._workspace_path(session_id)
        token: str = self._app.client.token or ""
        lines: list[str] = []
        for f in files:
            url = f.get("url_private_download")
            name = f.get("name") or f"file_{f.get('id', 'unknown')}"
            if not url:
                logger.warning("file %s has no url_private_download, skipping", name)
                continue
            try:
                dest = inbox_path(workspace, name)
            except InboxQuotaExceeded as exc:
                logger.warning(
                    "file %s not saved for session %s: %s", name, session_id, exc
                )
                lines.append(inbox_full_line(name))
                continue
            try:
                await self._download_file(url, dest, token)
                # Stored under a safe name (`normalize_attachment_name`), so
                # the turn is told the name it was sent under as well.
                lines.append(
                    f"[File saved: {dest.relative_to(workspace)}"
                    f" (sent as {sent_attachment_name(name)})]"
                )
                logger.info("saved file %s for session %s", dest.name, session_id)
            except InboxQuotaExceeded as exc:
                # The reservation fit; the install did not (the inbox
                # filled, or the file is bigger than the headroom left).
                # Same not-saved line as a refused reservation, or the
                # agent never learns the file is missing.
                release_inbox_placeholder(dest)
                logger.warning(
                    "file %s not saved for session %s: %s", name, session_id, exc
                )
                lines.append(inbox_full_line(name))
            except Exception as exc:
                # inbox_path reserved dest with an empty placeholder; a
                # failed download must not leave a phantom upload behind.
                release_inbox_placeholder(dest)
                logger.warning("failed to download file %s: %s", name, exc)
            except BaseException:
                release_inbox_placeholder(dest)
                raise
        return lines

    @staticmethod
    async def _download_file(url: str, dest: Path, token: str) -> None:
        """Download a Slack private file, bearer token attached.

        The URL comes from the event payload, so it is pinned before any
        request: https on a Slack host only, or the bearer token would go
        wherever the payload names (and the fetch itself would be SSRF).
        Redirects are followed by hand for the same reason: aiohttp's
        automatic following re-sends headers across hosts, so each hop is
        re-checked here and the Authorization header is stripped the
        moment a hop leaves Slack's hosts. A signed CDN hand-off still
        works -- it just travels without the token. Downgrades to http
        and hops to non-public address literals are refused.
        """
        if not _is_slack_download_url(url):
            raise ValueError(f"refusing non-Slack download URL: {url!r}")
        current = url
        async with aiohttp.ClientSession() as session:
            for _hop in range(DOWNLOAD_MAX_REDIRECTS + 1):
                headers = (
                    {"Authorization": f"Bearer {token}"}
                    if _is_slack_download_url(current)
                    else {}
                )
                async with session.get(
                    current, headers=headers, allow_redirects=False
                ) as resp:
                    if resp.status in (301, 302, 303, 307, 308):
                        location = resp.headers.get("Location", "")
                        target = urljoin(current, location) if location else ""
                        if not target or not _is_public_https_url(target):
                            raise ValueError(
                                f"refusing download redirect to {target!r}"
                            )
                        current = target
                        continue
                    resp.raise_for_status()
                    content_type = resp.content_type or ""
                    if content_type.startswith("text/html"):
                        raise RuntimeError(
                            f"got HTML instead of file data (likely auth issue): {url}"
                        )
                    # aiohttp's read(n) returns whatever is buffered, not n
                    # bytes, so a single call truncates any body larger
                    # than one chunk. Drain the stream and bound the total
                    # instead.
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.content.iter_chunked(_DOWNLOAD_CHUNK):
                        total += len(chunk)
                        if total > MAX_ATTACHMENT_BYTES:
                            raise ValueError(
                                f"download exceeds {MAX_ATTACHMENT_BYTES} "
                                f"bytes: {dest.name}"
                            )
                        chunks.append(chunk)
                    data = b"".join(chunks)
                    if not data:
                        raise RuntimeError(f"empty response body: {url}")
                    write_attachment(dest, data)
                    try:
                        from claude_on_the_fly.taint import (
                            TaintRegistry,
                            taint_mode,
                        )

                        if taint_mode() != "off":
                            TaintRegistry().mark(dest, source="attachment:slack")
                    except Exception:
                        logger.exception("taint: could not mark attachment %s", dest)
                    logger.debug(
                        "downloaded %s: %d bytes, content-type=%s",
                        dest.name,
                        len(data),
                        content_type,
                    )
                    return
        raise ValueError(
            f"download exceeded {DOWNLOAD_MAX_REDIRECTS} redirects: {url!r}"
        )

    async def _resolve_message_author(self, msg: dict) -> str:
        """Best-effort author display name for a thread-replay message."""
        user_id = msg.get("user")
        if user_id:
            return await self._resolve_sender(user_id)
        return msg.get("username") or msg.get("bot_id") or "unknown"

    async def _fetch_thread_context(
        self, channel: str, thread_ts: str, current_ts: str
    ) -> str:
        """Fetch prior messages in this thread and render them as a context block.

        Called only on the first time the bot sees this session_id when the
        triggering message is a reply in an existing thread. Skips the current
        message itself and degrades to an empty string on API failure.
        """
        try:
            resp = await self._app.client.conversations_replies(
                channel=channel, ts=thread_ts, limit=50
            )
        except Exception as exc:
            logger.warning(
                "thread-context: conversations.replies failed for %s/%s: %s",
                channel,
                thread_ts,
                exc,
            )
            return ""

        messages = resp.get("messages") or []
        if not messages:
            return ""

        lines: list[str] = ["<thread_context>"]
        rendered = 0
        for msg in messages:
            msg_ts = msg.get("ts", "")
            if msg_ts == current_ts:
                continue
            author = await self._resolve_message_author(msg)
            body_parts: list[str] = []
            body = msg.get("text") or ""
            if body:
                body_parts.append(body)
            extra = _flatten_primary_content(msg)
            if extra:
                body_parts.append(extra)
            body_text = "\n".join(body_parts).strip()
            if not body_text:
                continue
            lines.append(
                f'  <message author="{author}" ts="{msg_ts}">{body_text}</message>'
            )
            rendered += 1
        if rendered == 0:
            return ""
        lines.append("</thread_context>")
        # Prior thread messages are other people's text: fence them as
        # untrusted so a forged instruction inside cannot pose as operator
        # text (P1-5). Sanitizing/masking happens inside wrap_untrusted.
        from claude_on_the_fly.output_sanitize import wrap_untrusted

        logger.info(
            "thread-context: included %d prior messages for %s/%s",
            rendered,
            channel,
            thread_ts,
        )
        return wrap_untrusted("\n".join(lines), "slack:thread-context")

    async def _resolve_sender(self, user_id: str) -> str:
        """Look up Slack user ID to display name. Cached on success only."""
        if user_id not in self._user_name_cache:
            try:
                info = await self._app.client.users_info(user=user_id)
                self._user_name_cache[user_id] = info["user"]["name"]
            except Exception as exc:
                logger.warning("Failed to resolve Slack user %s: %s", user_id, exc)
                return user_id
        return self._user_name_cache[user_id]

    async def _is_live_person(self, user_id: str) -> bool:
        """True when `user_id` is an active account that is not a bot.

        Cached with a lifetime, never forever: this answer is
        authorization state, and an account deactivated (or revealed
        as a bot) after its first post must stop qualifying. A failed
        lookup fails closed for the post that asked and is cached
        briefly, so an outage does not turn every app post into a
        fresh API call -- but only briefly, so recovery is prompt.
        """
        now = time.monotonic()
        cached = self._human_user_cache.get(user_id)
        if cached is not None and cached[1] > now:
            return cached[0]
        try:
            info = await self._app.client.users_info(user=user_id)
            user = info["user"]
        except Exception as exc:
            logger.warning(
                "slack: cannot tell whether %s is a person, dropping its app post: %s",
                user_id,
                exc,
            )
            self._human_user_cache[user_id] = (
                False,
                now + LIVE_PERSON_FAILURE_TTL_SECONDS,
            )
            return False
        live = not user.get("is_bot") and not user.get("deleted")
        ttl = LIVE_PERSON_TTL_SECONDS if live else LIVE_PERSON_NEGATIVE_TTL_SECONDS
        self._human_user_cache[user_id] = (live, now + ttl)
        return live

    async def _identify_session(
        self,
        session_id: int,
        event: dict,
        channel: str,
        channel_type: str,
        thread_ts: str,
        bot_id: str,
        is_trusted_bot: bool,
    ) -> str:
        """Resolve and cache this session's sender + workspace name. Returns the
        sender.

        `workspace_name()` reads `_workspace_names`, which only
        `_resolve_session_metadata` fills in — so anything that needs the
        workspace has to come through here first. A control prefix that answers
        without it gets `slack/<session_key>`, a directory no session was ever
        created under, which is how `$compact` came to report "no session yet" on
        threads days deep in conversation.
        """
        if is_trusted_bot:
            sender = event.get("username") or bot_id or "bot"
        else:
            sender = await self._resolve_sender(event.get("user", "unknown"))
        self._sender_names[session_id] = sender
        await self._resolve_session_metadata(
            session_id,
            sender,
            bot_id if is_trusted_bot else event.get("user") or bot_id,
            channel,
            channel_type,
            thread_ts,
        )
        return sender

    async def _resolve_session_metadata(
        self,
        session_id: int,
        sender: str,
        sender_id: str | None,
        channel: str,
        channel_type: str,
        thread_ts: str,
    ) -> None:
        """Fill in the workspace, the legacy workspace, and the context.

        The workspace is the conversation's directory, keyed on a platform id: a
        DM on the sender's user id, a group DM or channel on its channel id. Ids
        rather than names because a name changes under a rename and the
        directory must not, and because a display name is somebody else's string
        to put in a path. Every thread of the conversation shares it, so the
        thread key (`_thread_keys`) is what still tells one thread's files apart.

        The legacy name is the per-thread directory this same thread was given
        before workspaces were shared, computed the way it was then so the
        orchestrator can find and fold it. `sender_id` is passed in rather than
        read from `_session_sender_ids`, which the message path fills in only
        after this runs.
        """
        if session_id in self._workspace_names:
            return

        if self._hold_rules().enabled:
            self._shared_sessions[session_id] = await self._rooms.is_shared(channel)

        # The whole thread_ts, fraction included, with the dot swapped for a
        # dash so it reads as one path segment. Truncating to the integer
        # second used to look tidier and silently collided: `_session_key`
        # hashes the full ts, so two messages in the same second are two
        # separate sessions, and both landed on one thread directory —
        # `_save_files` overwriting or cross-reading the other conversation's
        # attachments. Slack emits sub-second duplicates often enough for this
        # to be routine.
        short_ts = thread_ts.replace(".", "-") if thread_ts else "root"
        self._thread_keys[session_id] = short_ts

        if channel_type == "im":
            self._workspace_names[session_id] = f"dm/{sender_id or channel}"
            self._legacy_workspace_names[session_id] = f"dm-{sender}-{short_ts}"
            self._channel_contexts[session_id] = "dm (private)"
            self._channel_names[session_id] = ""
            return

        try:
            info = await self._app.client.conversations_info(channel=channel)
            ch = info["channel"]
            name = ch["name"]
        except Exception as exc:
            logger.warning("Failed to resolve channel %s: %s", channel, exc)
            self._workspace_names[session_id] = f"channel/{channel}"
            self._legacy_workspace_names[session_id] = f"{channel}-{short_ts}"
            self._channel_contexts[session_id] = f"channel:{channel}"
            # Still a channel, just an unnamed one: the id is the only key a
            # persona can match, and falling through to the DM branch would key it
            # on the sender instead.
            self._channel_names[session_id] = channel
            return

        self._legacy_workspace_names[session_id] = f"{name}-{short_ts}"
        if ch.get("is_mpim"):
            members = await self._resolve_mpim_members(channel)
            self._workspace_names[session_id] = f"mpim/{channel}"
            context = f"group-dm (private)\nParticipants: {', '.join(members)}"
            self._channel_contexts[session_id] = context
            self._channel_names[session_id] = ""
        else:
            self._channel_names[session_id] = name
            visibility = "private" if ch.get("is_private") else "public"
            self._workspace_names[session_id] = f"channel/{channel}"
            self._channel_contexts[session_id] = (
                f"channel:#{name} ({visibility}) id:{channel}"
            )

    async def _resolve_mpim_members(self, channel: str) -> list[str]:
        """Resolve display names of all members in a group DM."""
        try:
            resp = await self._app.client.conversations_members(channel=channel)
            member_ids = resp.get("members", [])
        except Exception as exc:
            logger.warning("Failed to list mpim members for %s: %s", channel, exc)
            return ["unknown"]
        names = []
        for uid in member_ids:
            if uid == self._user_id:
                continue
            names.append(await self._resolve_sender(uid))
        return names or ["unknown"]


def main() -> None:
    logs.disable_core_dumps()
    import argparse
    import sys

    from claude_on_the_fly import envfile, slack_manifest
    from claude_on_the_fly.heartbeat import (
        InstanceAlreadyClaimed,
        InstanceLockUnavailable,
    )
    from claude_on_the_fly.orchestrator import run
    from claude_on_the_fly.preflight import run_slack

    parser = argparse.ArgumentParser(prog="claude-slack")
    parser.add_argument(
        "--manifest",
        action="store_true",
        help="generate a Slack app manifest for this install, then exit",
    )
    parser.add_argument(
        "--mode",
        choices=slack_manifest.MODES,
        help="manifest token kind; asked interactively when omitted",
    )
    parser.add_argument("--name", help="app name as it appears in Slack")
    parser.add_argument(
        "--command",
        help="slash command to declare, e.g. /cof-yourname (bot mode only)",
    )
    parser.add_argument(
        "--out", help="write the manifest here instead of stdout (flag mode)"
    )
    parser.add_argument(
        "--migrate-workspaces",
        action="store_true",
        help="fold every old per-thread directory into its shared workspace "
        "(dry run unless --apply); stop the daemon first",
    )
    parser.add_argument(
        "--apply", action="store_true", help="with --migrate-workspaces: move"
    )
    args = parser.parse_args()

    if args.manifest:
        raise SystemExit(
            slack_manifest.generate(
                mode=args.mode, name=args.name, command=args.command, out=args.out
            )
        )

    sandbox.drop_inherited_turn_env()
    envfile.load_into_process()
    if args.migrate_workspaces:
        raise SystemExit(migrate_workspaces(apply=args.apply))
    app_token, token, user_id = run_slack()
    # Sender lists are left unset on purpose: unset means "read the config on every
    # message", which is what makes adding an allowed sender take effect without a
    # restart. preflight has already validated them and refused to start on a broken
    # one.
    # preflight's auth.test identity rides on the returned user_id (see
    # preflight.SlackIdentity): bind the frontend to that workspace and,
    # under a bot token, to the app's own bot id.
    frontend = SlackFrontend(
        app_token=app_token,
        token=token,
        user_id=str(user_id),
        team_id=getattr(user_id, "team_id", ""),
        bot_id=getattr(user_id, "bot_id", ""),
    )
    try:
        asyncio.run(run(frontend, platform="slack"))
    except (InstanceAlreadyClaimed, InstanceLockUnavailable) as exc:
        # An operator-facing refusal with its remedy in the message, not a
        # traceback. The supervisor already treats exit 2 as a clean refusal.
        sys.stderr.write(f"claude-slack: {exc}\n")
        raise SystemExit(2) from None


def _load_slack_hooks(frontend: object, kind: extensions.Kind) -> extensions.Hooks:
    """One Slack hook kind, bound to this frontend."""
    return extensions.load(
        kind, extensions.ExtensionContext(platform="slack", frontend=frontend)
    )


def _load_suggestion_hooks(frontend: object) -> extensions.Hooks:
    """`extensions.slack_suggestion`, bound to this frontend."""
    return extensions.load(
        extensions.SLACK_SUGGESTION,
        extensions.ExtensionContext(platform="slack", frontend=frontend),
    )


def migrate_workspaces(*, apply: bool) -> int:
    """`claude-slack --migrate-workspaces`: plan, print, and with `apply` move.

    The lookups need only a bearer token, so the full preflight (Socket Mode app
    token, sender lists) is not run: an operator migrating a data directory may
    do it from a host where the daemon is not configured to start.

    The token is read the way the daemon receives it, `DATA_DIR/.env` merged over
    the shell (`envfile.daemon_environment`). `main` once loaded `.env` by
    searching upward from this module's directory, so a hand-run CLI never saw
    `DATA_DIR/.env`: measured on a deployed host, the dry run
    asked for `SLACK_TOKEN` with the token sitting in `.env` beside the workspaces.
    """
    import sys

    from slack_sdk import WebClient
    from slack_sdk.errors import SlackApiError

    from claude_on_the_fly import checks, envfile, migration, settings

    _, token = checks.resolve_slack_token(
        settings.environment(envfile.daemon_environment())
    )
    if not token:
        sys.stderr.write("claude-slack: set SLACK_TOKEN to resolve names to ids\n")
        return 2
    try:
        directory = migration.SlackDirectory(WebClient(token))
    except SlackApiError as exc:
        # `token_revoked`, `missing_scope`, and the like: an operator problem
        # with its name in it, not a traceback.
        sys.stderr.write(f"claude-slack: Slack refused the lookup: {exc}\n")
        return 2
    plans = migration.plan_slack(DATA_DIR, directory)
    print(migration.render_plans(plans))
    if not apply:
        print("dry run; add --apply to move")
        return 0
    print(f"moved {migration.apply_plans(plans, DATA_DIR)} directories")
    return 0


if __name__ == "__main__":  # pragma: no cover
    main()
