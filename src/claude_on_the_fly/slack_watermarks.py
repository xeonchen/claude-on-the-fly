"""Recent Slack conversations to scan after a daemon restart.

Socket Mode reconnects inside one process already use an in-memory channel
watermark.  A process restart used to erase that map, so the first connection
could not ask Slack for messages sent while the daemon was down.  This module
persists the same small map; it is intentionally not a workspace-wide history
index.

A conversation is a channel or one thread in it.  Slack's history call does not
return thread replies, and most traffic here is thread replies, so a thread the
daemon has answered in keeps its own entry beside its channel's.

Both dimensions are bounded.  Only the most recently active conversations are
kept, and callers only restore entries whose Slack timestamp is recent.  A long
outage therefore cannot turn startup into an unbounded burst of history calls or
stale agent turns.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Catch-up pages through every new message, so the entry count no longer bounds
# how many messages one scan ingests. MAX_CATCHUP_MESSAGES does that, and it
# stays at half the processed-event ledger's 1,000-entry cap
# (`event_dedupe.DEFAULT_CAPACITY`): a full scan cannot push out the ids that
# dedupe its own replays, and the other half is left for COTF's own posted
# timestamps and the live events that arrive during the scan. The entry count
# now bounds the Slack calls instead, at least one per entry, and thread
# entries share it with channel entries.
DEFAULT_CAPACITY = 100
MAX_CATCHUP_MESSAGES = 500
# A day, not an hour. A handler bug or a stopped daemon can last a working day
# (the 2026-10-27 incident ran ten hours), and an hour-old cutoff dropped every
# conversation from the restart scan. The message cap above still bounds the
# replay, so the wider window cannot turn into an unbounded burst.
DEFAULT_MAX_AGE_SECONDS = 24 * 3600.0


@dataclass(frozen=True)
class SlackWatermark:
    channel: str
    ts: str
    channel_type: str = ""
    # "" is the channel itself; a timestamp is one thread in it.
    thread_ts: str = ""


def _event_time(value: str) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


class SlackWatermarks:
    """A bounded, atomic file of last-processed timestamps by conversation."""

    def __init__(self, path: Path, *, capacity: int = DEFAULT_CAPACITY) -> None:
        self._path = path
        self._capacity = capacity
        self._entries: OrderedDict[tuple[str, str], SlackWatermark] = OrderedDict()
        self._unseen_seed: str | None = None
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            # ValueError covers both a JSON error and a UnicodeDecodeError: bytes
            # that are not UTF-8 raised out of here and stopped every catch-up.
            logger.warning(
                "slack watermarks: ignoring unreadable %s: %s", self._path, exc
            )
            return
        rows = raw.get("channels") if isinstance(raw, dict) else None
        if not isinstance(rows, list):
            logger.warning("slack watermarks: ignoring malformed %s", self._path)
            return
        seed = raw.get("unseen_seed")
        if isinstance(seed, str) and _event_time(seed) is not None:
            self._unseen_seed = seed
        for row in rows:
            if not isinstance(row, dict):
                continue
            channel = row.get("channel")
            event_ts = row.get("ts")
            channel_type = row.get("channel_type", "")
            # Absent in files written before thread entries existed.
            thread_ts = row.get("thread_ts", "")
            if (
                not isinstance(channel, str)
                or not channel
                or not isinstance(event_ts, str)
                or _event_time(event_ts) is None
                or not isinstance(channel_type, str)
                or not isinstance(thread_ts, str)
                or (thread_ts and _event_time(thread_ts) is None)
            ):
                continue
            key = (channel, thread_ts)
            self._entries[key] = SlackWatermark(
                channel=channel,
                ts=event_ts,
                channel_type=channel_type,
                thread_ts=thread_ts,
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)

    def record(
        self,
        channel: str,
        event_ts: str,
        channel_type: str = "",
        *,
        thread_ts: str = "",
    ) -> None:
        """Advance one conversation without ever moving its timestamp backward."""
        candidate_time = _event_time(event_ts)
        if not channel or candidate_time is None:
            return
        if thread_ts and _event_time(thread_ts) is None:
            return
        key = (channel, thread_ts)
        current = self._entries.get(key)
        if current is not None:
            current_time = _event_time(current.ts)
            if current_time is not None and candidate_time < current_time:
                event_ts = current.ts
            if not channel_type:
                channel_type = current.channel_type
        entry = SlackWatermark(channel, event_ts, channel_type, thread_ts)
        if current == entry:
            return
        self._entries[key] = entry
        self._entries.move_to_end(key)
        while len(self._entries) > self._capacity:
            self._entries.popitem(last=False)
        self._save()

    @property
    def unseen_seed(self) -> str | None:
        """The DM read-through's first `through`, kept here only when that
        file could not be written; None otherwise."""
        return self._unseen_seed

    def keep_unseen_seed(self, ts: str) -> None:
        """Keep the DM read-through's first `through` in this file too.

        Called when its own file (`DmReadThrough`) could not be written. Without it, a
        restart finds no marker and seeds it again from `newest()`, which this
        file may by then hold past a message no pass read. Every later write of
        this file carries it, so a position written past it carries it too.
        Set once; never moves.
        """
        if self._unseen_seed is not None or _event_time(ts) is None:
            return
        self._unseen_seed = ts
        self._save()

    def newest(self) -> str | None:
        """The latest timestamp on record, whatever its age, or None when empty.

        Seeds the DM read-through the first time there is none (see
        `DmReadThrough`); from then on that, not this, is where a DM with no
        position is read from.
        """
        newest: str | None = None
        newest_time = 0.0
        for entry in self._entries.values():
            entry_time = _event_time(entry.ts)
            if entry_time is not None and entry_time > newest_time:
                newest, newest_time = entry.ts, entry_time
        return newest

    def recent(
        self,
        *,
        now: float | None = None,
        max_age_seconds: float = DEFAULT_MAX_AGE_SECONDS,
    ) -> tuple[SlackWatermark, ...]:
        """Return only entries recent enough to be safe startup catch-up inputs."""
        current = time.time() if now is None else now
        cutoff = current - max_age_seconds
        return tuple(
            entry
            for entry in self._entries.values()
            if (_event_time(entry.ts) or 0) >= cutoff
        )

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_name(f"{self._path.name}.tmp")
            body: dict = {
                "channels": [asdict(entry) for entry in self._entries.values()]
            }
            if self._unseen_seed is not None:
                body["unseen_seed"] = self._unseen_seed
            tmp.write_text(json.dumps(body), encoding="utf-8")
            tmp.replace(self._path)
        except OSError as exc:
            logger.warning("slack watermarks: could not write %s: %s", self._path, exc)


def _dm_key(channel: str, thread_ts: str = "") -> str:
    """One DM's (or one DM thread's) key in `DmReadThrough`'s file. A Slack
    conversation id holds no "/"."""
    return f"{channel}/{thread_ts}" if thread_ts else channel


class DmReadThrough:
    """How far catch-up has read each of the bot's DMs and group DMs.

    A position (`SlackWatermarks`) means "seen up to here", and a live message
    moves it. That is not "read up to here": after a scan whose read of a DM
    did not happen (its fetch failed, the DM listing failed, or the cap
    stopped the scan), a live message in that DM moved its position past the
    message the outage missed, and every later scan read from there (ticket
    290f, three review rounds). So for DMs and group DMs, and for the threads
    in them, catch-up keeps this second value, and reads each from the earlier
    of the two. Only catch-up moves it, and only for a span it read whole.
    Rooms keep positions alone.

    `through` is where every DM was read through: it moves only when one scan
    read every DM and DM thread it holds a position for, and every DM the
    bot is in that holds none, whole, with no listing failure, no read failure
    and no cap. `dms` holds a DM's (or a DM thread's) own value where it
    differs, and it wins over `through`: a span one scan read whole while
    another DM's read stopped short (later than `through`), the oldest message
    a short read had read through, when `through` was first set, a DM
    position older than it (earlier than `through`), or, for a DM thread
    whose read the scan cut short, where that read began (`hold`: a held
    thread). A DM thread with an own value is read by catch-up whether or not
    it still holds a position (`threads`), so a held thread does not age out
    the way a position does. A finished pass clears `dms`, so it holds at
    most one entry per DM and DM thread the bot held a position for or is in,
    and only between a pass that stopped short and the next one that
    finishes. A held thread whose read can never succeed would keep every pass
    from finishing, and `dms` from ever clearing; so a DM or DM thread whose
    read Slack answers as gone (thread or conversation not found, bot not in
    it) counts as read whole and its own value goes (`forget`, ticket 5c26).

    The file name (`slack.unseen_dms.json`) is from when this held the floor
    for DMs with no position only; the keys `through` and `dms` are as then.
    Kept apart from `SlackWatermarks` on purpose: that file is capped at 100
    entries, and an entry per DM would push real positions out of it.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._through: str | None = None
        self._dms: dict[str, str] = {}
        self._unreadable = False
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            # ValueError covers both a JSON error and a UnicodeDecodeError:
            # bytes that are not UTF-8 raised out of here and stopped every
            # catch-up until the file was fixed (ticket 5c26).
            logger.warning(
                "slack DM read-through: ignoring unreadable %s: %s", self._path, exc
            )
            self._unreadable = True
            return
        if not isinstance(raw, dict):
            logger.warning("slack DM read-through: ignoring malformed %s", self._path)
            self._unreadable = True
            return
        through = raw.get("through")
        if isinstance(through, str) and _event_time(through) is not None:
            self._through = through
        else:
            # Every write carries `through` once catch-up has set it, so a file
            # without a usable one lost it. Seeding from the newest position
            # could then pass a span no pass read (ticket 5c26).
            logger.warning(
                "slack DM read-through: no usable `through` in %s: %r",
                self._path,
                through,
            )
            self._unreadable = True
        dms = raw.get("dms")
        if isinstance(dms, dict):
            for key, ts in dms.items():
                if (
                    isinstance(key, str)
                    and key
                    and isinstance(ts, str)
                    and _event_time(ts) is not None
                ):
                    self._dms[key] = ts

    @property
    def through(self) -> str | None:
        """Where every DM was last read through, or None before any scan."""
        return self._through

    @property
    def unreadable(self) -> bool:
        """The file was there but could not be read (not JSON, not UTF-8, not
        an object), or held no usable `through`. Its `through` is lost, so
        the first value must not come from the newest position, which a live
        message may have moved past a span no pass read."""
        return self._unreadable

    def threads(self) -> list[tuple[str, str, str]]:
        """Every DM thread holding its own value, as (channel, thread_ts, ts).

        Catch-up reads each of these whether or not it still holds a position:
        a position can be evicted before a restart, and the thread's own value
        is then the only thing left that says its read stopped short.
        """
        rows: list[tuple[str, str, str]] = []
        for key, ts in self._dms.items():
            channel, _, thread_ts = key.partition("/")
            if thread_ts:
                rows.append((channel, thread_ts, ts))
        return rows

    def hold(self, starts: list[tuple[str, str, str]]) -> None:
        """DM threads whose read the scan cut short, as (channel, thread_ts,
        where the read began). One with no own value gets that start as its
        own, so it stays a catch-up target (`threads`) after its position is
        gone; one that has an own value keeps it."""
        changed = False
        for channel, thread_ts, ts in starts:
            if not channel or not thread_ts or _event_time(ts) is None:
                continue
            key = _dm_key(channel, thread_ts)
            if key in self._dms:
                continue
            self._dms[key] = ts
            changed = True
        if changed:
            self._save()

    def floor(self, channel: str, thread_ts: str = "") -> str | None:
        """Where this DM (or DM thread) was read through: its own value when it
        has one, otherwise `through`; None before any scan."""
        return self._dms.get(_dm_key(channel, thread_ts), self._through)

    def seed(self, ts: str, held: dict[tuple[str, str], str]) -> bool:
        """Set `through` when none is on record yet; never moves an existing one.

        `held` maps each DM (or DM thread) position, as (channel, thread_ts),
        to its timestamp. One older than `ts` is not read through `ts`, so it
        keeps its own value. Returns False only when it set `through` and
        could not write it.
        """
        if self._through is not None or _event_time(ts) is None:
            return True
        self._through = ts
        ts_time = _event_time(ts) or 0
        for (channel, thread_ts), position in held.items():
            position_time = _event_time(position)
            if position_time is not None and position_time < ts_time:
                self._dms[_dm_key(channel, thread_ts)] = position
        return self._save()

    def mark(self, reads: list[tuple[str, str, str]]) -> None:
        """DMs (or DM threads) read whole through a timestamp, as
        (channel, thread_ts, ts), in a pass that did not finish. Each moves
        forward only: the read began no later than its floor."""
        changed = False
        for channel, thread_ts, ts in reads:
            ts_time = _event_time(ts)
            if not channel or ts_time is None:
                continue
            current = self.floor(channel, thread_ts)
            if current is not None and (_event_time(current) or 0) >= ts_time:
                continue
            self._dms[_dm_key(channel, thread_ts)] = ts
            changed = True
        if changed:
            self._save()

    def forget(self, gone: list[tuple[str, str]]) -> None:
        """DMs (or DM threads), as (channel, thread_ts), that Slack said are
        gone or closed to the bot. Their own values go, so they stop being
        catch-up targets (`threads`) and stop holding a pass open."""
        changed = False
        for channel, thread_ts in gone:
            if self._dms.pop(_dm_key(channel, thread_ts), None) is not None:
                changed = True
        if changed:
            self._save()

    def complete(self, ts: str) -> None:
        """A pass read every DM whole through `ts`: `through` moves up to it,
        and every DM's own value at or before it is dropped."""
        ts_time = _event_time(ts)
        if ts_time is None:
            return
        if self._through is None or (_event_time(self._through) or 0) < ts_time:
            self._through = ts
        through_time = _event_time(self._through) or 0
        self._dms = {
            key: own
            for key, own in self._dms.items()
            if (_event_time(own) or 0) > through_time
        }
        self._save()

    def _save(self) -> bool:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_name(f"{self._path.name}.tmp")
            body = {"through": self._through, "dms": self._dms}
            tmp.write_text(json.dumps(body), encoding="utf-8")
            tmp.replace(self._path)
        except OSError as exc:
            logger.warning(
                "slack DM read-through: could not write %s: %s", self._path, exc
            )
            return False
        return True
