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
        except (OSError, json.JSONDecodeError) as exc:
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
        """The unseen-DM marker's first value, kept here only when the marker's
        own file could not be written; None otherwise."""
        return self._unseen_seed

    def keep_unseen_seed(self, ts: str) -> None:
        """Keep the unseen-DM marker's first value in this file too.

        Called when the marker's own file could not be written. Without it, a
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

        Seeds the unseen-DM marker the first time there is none (see
        `UnseenDmMarker`); from then on that marker, not this, is where a DM
        with no position is read from.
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


class UnseenDmMarker:
    """How far catch-up has read the bot's DMs that hold no position.

    A DM or group DM gets a position only once the bridge has seen a message in
    it, so catch-up lists the bot's DMs and reads the ones with none from a
    floor (ticket 290f). This file holds that floor. `through` moves forward
    only when a pass read every DM and group DM whole, with no listing failure,
    no read failure and no cap: the ones with no position, and the ones it
    holds a position for too. A DM whose read stops short and which later
    holds no position (aged out, or evicted before a restart) is read from
    here, so this must not have moved past what that read missed. A pass that
    stops short leaves it where it was, so the next pass reads the same span
    again instead of losing it; `lower` takes it back further for a known DM
    whose position is older still.

    `dms` serves a pass that stopped short: a DM read whole in it is read next
    time from where that pass began, not from the old floor again. A finished
    pass clears it, so it holds at most the bot's DMs, and only between an
    unfinished pass and the next finished one.

    Kept apart from `SlackWatermarks` on purpose: that file is capped at 100
    entries, and an entry per DM read would push real positions out of it.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._through: str | None = None
        self._dms: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "slack unseen-DM marker: ignoring unreadable %s: %s", self._path, exc
            )
            return
        if not isinstance(raw, dict):
            logger.warning("slack unseen-DM marker: ignoring malformed %s", self._path)
            return
        through = raw.get("through")
        if isinstance(through, str) and _event_time(through) is not None:
            self._through = through
        dms = raw.get("dms")
        if isinstance(dms, dict):
            for channel, ts in dms.items():
                if (
                    isinstance(channel, str)
                    and channel
                    and isinstance(ts, str)
                    and _event_time(ts) is not None
                ):
                    self._dms[channel] = ts

    @property
    def through(self) -> str | None:
        """Where every DM with no position was last read through, or None."""
        return self._through

    def floor(self, channel: str) -> str | None:
        """The later of `through` and this DM's own read-through, or None."""
        candidates = [ts for ts in (self._through, self._dms.get(channel)) if ts]
        if not candidates:
            return None
        return max(candidates, key=lambda ts: _event_time(ts) or 0)

    def seed(self, ts: str) -> bool:
        """Set `through` when none is on record yet; never moves an existing one.

        Returns False only when it set `through` and could not write it.
        """
        if self._through is not None or _event_time(ts) is None:
            return True
        self._through = ts
        return self._save()

    def lower(self, ts: str) -> None:
        """Move `through` back to `ts` when it is newer; never forward.

        For a DM read from a position that stopped short: should that position
        later be gone, the DM is read from here, which must not be past what
        the read missed.
        """
        ts_time = _event_time(ts)
        if ts_time is None or self._through is None:
            return
        if (_event_time(self._through) or 0) <= ts_time:
            return
        self._through = ts
        self._save()

    def mark_dm(self, channel: str, ts: str) -> None:
        """One DM read whole through `ts`, in a pass that may not finish."""
        ts_time = _event_time(ts)
        if not channel or ts_time is None:
            return
        current = self._dms.get(channel)
        if current is not None and (_event_time(current) or 0) >= ts_time:
            return
        self._dms[channel] = ts
        self._save()

    def complete(self, ts: str) -> None:
        """A pass read every DM with no position: move `through` up to `ts`."""
        ts_time = _event_time(ts)
        if ts_time is None:
            return
        if self._through is None or (_event_time(self._through) or 0) < ts_time:
            self._through = ts
        through_time = _event_time(self._through) or 0
        self._dms = {
            channel: own
            for channel, own in self._dms.items()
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
                "slack unseen-DM marker: could not write %s: %s", self._path, exc
            )
            return False
        return True
