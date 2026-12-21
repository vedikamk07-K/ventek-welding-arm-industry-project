"""Command tracker: decision counter, decision seq, the single pending Team 2 command and its lifecycle.

Lifecycle: sent -> accepted -> in_progress -> completed | failed | timed_out, or cancelled.
Only execute_weld and rotate_fixture are tracked (see Action.MOTION_COMMANDS). The counter
and the pending command are persisted so a restart never reuses a decision ID and never
replays a command.

`assess()` is pure. Mutating methods are called only from SupervisorStateMachine.apply().
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Tuple

from .constants import Reason
from .validation import format_utc, parse_rfc3339

STATE_VERSION = 1
_ID_RE = re.compile(r"^cmd_(\d+)$")


class CommandStatus(str, Enum):
    SENT = "sent"
    ACCEPTED = "accepted"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class Outcome(str, Enum):
    NONE_PENDING = "none_pending"
    WAITING = "waiting"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


class DuplicateDecisionId(RuntimeError):
    """Raised if something tries to commit a decision ID that is not the next unused one."""


class PendingCommandExists(RuntimeError):
    """Raised if a second command is registered while one is unresolved."""


@dataclass
class PendingCommand:
    decision_id: str
    action: str
    joint_id: Optional[str]
    trajectory_id: Optional[str]
    issued_at: str  # ISO 8601 UTC, from the injected clock
    timeout_s: float
    status: str = CommandStatus.SENT.value
    fixture_angle_rad: Optional[float] = None


@dataclass(frozen=True)
class Assessment:
    outcome: Outcome
    code: str
    message: str
    observed_status: Optional[str] = None
    elapsed_s: Optional[float] = None
    id_mismatch: bool = False


def decision_id_for(counter: int) -> str:
    return f"cmd_{counter:04d}"


def counter_from_id(decision_id: str) -> Optional[int]:
    m = _ID_RE.match(decision_id or "")
    return int(m.group(1)) if m else None


def scan_log_for_counters(log_path: Optional[str]) -> Tuple[int, int]:
    """Highest decision counter and decision seq recorded in the JSONL log (tolerates a torn last line)."""
    max_counter = max_seq = 0
    if not log_path or not os.path.exists(log_path):
        return 0, 0
    with open(log_path, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("kind") != "decision":
                continue
            payload = rec.get("decision") or {}
            n = counter_from_id(payload.get("decision_id", ""))
            if n:
                max_counter = max(max_counter, n)
            if isinstance(payload.get("seq"), int):
                max_seq = max(max_seq, payload["seq"])
    return max_counter, max_seq


class CommandTracker:
    def __init__(self, state_file: Optional[str] = None, log_file: Optional[str] = None) -> None:
        self.state_file = state_file
        self.log_file = log_file
        self._counter = 0
        self._seq = 0
        self.pending: Optional[PendingCommand] = None
        self.timeout_count = 0
        self.extra: Dict[str, Any] = {}  # opaque, owned by the supervisor, persisted with the rest
        self.load_status = "fresh"  # fresh | loaded | corrupt

    # ---- counters -------------------------------------------------------------------------
    @property
    def counter(self) -> int:
        return self._counter

    @property
    def seq(self) -> int:
        return self._seq

    def peek_next(self) -> Tuple[str, int]:
        """(next decision_id, next decision seq) without consuming them (pure)."""
        return decision_id_for(self._counter + 1), self._seq + 1

    def commit_decision(self, decision_id: str, seq: int) -> None:
        """Consume the next ID/seq. Raises DuplicateDecisionId for anything but the next unused pair."""
        expected_id, expected_seq = self.peek_next()
        if decision_id != expected_id or seq != expected_seq:
            raise DuplicateDecisionId(
                f"cannot commit {decision_id}/seq {seq}; next unused is {expected_id}/seq {expected_seq}")
        self._counter += 1
        self._seq += 1

    # ---- pending command lifecycle --------------------------------------------------------
    def register(self, decision_id: str, action: str, joint_id: Optional[str],
                 trajectory_id: Optional[str], issued_at: dt.datetime, timeout_s: float,
                 fixture_angle_rad: Optional[float] = None) -> None:
        if self.pending is not None:
            raise PendingCommandExists(f"{self.pending.decision_id} is still unresolved")
        self.pending = PendingCommand(decision_id, action, joint_id, trajectory_id,
                                      format_utc(issued_at), float(timeout_s),
                                      CommandStatus.SENT.value, fixture_angle_rad)

    def assess(self, last_command: Optional[Mapping[str, Any]], now: dt.datetime) -> Assessment:
        """Pure: what does Team 2's last_command say about the pending command?"""
        p = self.pending
        if p is None:
            return Assessment(Outcome.NONE_PENDING, "NO_PENDING_COMMAND", "no command pending")
        elapsed = (now - parse_rfc3339(p.issued_at)).total_seconds()
        lc = last_command or {}
        cmd_id, status = lc.get("decision_id"), lc.get("status")

        if cmd_id == p.decision_id:
            if status == "completed":
                return Assessment(Outcome.COMPLETED, Reason.COMMAND_COMPLETED,
                                  f"Command {cmd_id} completed", status, elapsed)
            if status == "failed":
                return Assessment(Outcome.FAILED, Reason.COMMAND_EXECUTION_FAILED,
                                  lc.get("message") or f"Command {cmd_id} failed", status, elapsed)
            if status == "timed_out":
                return Assessment(Outcome.TIMED_OUT, Reason.COMMAND_TIMED_OUT,
                                  f"Team 2 reported {cmd_id} timed_out", status, elapsed)
            if status in ("accepted", "in_progress"):
                if elapsed > p.timeout_s:
                    return Assessment(Outcome.TIMED_OUT, Reason.COMMAND_TIMED_OUT,
                                      f"{cmd_id} still {status} after {elapsed:.1f}s > timeout_s {p.timeout_s}",
                                      status, elapsed)
                return Assessment(Outcome.WAITING, Reason.COMMAND_IN_PROGRESS,
                                  f"Command {cmd_id} is {status}", status, elapsed)
            return Assessment(Outcome.FAILED, Reason.COMMAND_STATUS_UNKNOWN,
                              f"Command {cmd_id} has unknown status {status!r}", status, elapsed)

        # decision_id mismatch (or nothing reported yet): never advance on it
        if elapsed > p.timeout_s:
            return Assessment(Outcome.TIMED_OUT, Reason.COMMAND_TIMED_OUT,
                              f"no completion for {p.decision_id} after {elapsed:.1f}s > timeout_s {p.timeout_s}",
                              status, elapsed, id_mismatch=cmd_id is not None)
        mismatch = cmd_id is not None
        msg = (f"Expected acknowledgement for {p.decision_id}, but received {cmd_id}" if mismatch
               else f"No acknowledgement for {p.decision_id} yet")
        return Assessment(Outcome.WAITING, Reason.COMMAND_ID_MISMATCH if mismatch else Reason.COMMAND_IN_PROGRESS,
                          msg, status, elapsed, id_mismatch=mismatch)

    def observe(self, observed_status: Optional[str]) -> None:
        if self.pending and observed_status in (CommandStatus.ACCEPTED.value, CommandStatus.IN_PROGRESS.value):
            self.pending.status = observed_status

    def resolve(self, outcome: Outcome) -> Optional[PendingCommand]:
        """Close the pending command with a terminal outcome and update the consecutive-timeout count."""
        p = self.pending
        if p is None:
            return None
        mapping = {Outcome.COMPLETED: CommandStatus.COMPLETED, Outcome.FAILED: CommandStatus.FAILED,
                   Outcome.TIMED_OUT: CommandStatus.TIMED_OUT}
        p.status = mapping[outcome].value
        if outcome == Outcome.TIMED_OUT:
            self.timeout_count += 1
        elif outcome == Outcome.COMPLETED:
            self.timeout_count = 0
        self.pending = None
        return p

    def cancel(self) -> Optional[PendingCommand]:
        p = self.pending
        if p is not None:
            p.status = CommandStatus.CANCELLED.value
            self.pending = None
        return p

    # ---- persistence ----------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {"version": STATE_VERSION, "counter": self._counter, "seq": self._seq,
                "pending": asdict(self.pending) if self.pending else None,
                "timeout_count": self.timeout_count, "extra": self.extra}

    def save(self) -> None:
        """Atomically persist (write temp, fsync, rename). No-op when no state_file is configured."""
        if not self.state_file:
            return
        os.makedirs(os.path.dirname(self.state_file) or ".", exist_ok=True)
        tmp = f"{self.state_file}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.state_file)

    def load(self) -> str:
        """Load the state file, then raise counters to whatever the JSONL log proves was issued.

        Returns "fresh" (no usable state), "loaded" or "corrupt" (file exists but is unreadable).
        """
        status = "fresh"
        if self.state_file and os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if data.get("version") != STATE_VERSION:
                    raise ValueError("unsupported state version")
                self._counter = int(data["counter"])
                self._seq = int(data["seq"])
                self.timeout_count = int(data.get("timeout_count", 0))
                self.pending = PendingCommand(**data["pending"]) if data.get("pending") else None
                self.extra = dict(data.get("extra") or {})
                status = "loaded"
            except (ValueError, KeyError, TypeError, OSError):
                status = "corrupt"
                self.pending = None
        log_counter, log_seq = scan_log_for_counters(self.log_file)
        self._counter = max(self._counter, log_counter)
        self._seq = max(self._seq, log_seq)
        if status == "fresh" and (log_counter or log_seq):
            status = "corrupt"  # a log exists but the state file does not: state is unknown
        self.load_status = status
        return status
