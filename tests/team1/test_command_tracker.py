"""Phase 4: command tracker tests."""

import json
import os

import pytest

from src.team1_autonomy.command_tracker import (
    CommandStatus, CommandTracker, DuplicateDecisionId, Outcome, PendingCommandExists,
    counter_from_id, scan_log_for_counters,
)
from src.team1_autonomy.constants import Reason
from tests.team1 import helpers as h


def _issue(t, now=h.T0, timeout=60.0, action="execute_weld"):
    did, seq = t.peek_next()
    t.commit_decision(did, seq)
    t.register(did, action, "candidate_001", "traj_001", now, timeout)
    return did


def lc(did, status, msg="m"):
    return {"decision_id": did, "status": status, "message": msg}


def test_ids_and_seq_are_monotonic_and_peek_is_pure():
    t = CommandTracker()
    assert t.peek_next() == ("cmd_0001", 1)
    assert t.peek_next() == ("cmd_0001", 1)
    assert t.counter == 0 and t.seq == 0
    t.commit_decision("cmd_0001", 1)
    assert t.peek_next() == ("cmd_0002", 2)


def test_duplicate_or_skipped_ids_are_refused():
    t = CommandTracker()
    t.commit_decision("cmd_0001", 1)
    with pytest.raises(DuplicateDecisionId):
        t.commit_decision("cmd_0001", 2)
    with pytest.raises(DuplicateDecisionId):
        t.commit_decision("cmd_0003", 2)
    with pytest.raises(DuplicateDecisionId):
        t.commit_decision("cmd_0002", 5)


def test_only_one_pending_command():
    t = CommandTracker()
    _issue(t)
    with pytest.raises(PendingCommandExists):
        t.register("cmd_0099", "execute_weld", None, None, h.T0, 60.0)


def test_lifecycle_sent_accepted_in_progress_completed():
    t = CommandTracker()
    did = _issue(t)
    assert t.pending.status == CommandStatus.SENT.value
    a = t.assess(lc(did, "accepted"), h.at(1))
    assert a.outcome == Outcome.WAITING and a.observed_status == "accepted"
    t.observe(a.observed_status)
    assert t.pending.status == "accepted"
    a = t.assess(lc(did, "in_progress"), h.at(2))
    assert a.outcome == Outcome.WAITING
    t.observe(a.observed_status)
    assert t.pending.status == "in_progress"
    a = t.assess(lc(did, "completed"), h.at(3))
    assert a.outcome == Outcome.COMPLETED and a.code == Reason.COMMAND_COMPLETED
    rec = t.resolve(a.outcome)
    assert rec.status == "completed" and t.pending is None and t.timeout_count == 0


def test_failed_is_reported_and_resolved():
    t = CommandTracker()
    did = _issue(t)
    a = t.assess(lc(did, "failed", "torch fault"), h.at(1))
    assert a.outcome == Outcome.FAILED and a.message == "torch fault"
    assert t.resolve(a.outcome).status == "failed"


def test_team2_timed_out_status_counts_as_timeout():
    t = CommandTracker()
    did = _issue(t)
    a = t.assess(lc(did, "timed_out"), h.at(1))
    assert a.outcome == Outcome.TIMED_OUT
    t.resolve(a.outcome)
    assert t.timeout_count == 1


def test_elapsed_timeout_uses_injected_clock_and_decision_timeout():
    t = CommandTracker()
    did = _issue(t, timeout=10.0)
    assert t.assess(lc(did, "in_progress"), h.at(10.0)).outcome == Outcome.WAITING  # boundary: not yet
    a = t.assess(lc(did, "in_progress"), h.at(10.001))
    assert a.outcome == Outcome.TIMED_OUT and a.elapsed_s > 10.0
    # no report at all and time runs out
    assert t.assess(None, h.at(11)).outcome == Outcome.TIMED_OUT


def test_consecutive_timeouts_accumulate_and_completion_resets():
    t = CommandTracker()
    _issue(t, timeout=1.0)
    t.resolve(Outcome.TIMED_OUT)
    _issue(t, timeout=1.0)
    t.resolve(Outcome.TIMED_OUT)
    assert t.timeout_count == 2
    did = _issue(t)
    t.resolve(Outcome.COMPLETED)
    assert t.timeout_count == 0


def test_mismatched_decision_id_never_completes_the_pending_command():
    t = CommandTracker()
    did = _issue(t)
    a = t.assess(lc("cmd_9999", "completed"), h.at(1))
    assert a.outcome == Outcome.WAITING and a.id_mismatch and a.code == Reason.COMMAND_ID_MISMATCH
    a = t.assess(lc("cmd_0000", "completed"), h.at(1))
    assert a.outcome == Outcome.WAITING and a.id_mismatch
    # a failed/timed_out for another command is ignored too
    assert t.assess(lc("cmd_9999", "failed"), h.at(1)).outcome == Outcome.WAITING
    assert t.pending.decision_id == did


def test_unknown_status_fails_closed():
    t = CommandTracker()
    did = _issue(t)
    a = t.assess(lc(did, "banana"), h.at(1))
    assert a.outcome == Outcome.FAILED and a.code == Reason.COMMAND_STATUS_UNKNOWN


def test_assess_without_pending_and_cancel():
    t = CommandTracker()
    assert t.assess(lc("cmd_0001", "completed"), h.T0).outcome == Outcome.NONE_PENDING
    _issue(t)
    assert t.cancel().status == "cancelled" and t.pending is None
    assert t.cancel() is None


def test_assess_is_pure():
    t = CommandTracker()
    did = _issue(t)
    before = t.to_dict()
    t.assess(lc(did, "completed"), h.at(1))
    t.assess(lc(did, "failed"), h.at(100))
    assert t.to_dict() == before


def test_restart_never_reuses_ids_and_keeps_pending(tmp_path):
    sf = str(tmp_path / "state.json")
    t = CommandTracker(sf)
    for _ in range(3):
        did, seq = t.peek_next()
        t.commit_decision(did, seq)
    did = _issue(t, now=h.T0, timeout=60.0)  # cmd_0004 pending
    t.timeout_count = 1
    t.extra = {"hello": "world"}
    t.save()

    t2 = CommandTracker(sf)
    assert t2.load() == "loaded"
    assert t2.counter == 4 and t2.seq == 4
    assert t2.pending.decision_id == did == "cmd_0004"
    assert t2.timeout_count == 1 and t2.extra == {"hello": "world"}
    assert t2.peek_next() == ("cmd_0005", 5)


def test_log_proves_higher_counter_than_state_file(tmp_path):
    sf, lf = str(tmp_path / "state.json"), str(tmp_path / "log.jsonl")
    t = CommandTracker(sf, lf)
    t.commit_decision("cmd_0001", 1)
    t.save()  # state file knows only cmd_0001
    with open(lf, "w") as fh:
        for n in (1, 2, 3):
            fh.write(json.dumps({"kind": "decision", "decision": {"decision_id": f"cmd_{n:04d}", "seq": n}}) + "\n")
        fh.write('{"kind": "decision", "decision": {"decision_id": "cmd_00')  # torn last line
    assert scan_log_for_counters(lf) == (3, 3)
    t2 = CommandTracker(sf, lf)
    t2.load()
    assert t2.peek_next() == ("cmd_0004", 4)


def test_missing_state_with_log_is_reported_as_corrupt(tmp_path):
    lf = str(tmp_path / "log.jsonl")
    with open(lf, "w") as fh:
        fh.write(json.dumps({"kind": "decision", "decision": {"decision_id": "cmd_0007", "seq": 7}}) + "\n")
    t = CommandTracker(str(tmp_path / "missing.json"), lf)
    assert t.load() == "corrupt"
    assert t.peek_next() == ("cmd_0008", 8)


def test_corrupt_state_file_detected(tmp_path):
    sf = tmp_path / "state.json"
    sf.write_text("{not json")
    t = CommandTracker(str(sf))
    assert t.load() == "corrupt"
    assert t.pending is None


def test_save_is_atomic_and_noop_without_path(tmp_path):
    sf = str(tmp_path / "sub" / "state.json")
    t = CommandTracker(sf)
    t.save()
    assert os.path.exists(sf) and not os.path.exists(sf + ".tmp")
    CommandTracker(None).save()  # must not raise


def test_counter_from_id():
    assert counter_from_id("cmd_0042") == 42
    assert counter_from_id("cmd_") is None and counter_from_id("x") is None
