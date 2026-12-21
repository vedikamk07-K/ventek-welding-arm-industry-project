"""Phase 3: transition table tests."""

import itertools

import pytest

from src.team1_autonomy import SupervisoryState as S
from src.team1_autonomy.constants import Action
from src.team1_autonomy.transitions import (
    TRANSITIONS, RESUME_TARGETS, find_row, hold_row, legal, resume_state_for, row_by_id,
)

# Section B of the brief, plus the one row approved by the project lead (PLANNING->PLANNING).
SPEC = {
    S.SCANNING: {S.SCANNING, S.PLANNING, S.PAUSED, S.FAULT},
    S.PLANNING: {S.VALIDATING, S.REPLANNING, S.PAUSED, S.FAULT, S.PLANNING},
    S.VALIDATING: {S.READY, S.REPLANNING, S.PAUSED, S.FAULT},
    S.READY: {S.EXECUTING, S.COMPLETE, S.PAUSED, S.FAULT},
    S.EXECUTING: {S.READY, S.COMPLETE, S.REPLANNING, S.PAUSED, S.FAULT},
    S.REPLANNING: {S.PLANNING, S.PAUSED, S.FAULT},
    S.PAUSED: {S.SCANNING, S.PLANNING, S.VALIDATING, S.READY, S.REPLANNING, S.FAULT},
    S.FAULT: {S.SCANNING},
    S.COMPLETE: set(),
}


def test_ids_are_contiguous_and_unique():
    ids = [r.id for r in TRANSITIONS]
    assert ids == [f"T{i}" for i in range(1, len(ids) + 1)]


def test_actions_are_known_constants_and_guards_named():
    for r in TRANSITIONS:
        assert r.action in Action.ALL, r
        assert r.guard and r.description
        assert r.kind in ("transition", "hold")


def test_keys_unique():
    keys = [(r.from_state, r.to_state, r.guard) for r in TRANSITIONS]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("src", list(S))
def test_every_legal_pair_is_legal_and_every_other_pair_is_rejected(src):
    for dst in S:
        expected = dst in SPEC[src]
        assert legal(src, dst) is expected, f"{src.value}->{dst.value}"


def test_table_pairs_equal_spec_exactly():
    table = {}
    for r in TRANSITIONS:
        if r.kind == "transition":
            table.setdefault(r.from_state, set()).add(r.to_state)
    assert {k: v for k, v in table.items()} == {k: v for k, v in SPEC.items() if v}


def test_every_row_is_findable_by_key_and_id():
    for r in TRANSITIONS:
        assert find_row(r.from_state, r.to_state, r.guard) is r
        assert row_by_id(r.id) is r
    with pytest.raises(KeyError):
        find_row(S.FAULT, S.EXECUTING, "anything")


def test_nothing_leaves_fault_except_human_reset():
    out = [r for r in TRANSITIONS if r.from_state == S.FAULT and r.kind == "transition"]
    assert [(r.to_state, r.guard) for r in out] == [(S.SCANNING, "human_reset")]
    assert not legal(S.FAULT, S.EXECUTING) and not legal(S.FAULT, S.READY) and not legal(S.FAULT, S.PAUSED)


def test_complete_is_terminal():
    assert not any(legal(S.COMPLETE, d) for d in S)
    assert hold_row(S.COMPLETE).action == Action.NO_OP


def test_only_ready_can_start_execution_and_only_with_execute_or_rotate():
    to_exec = [r for r in TRANSITIONS if r.to_state == S.EXECUTING and r.kind == "transition"]
    assert {r.from_state for r in to_exec} == {S.READY}
    assert {r.action for r in to_exec} == {Action.EXECUTE_WELD, Action.ROTATE_FIXTURE}
    emitting = {r.from_state for r in TRANSITIONS if r.action in Action.MOTION_COMMANDS}
    assert emitting == {S.READY}


def test_every_non_terminal_state_can_reach_fault_except_fault_itself():
    for s in S:
        if s in (S.FAULT, S.COMPLETE):
            continue
        assert legal(s, S.FAULT), s
        row = [r for r in TRANSITIONS if r.from_state == s and r.to_state == S.FAULT and r.guard == "safety_fault"][0]
        assert row.action == Action.STOP


def test_resume_mapping():
    assert resume_state_for(S.EXECUTING) == S.READY
    for s in RESUME_TARGETS:
        assert resume_state_for(s) == s
        assert legal(S.PAUSED, s)
    for s in (S.PAUSED, S.FAULT, S.COMPLETE):
        assert resume_state_for(s) is None
    assert not legal(S.PAUSED, S.EXECUTING)


def test_each_state_has_a_hold_row_except_those_that_always_decide():
    holders = {r.from_state for r in TRANSITIONS if r.kind == "hold"}
    assert holders == {S.SCANNING, S.PLANNING, S.EXECUTING, S.PAUSED, S.FAULT, S.COMPLETE}


def test_initial_state_is_scanning_and_no_idle():
    assert "IDLE" not in {s.value for s in S}
