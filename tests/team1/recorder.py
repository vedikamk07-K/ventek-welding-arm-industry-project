"""Counts transition-table rows exercised via SupervisorStateMachine.apply (installed once)."""

from collections import Counter

from src.team1_autonomy.supervisor import SupervisorStateMachine

TRANSITION_HITS = Counter()       # deterministic scenario tests only
FUZZ_HITS = Counter()             # randomised property tests (kept apart so the fuzzer cannot hide a gap)
current = {"fuzz": False}

if not getattr(SupervisorStateMachine.apply, "_recording", False):
    _original_apply = SupervisorStateMachine.apply

    def _recording_apply(self, decision):
        _original_apply(self, decision)
        (FUZZ_HITS if current["fuzz"] else TRANSITION_HITS)[decision.transition_id] += 1

    _recording_apply._recording = True
    SupervisorStateMachine.apply = _recording_apply
