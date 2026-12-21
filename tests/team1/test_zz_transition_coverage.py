"""Fails if any transition-table row was never exercised by the tests/team1 session.

Runs last (zz). Skips if the whole directory was not collected (e.g. a single file run).
"""

import os

import pytest

from src.team1_autonomy.transitions import TRANSITIONS
from tests.team1.recorder import FUZZ_HITS, TRANSITION_HITS


def test_every_transition_row_is_exercised(request):
    collected = {os.path.basename(str(i.fspath)) for i in request.session.items}
    needed = {"test_supervisor_scenarios.py", "test_properties.py"}
    if not needed <= collected:
        pytest.skip("run the whole tests/team1 directory for the coverage check")
    rows = [(t.id, t.from_state, t.to_state, t.guard) for t in TRANSITIONS]
    lines = ["", "TRANSITION COVERAGE", f"{'row':<5}{'from':<12}{'to':<12}{'guard':<34}scenario-hits  fuzz-hits"]
    for rid, a, b, g in rows:
        lines.append(f"{rid:<5}{getattr(a, 'value', a):<12}{getattr(b, 'value', b):<12}{g:<34}{TRANSITION_HITS.get(rid, 0):<15}{FUZZ_HITS.get(rid, 0)}")
    missing = [r[0] for r in rows if TRANSITION_HITS.get(r[0], 0) == 0]
    lines.append(f"rows={len(rows)} exercised={len(rows) - len(missing)} missing={missing}")
    print("\n".join(lines))
    assert not missing, f"transition rows never exercised: {missing}"
