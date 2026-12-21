"""Supervisory states (kept in their own module so transitions.py and supervisor.py can share them)."""

from enum import Enum


class SupervisoryState(str, Enum):
    SCANNING = "SCANNING"
    PLANNING = "PLANNING"
    VALIDATING = "VALIDATING"
    READY = "READY"
    EXECUTING = "EXECUTING"
    PAUSED = "PAUSED"
    REPLANNING = "REPLANNING"
    FAULT = "FAULT"
    COMPLETE = "COMPLETE"
