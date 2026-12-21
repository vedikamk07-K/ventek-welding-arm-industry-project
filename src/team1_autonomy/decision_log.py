"""Append-only JSON Lines audit log.

One record per line. `kind` is one of:
  decision        every decision emitted (with inputs_used, candidates, gates, thresholds in force)
  rejected_input  every payload the InputGate refused (with reason code)
  event           operator confirmations, illegal-transition refusals, restart recovery
Timestamps (`t`) come from the injected clock. Records are written with sorted keys so a
replay with the same clock and inputs produces byte-identical lines.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


class DecisionLog:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path
        self.records: List[Dict[str, Any]] = []  # in-memory mirror (always kept; cheap for tests / mock runs)
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def append(self, record: Dict[str, Any]) -> None:
        line = canonical_json(record)
        self.records.append(json.loads(line))
        if self.path:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def read_all(self) -> List[Dict[str, Any]]:
        """Read records back from disk (skips a torn final line)."""
        out: List[Dict[str, Any]] = []
        if not self.path or not os.path.exists(self.path):
            return out
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out
