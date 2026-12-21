# Team 1 — Cognitive Autonomy and Supervisory Decisions

Status: **baseline supervisor, simulation only.** Deterministic and rule-based. No LLM, no RL. Every threshold is
an ASSUMPTION until the owning team or the safety case confirms it (see `team1_open_questions.md`).
Nothing here was run on ROS 2 or on hardware.

## 1. Role
Reads the Team 2–6 messages plus operator input and emits **exactly one** `decision.json` per cycle. The E-stop and
the PLC are authoritative; Team 1 only reacts (`stop`, `pause_execution`) and logs. Unknown is never treated as OK.
Team 1 fails closed: any input it cannot trust either stops progression or is ignored and logged, never believed.

## 2. Code map (`src/team1_autonomy/`)
| File | Content |
|---|---|
| `config.py` | Frozen `SupervisorConfig`; `load_config()` reads `config/team1_supervisor.yaml` and fails loudly on missing or unknown keys, wrong types, bad ranges. |
| `validation.py` | `InputGate`: producer, JSON Schema (with a strict RFC 3339 checker), NaN/Inf, `valid` flag, staleness, future timestamps, `seq` advance. |
| `transitions.py` | The table T1..T44 as data, with legality lookups. |
| `command_tracker.py` | `cmd_NNNN` ids, one pending command, timeout, atomic state file, restart recovery from the JSONL log. |
| `sequencer.py` | Pure joint chooser and trajectory eligibility. |
| `decision_log.py` | Append-only JSONL log (canonical JSON, flush + fsync). |
| `supervisor.py` | `SupervisorStateMachine`: pure `step(inputs, now)` and `apply(decision)`; legacy `evaluate_*` / `build_decision`. |
| `node.py` | Optional rclpy wrapper (import-guarded, untested against ROS 2). |

## 3. How a cycle works
1. `decision = sup.step(StepInputs(...), now)` works on a deep copy. It does not mutate the supervisor, write files
   or read the wall clock. Same state + inputs + `now` give a byte-identical decision.
2. `sup.apply(decision)` is the only place state changes, plus persistence and logging. Applying the same decision
   twice raises (`DuplicateDecisionId` / `StaleDecision`).
3. Order inside `step`: safety first (E-stop, PLC, robot fault, fault list → `FAULT` with `stop`), then required
   inputs for the current state (missing/stale/rejected → `PAUSED`), then the state rules.
   Freshness is checked twice for `cell_state`: when a message arrives (the input gate) and again on every `step()`
   against the injected `now` and `stale_after_s` (gate E2 and the EXECUTING check). A `cell_state` that was fresh on
   arrival but is older than the limit at decision time never produces `execute_weld` or `rotate_fixture`; the
   decision is PAUSED with `REQUIRED_INPUT_STALE` (age exactly at the limit counts as fresh). Tests:
   `test_decision_time_freshness.py` and the loop-stall cases in the safety-invariant fuzz. The age of the held
   scene and trajectory is NOT checked at decision time: no gate requires it (see `team1_open_questions.md`).
4. The human weld-intent confirmation is a method call, `confirm_weld_intent(joint_id, operator_id, now)`. It is the
   only state change outside `step`/`apply`, and it is logged as an event.

## 4. States and transitions
States: SCANNING (initial), PLANNING, VALIDATING, READY, EXECUTING, REPLANNING, PAUSED, FAULT, COMPLETE.
The table has 44 rows. T6 (`PLANNING→PLANNING`, plan the next joint) is the one row added to the brief's table,
approved by the user: it plans every scene-eligible joint one at a time before `VALIDATING`.
Hold rows are `no_op` decisions with `state == next_state`.

| Row | Transition | Guard | Action |
|---|---|---|---|
| T1 | SCANNING→SCANNING | scan_request | request_scan |
| T2 | SCANNING→PLANNING | scene_accepted | request_plan |
| T3 | SCANNING→PAUSED | scan_unrecoverable | request_human |
| T4 | SCANNING→FAULT | safety_fault | stop |
| T5 | SCANNING hold | awaiting_scene | no_op |
| T6 | PLANNING→PLANNING | plan_next_joint | request_plan |
| T7 | PLANNING→VALIDATING | plan_set_complete | no_op |
| T8 | PLANNING→REPLANNING | scene_geometry_changed | replan |
| T9 | PLANNING→PAUSED | plan_unrecoverable | request_human |
| T10 | PLANNING→FAULT | safety_fault | stop |
| T11 | PLANNING hold | awaiting_trajectory | no_op |
| T12 | VALIDATING→READY | joint_selected | no_op |
| T13 | VALIDATING→REPLANNING | scene_geometry_changed | replan |
| T14 | VALIDATING→PAUSED | no_eligible_joint | request_human |
| T15 | VALIDATING→FAULT | safety_fault | stop |
| T16 | READY→EXECUTING | gates_passed | execute_weld |
| T17 | READY→EXECUTING | gates_passed_rotate (flag off by default) | rotate_fixture |
| T18 | READY→COMPLETE | all_joints_welded | complete_job |
| T19 | READY→PAUSED | gate_failed | request_human |
| T20 | READY→FAULT | safety_fault | stop |
| T21 | EXECUTING→READY | command_completed_joints_remain | no_op |
| T22 | EXECUTING→COMPLETE | command_completed_all_welded | complete_job |
| T23 | EXECUTING→REPLANNING | replan_requested | replan |
| T24–T28 | EXECUTING→PAUSED | command_failed, command_timeout, input_unusable, process_anomaly, correction_pause | pause_execution |
| T29, T30 | EXECUTING→FAULT | safety_fault, repeated_timeout | stop |
| T31 | EXECUTING hold | awaiting_command | no_op |
| T32 | REPLANNING→PLANNING | replan_issue | request_plan |
| T33 | REPLANNING→PAUSED | nothing_to_replan | request_human |
| T34 | REPLANNING→FAULT | safety_fault | stop |
| T35–T39 | PAUSED→SCANNING / PLANNING / VALIDATING / READY / REPLANNING | human_resume | resume |
| T40 | PAUSED→FAULT | safety_fault | stop |
| T41 | PAUSED hold | awaiting_human | no_op |
| T42 | FAULT→SCANNING | human_reset | request_scan |
| T43 | FAULT hold | fault_latched | no_op |
| T44 | COMPLETE hold | job_complete | no_op |

COMPLETE is terminal: no row leaves it. A safety fault seen while COMPLETE is written to the log as a note
(nothing is pending and Team 1 has no motion to stop).

## 5. Gates before `execute_weld` (all must pass; the first failure gives the reason code, all are logged)
E1 calibration `VERIFIED` and scene valid · E2 fresh accepted `cell_state` · E3 weld intent confirmed
(Team 5 flag or a logged operator confirmation) · E4 trajectory validated (`ik`, `joint_limits`, `collision`,
`velocity_acceleration` = PASS; `singularity`/`torque` PASS or NOT_AVAILABLE if listed in
`allow_not_available_checks`) and bound to the joint · E5 cell ready (robot `idle`, clamps and fixture `locked`,
PLC ok, no E-stop, no faults) · E6 no unresolved pending command · E7 no active Team 4 pause/replan request or
Team 3 alert pause.
The chooser already refuses a joint that fails E3 (and a joint with no cached or an ineligible trajectory) in the same
cycle, so the E3 branch inside `_gates`, and E4's "no cached trajectory" and "trajectory ineligible" branches, are
defence in depth. E4's "bound to a different joint" and "geometry changed" branches are reachable and tested; the
others are tested by corrupting the per-step copy of the state after the chooser ran. E3 itself is not exercised.
Known latent bug in that defence: if E4's "no cached trajectory" branch were ever reached, `_ready` would raise
`KeyError` before reporting it (strict xfail test `test_A2a_...`; see `team1_open_questions.md`).

## 6. Joint chooser
Pure function. Rule 1: do not weld a joint that shares an endpoint (tolerance `adjacent_endpoint_tolerance_m`)
with the joint just welded. Rule 2: lowest estimated time (last waypoint `time_from_start_s`). Rule 3: joint id
alphabetically. Joints Team 5 marked `REJECTED` are dismissed and do not block completion. Low-confidence or
invalid joints are not eligible but count as unresolved (so the job is never reported complete over them).
Joints whose trajectory failed validation are blocked. The reason text lists every candidate and the criterion used.

## 7. Team 3 and Team 4 (advisory only)
- Team 3 absent or `NOT_AVAILABLE` is logged as `process: NOT_AVAILABLE`, never as normal. STALE / INVALID /
  DEGRADED data is ignored unless `pause_on_process_data_degraded` is true. An anomaly with `alert` pauses unless
  `anomaly_pause_enabled` is false.
- Team 4 corrections are matched on `trajectory_id`, `trajectory_revision` and `joint_id`; a mismatch is ignored and
  logged. `REQUEST_REPLAN` → REPLANNING; `REQUEST_PAUSE` or `within_limits=false` → PAUSED; a deviation norm above
  `d_replan_m` → REPLANNING (backstop); `CORRECT_WITH_REVALIDATION` and `NO_CORRECTION` are logged only.
  A correction is never forwarded as a motion command.
  **Known gap:** `REQUEST_REPLAN` and the deviation backstop go `EXECUTING -> REPLANNING` in one cycle (row T23, action
  `replan`). `docs/architecture/system_architecture.md` and the brief expect `pause_execution` first. See FINDING E1
  in `team1_open_questions.md`; nothing was changed.

## 8. Commands, restart and persistence
- Every decision consumes a `cmd_NNNN` id and a `seq`. Only `execute_weld` and `rotate_fixture` are tracked as
  pending commands; Team 2's `last_command` must match the id and status (`accepted`, `in_progress`, `completed`,
  `failed`, `timed_out`). Two consecutive timeouts (`timeouts_before_fault`) → FAULT.
- State is saved atomically (temp file, fsync, replace) and the counter is the maximum of the state file and the log.
  After a restart: FAULT and COMPLETE stay latched; SCANNING with nothing pending stays; otherwise PAUSED (resume
  target SCANNING). A pending command is resolved from the next `cell_state` or cancelled; **never replayed**.
- Resume from PAUSED and reset from FAULT need explicit operator input and a fresh, safe `cell_state`.
  Reset clears plans, blocked joints and timeouts and keeps the welded set.

## 9. Outputs
`decision.json` (schema `decision.schema.json`, validated before it leaves `step`): `inputs_used` holds only real
fields (`scene_seq`, `trajectory_id`, `cell_state_seq`, `process_feedback_seq`, `correction_seq`). The JSONL log
adds, per decision: gate results, advisory status, notes, thresholds in force, chooser candidates and criterion,
transition row id. Rejected inputs are logged separately with stream and reason code.

## 10. Config
`config/team1_supervisor.yaml` — every key commented, every guess marked `ASSUMPTION`. Keys beyond the brief:
`request_timeout_s`, `replans_before_block`, `initial_trajectory_revision`, `fixture_angle_tolerance_rad`.

## 11. Tests
`tests/team1/` — config, input gate, table, tracker, chooser, the scenario suite (N1, N3, F1–F17 and more), property
tests (safety invariant including loop stalls, determinism, schema validity, latency, random parts), the round 2 gap
tests (`test_round2_gaps.py`), decision-time freshness (`test_decision_time_freshness.py`), the large-deviation
check (`test_e1_large_deviation.py`) and a test that fails if any transition row T1..T44 is never exercised by a
deterministic test. Run with `python -m pytest tests/team1/ integration/tests/ -v`.
Four tests are **strict xfail** on purpose: they describe behaviour that is wrong today (A2a latent KeyError, A8b
log-recovery crash on a wrong-typed record, E1 twice). They pass the suite while the bug exists and fail the suite as
soon as someone fixes it, which is the signal to remove the marker.
Coverage of `src/team1_autonomy` (`pytest-cov`, statements and branches, whole package run): statements 99.87 %,
branches 99.07 %, combined 99.66 % (2 statements and 5 partial branches uncovered). Uncovered, each commented in the
code as defence in depth that is unreachable today: the E3 line inside `_gates`; the "joint already welded" arc in
`_completed`; the "replan target already welded or blocked" line in `_replanning`; the "unknown operation kind" arc in
`apply`; one fall-through arc in `config.validate_mapping`. `node.py` shows 100 % only because it is excluded (above).
`report-only`: `scripts/compare_chooser_to_exhaustive.py` compares the chooser with exhaustive search (not part of the suite).

### node.py is UNTESTED on ROS 2
`src/team1_autonomy/node.py` has never run against a ROS 2 install. `test_node_import.py` only checks that the module
imports without `rclpy`. The coverage report shows `node.py` at 100 % only because its ROS-dependent code (about 70
lines: the `SupervisorNode` class, `main()` and the import guard) is excluded from measurement with `pragma: no cover`.
That figure says nothing about whether the node works. This is the only file allowed to use that pragma.

## 12. Upgrade gate
RL or advanced search only when deterministic rules show a measured sequencing limit in held-out trials. LLMs and
unconstrained RL must never issue motion commands.
