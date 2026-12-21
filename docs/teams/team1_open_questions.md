# Team 1 — Open questions and the default each one runs with

Nothing below is decided by Team 1 alone. Each default is what the baseline does today; none is a safety claim.

## Questions from the brief
| # | Question | Who should answer | Default in the code |
|---|---|---|---|
| 1 | Who confirms weld intent, and through what channel? | Product owner / Team 5 / operator UI | Team 5's `weld_intent_confirmed` flag **or** a logged `confirm_weld_intent(joint_id, operator_id)` call. Without either: PAUSED, `WELD_INTENT_UNCONFIRMED`. Gate switchable with `require_weld_intent_confirmed`. |
| 2 | Fixture-angle contract (which joint needs which angle, units, tolerance)? | Teams 2, 5, 6 | None exists in the frozen schemas. Rotation is behind `fixture_rotation_enabled: false`; the internal `FixtureAngleRequirement` is only filled by a caller. Tolerance `fixture_angle_tolerance_rad` 0.01 (ASSUMPTION). |
| 3 | Authoritative thresholds | Safety lead, Teams 2/3/4 | See conflicts below. Team 1 uses its own YAML values. |
| 4 | Transport: JSON strings vs typed `ventek_msgs` | Integration lead | JSON strings on `std_msgs/String` in `node.py`; topic names other than `/cell/process_feedback` are ASSUMPTIONS. |
| 5 | Human resume / reset channel | Operator-UI owner | `OperatorInput(resume_by, reset_by)` on `StepInputs`; in `node.py` an invented topic `/team1/operator_input`. |
| 6 | Frozen-schema weaknesses | Schema owners | See section below. Not edited. |

### Threshold conflicts (not silently resolved)
| Value | Team 1 | Elsewhere |
|---|---|---|
| Stale limit | `stale_after_s` 0.5 s (brief) | Team 3 code uses 5.0 s |
| Deviation limit | `d_replan_m` 2 mm (backstop; Team 4's `REQUEST_REPLAN` is honoured regardless) | Team 4's own limit is 1.0 mm |
| Command timeout | `command_timeout_default_s` 60 s | `safety_limits.yaml` `command_timeout_s` is 5.0 |
| Retry count | `scan_retries` 2 | no other source |

### Frozen-schema weaknesses found
- `date-time` is not enforced by jsonschema's default FormatChecker (`"not-a-date"` passes). Team 1 uses its own
  strict RFC 3339 checker in `validation.py`.
- No `additionalProperties: false`: unknown fields pass silently.
- `decision.action` is a free-form string, not an enum.
- `trajectory.json` has no `joint_id` and no revision.
- `examples/correction_replan.json` says 3.5 mm in its text, but its numbers give about 3.81 mm.

## Open items found while building
- **`node.py` is untested on ROS 2.** It has never run against a ROS 2 install. Its coverage shows 100 % only because
  its ROS-dependent code (about 70 lines) is excluded from measurement. The figure means nothing.
- **The operator-input channel is an invention.** `OperatorInput(resume_by, reset_by)` and `confirm_weld_intent()` exist
  in code, and `node.py` listens on `/team1/operator_input`, a topic name nobody agreed. Same for who is allowed to send it.
- **The four conflicting thresholds** (table above) are all Team 1 guesses: stale 0.5 s vs Team 3's 5.0 s, deviation
  2 mm vs Team 4's 1.0 mm, command timeout 60 s vs `safety_limits.yaml` 5.0 s, scan retries 2 with no other source.
- **`trajectory.json` has no `joint_id` (and no revision).** Request a v0.2 field from Team 6 (`joint_id`, and a
  revision number). Until then Team 1 binds a new `trajectory_id` to the joint of the outstanding `request_plan` and
  ignores reused ids (user-approved). No geometric cross-check, because scene (`assembly_world`) and trajectory
  (`robot_base`) frames differ and no transform is defined.
- **Large deviation:** the code replans without a `pause_execution` first, and Team 2's reference orchestrator does not
  stop the robot on `replan`. See FINDING E1 at the end of this file. Not changed; waiting for a decision.
- **Partial welds after a pause or fault:** no policy yet. See PROPOSAL D at the end of this file. Not implemented.
- **No human path to dismiss or reject a joint** (only Team 5's `REJECTED` status does that). Covered by PROPOSAL D.
- **Freshness at execution time:** `cell_state` is re-checked against `now` and `stale_after_s` on every step, so a
  stalled loop cannot issue a motion command on an old `cell_state` (tested, boundary included). The age of the held
  scene and trajectory is not checked at issue time, and no gate requires it. A scene arrives once per job and a plan
  stays valid until the geometry changes, so a 0.5 s age limit on them would block every weld after the first
  unless Team 5 streams scenes and Team 6 re-publishes plans. Geometry changes are caught by comparing to the planned
  snapshot. **Decision needed:** keep as is (current), or add a separate, longer scene/plan age limit (new config key,
  ASSUMPTION) and agree with Teams 5 and 6 how often they publish. A stale Team 4 correction is ignored, not treated as a stop.
- **Defects found by round 2 tests (strict xfail, not fixed):**
  - `_ready` reads `rt.plan_cache[joint]` before it looks at the gate result, so gate E4's "no cached trajectory"
    branch would raise `KeyError` instead of pausing. Unreachable today (the chooser needs a cached trajectory).
    Proposed fix: read the trajectory id only after the gate passed (one line).
  - `scan_log_for_counters` crashes with `AttributeError` if a log line is valid JSON but its `decision` field is not an
    object, so the supervisor cannot start after that kind of log damage. A torn or non-JSON line is handled.
    Proposed fix: skip a record whose `decision` is not a dict.
- **Unsupported state-file version:** the code treats it as unreadable and restarts PAUSED (fail closed, human
  required). It does not raise. The round 2 brief said "fails loudly"; I kept the code's behaviour and tested it.
- **`plan_geometry` None:** a supervisor built mid-job through `initial_state=` (legacy API) has no stored geometry,
  and the code then treats the scene as unchanged. Nothing can execute in that case because nothing was planned.
- **`last_seq` is not persisted:** after a restart the first message of each stream is accepted whatever its seq,
  because persisting it could lock out a restarted producer.
- **Joint ids** are assumed stable across rescans.
- **`REVIEW_REPLACED`:** only `REJECTED` joints are excluded from planning and completion, as the spec says.
- **Chooser looks one step ahead.** On 100 seeded parts (535 joints) it gives 68 adjacent back-to-back welds against 154
  in list order and 39 at the best possible; it reaches the best count in 74 parts and is worse than list order in 3
  (seeds 65, 83, 95). That is expected for a greedy rule. Report: `scripts/compare_chooser_to_exhaustive.py`. Not changed.
- **Python:** developed and tested on 3.13. The stack target is 3.10 (ROS 2 Humble). Python 3.10 was not available, so
  the suite was not run on it. A scan found no 3.11+-only syntax or library use in the Team 1 code and tests, and every
  Team 1 file compiles on 3.11. One difference: `f"...({rt.resume_state})"` in `_paused` formats a `str`-based enum member; Python 3.11 changed that
  output (it prints `S.X` on 3.11 and 3.13, checked; on 3.10 it is documented to print the value, not checked). Text only. Python 3.11 and 3.12 exist on the machine but have no jsonschema,
  PyYAML or pytest, and nothing was installed, so the suite did not run there either.
- **Not run:** ROS 2, hardware, any real controller, any Team 2–6 code other than their mock implementations.

## PROPOSAL D — partial weld after a pause or fault (NOT IMPLEMENTED; waiting for approval)
**Problem.** If a pause or fault happens while a joint is EXECUTING, the supervisor does not know how much of the seam
was welded. Today a human resume sends READY, the joint is still "unwelded" and the chooser can select it again, so
`execute_weld` is re-issued from the start without anyone deciding that. There is also no human action to dismiss a joint.

**Conservative default (proposed).**
1. A joint that was EXECUTING when the weld stopped for any reason other than a confirmed `completed` is marked
   **`partial`**: not welded, not available to the chooser. Leaving EXECUTING that way happens in rows T23 (replan),
   T24 to T28 (pause) and T29 to T30 (fault), and on a restart that finds a pending `execute_weld`. A command Team 2
   reports as `failed` counts too, because "failed" does not say how far it got.
2. Resume never re-issues `execute_weld` for a partial joint. While a partial joint exists the job can not reach
   COMPLETE; if only partial joints are left the supervisor pauses with a new reason code instead.
3. A human decides, per partial joint, with a logged operator action (operator id required, fresh safe `cell_state`
   required, not accepted in FAULT or while a command is pending):
   - `REWELD_FROM_START`: the partial mark is cleared, the cached plan is dropped, and the joint is planned again
     (resume target REPLANNING, so a fresh trajectory is requested; a new `cmd_NNNN` is issued later through the
     normal gates E1 to E7).
   - `CONTINUE`: **refused** (`CONTINUE_NOT_SUPPORTED`) in this baseline. It needs two things the frozen v0.1 contract
     does not have: how far the weld got (not in `cell_state`) and a way to ask Team 6 for a trajectory that starts
     part-way (not in `trajectory.json`). Enable only after a v0.2 field exists.
   - `DISMISS`: the joint is recorded as dismissed by the operator (not welded, with who and why). The job may then
     complete, and the completion decision says that a joint was dismissed.
4. The same `DISMISS` action works for any joint that is not active, which closes the "no human path to dismiss a joint"
   gap. It uses the same checks and the same log.
5. Partial marks and dismissals are saved in the state file, so a restart keeps them.

**Transition rows needed.** None new. Marking is an operation attached to the existing rows listed in point 1. The
human decision is an operator event like `confirm_weld_intent` (logged, no table row). Re-welding uses the existing
`PAUSED -> REPLANNING` row T39. "Only partial joints left" uses the existing `READY -> PAUSED` and
`VALIDATING -> PAUSED` rows. The only table-adjacent change is that the `READY -> COMPLETE` guard also requires "no
partial joint".

**Config keys needed (all ASSUMPTION).** `partial_weld_policy` (`human_required`, the only accepted value),
`continue_partial_enabled` (false, reserved), `operator_joint_dismiss_enabled` (true).

**New reason codes.** `PARTIAL_WELD_RECORDED`, `PARTIAL_WELD_NEEDS_HUMAN`, `PARTIAL_DECISION_RECORDED`,
`JOINT_DISMISSED_BY_OPERATOR`, `CONTINUE_NOT_SUPPORTED`, `OPERATOR_ACTION_REFUSED`.

**Tests it would need.** (1) each of T23 to T30 marks the active joint partial; (2) a completed command does not;
(3) restart with a pending `execute_weld` marks it partial; (4) resume after a pause does not re-issue the weld;
(5) the chooser skips partial joints and the job never reaches COMPLETE over one; (6) only-partial-left pauses with
the new code; (7) `REWELD_FROM_START` leads to REPLANNING, PLANNING, a new trajectory id and a new command id;
(8) `CONTINUE` is refused and logged; (9) `DISMISS` of a partial joint and of an unrelated joint, and the job completing
with the dismissal visible; (10) operator actions refused without a fresh safe cell_state, in FAULT, with a pending
command, with an empty operator id, for an unknown joint; (11) persistence across a restart; (12) the safety
invariant fuzz extended so no `execute_weld` is ever issued for a partial joint; (13) the transition-coverage test stays green.

**Decisions I need from you.**
1. Approve the conservative default above (a human must decide; no automatic re-weld)?
2. Keep `CONTINUE` refused until a v0.2 contract exists?
3. After a `DISMISS`, should the job end in COMPLETE with a note (proposed) or stay PAUSED until a human closes it?
4. Is an operator id enough, or must the operator also record that the seam was inspected or cleaned?
5. The operator channel is still an invention (open question 5); this proposal reuses it.

## FINDING E1 — a large deviation does not stop the robot first (NOT CHANGED; waiting for a decision)
`docs/architecture/system_architecture.md` says that on `REQUEST_REPLAN` Team 1 "safely pauses motion
(`pause_execution`)". The code does the opposite: `EXECUTING -> REPLANNING` in one cycle (row T23, action `replan`,
reason `REPLAN_REQUESTED`). The Team 2 reference orchestrator handles `pause_execution` by pausing the robot but
treats any other action, including `replan`, as "processed" and does not stop it. So today a large deviation cancels
the pending command in Team 1's books while the robot may keep moving. Proposed fix: replace T23 with
`EXECUTING -> PAUSED` (action `pause_execution`, `requires_human` true, reason `EXCESSIVE_DEVIATION_DETECTED`,
the code in `integration/examples/decision_pause.json`), remember the joint to replan and set the resume target to
REPLANNING, so that the replan happens after a human resume through the existing `PAUSED -> REPLANNING` row T39. A
fully automatic replan after the pause would need a new `PAUSED -> REPLANNING` row with a different guard and would
break the rule that nothing automatic leaves PAUSED; I did not propose it.
