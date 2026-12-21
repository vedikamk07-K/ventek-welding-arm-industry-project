#!/usr/bin/env python3
"""REPORT-ONLY: compare Team 1's joint chooser with exhaustive search over all weld orderings.

Does not change the chooser and is not part of the test suite. For seeded random mock parts with 3..8 joints it prints:

  * adjacent back-to-back welds (two consecutive welds that share an endpoint within adjacent_endpoint_tolerance_m)
      - plain list order (the order Team 5 listed the joints in)
      - chooser order (what Team 1 does, simulated with choose_next_joint)
      - best possible over ALL orderings (exhaustive)
  * time. The sum of weld durations is the same for every ordering, so it cannot separate orderings; it is printed
    only as a check. The metric that "shortest estimated time first" actually influences is the SUM OF COMPLETION
    TIMES (each joint's finish time, summed), so that is reported as "flow time". This extra metric is mine, it is
    not in the brief.
  * the parts where the chooser has MORE adjacent welds than plain list order, with the orders and an explanation.

Usage:  python scripts/compare_chooser_to_exhaustive.py [--parts 100] [--seed0 0] [--max-joints 8]
The mock-part generator is a copy of random_part() in tests/team1/test_properties.py (same seeds, same parts).
"""

import argparse
import itertools
import json
import math
import os
import random
import sys

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG_ROOT)

from src.team1_autonomy.config import in_memory_config  # noqa: E402
from src.team1_autonomy.sequencer import choose_next_joint, shares_endpoint  # noqa: E402

TOL = in_memory_config().adjacent_endpoint_tolerance_m


def _example(name):
    with open(os.path.join(PKG_ROOT, "integration", "examples", f"{name}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def make_joint(jid, start, end, confidence):
    j = json.loads(json.dumps(_example("scene_ok")["candidate_joints"][0]))
    j.update({"joint_id": jid, "start_point_m": list(start), "end_point_m": list(end), "confidence": confidence,
              "weld_intent_confirmed": True, "valid": True, "status": "CONFIRMED"})
    return j


def make_trajectory(jid, duration):
    t = json.loads(json.dumps(_example("trajectory_ok")))
    t["trajectory_id"] = f"t_{jid}"
    t["waypoints"][-1]["time_from_start_s"] = duration
    return t


def random_part(seed, max_joints=8):
    rng = random.Random(seed)
    n = rng.randint(3, 8)
    joints, times = [], {}
    for k in range(n):
        if joints and rng.random() < 0.6:
            anchor = rng.choice(joints)
            start = [c + rng.uniform(-0.004, 0.004) for c in rng.choice([anchor["start_point_m"], anchor["end_point_m"]])]
        else:
            start = [rng.uniform(0.35, 0.65), rng.uniform(-0.3, 0.3), 0.8]
        end = [start[0] + rng.uniform(-0.12, 0.12), start[1] + rng.uniform(-0.12, 0.12), 0.8]
        jid = f"J{rng.randint(0, 9)}{k}"
        joints.append(make_joint(jid, start, end, rng.uniform(0.7, 0.99)))
        times[jid] = rng.uniform(4.0, 30.0)
    return joints, times


def endpoints(j):
    return [j["start_point_m"], j["end_point_m"]]


def adjacency_count(order, adj):
    return sum(1 for a, b in zip(order, order[1:]) if adj[a][b])


def flow_time(order, times):
    t = total = 0.0
    for jid in order:
        t += times[jid]
        total += t
    return total


def chooser_order(joints, times):
    cfg = in_memory_config()
    by_id = {j["joint_id"]: j for j in joints}
    trajs = {jid: make_trajectory(jid, d) for jid, d in times.items()}
    welded, order, last = set(), [], None
    while len(order) < len(joints):
        res = choose_next_joint(joints, welded, {}, {k: v for k, v in trajs.items() if k not in welded},
                                set(), last, cfg)
        assert res.outcome == "SELECTED", res
        order.append(res.selected)
        welded.add(res.selected)
        last = endpoints(by_id[res.selected])
    return order


def exhaustive(ids, adj, times):
    """Best adjacency count over all orderings; the lowest flow time among those; and the lowest flow time overall."""
    best_adj = math.inf
    best_flow_given_adj = math.inf
    best_flow_any = math.inf
    best_order = None
    n_optimal_adj = 0
    for perm in itertools.permutations(ids):
        a = adjacency_count(perm, adj)
        f = flow_time(perm, times)
        best_flow_any = min(best_flow_any, f)
        if a < best_adj:
            best_adj, best_flow_given_adj, best_order, n_optimal_adj = a, f, perm, 1
        elif a == best_adj:
            n_optimal_adj += 1
            if f < best_flow_given_adj:
                best_flow_given_adj, best_order = f, perm
    return best_adj, best_flow_given_adj, best_flow_any, best_order, n_optimal_adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--max-joints", type=int, default=8)
    args = ap.parse_args()

    rows = []
    for seed in range(args.seed0, args.seed0 + args.parts):
        joints, times = random_part(seed)
        if len(joints) > args.max_joints:
            continue
        ids = [j["joint_id"] for j in joints]
        by_id = {j["joint_id"]: j for j in joints}
        adj = {a: {b: shares_endpoint(endpoints(by_id[a]), endpoints(by_id[b]), TOL) for b in ids} for a in ids}
        c_order = chooser_order(joints, times)
        best_adj, best_flow_given, best_flow_any, best_order, n_opt = exhaustive(ids, adj, times)
        rows.append(dict(
            seed=seed, n=len(ids), ids=ids, chooser=c_order, best=list(best_order),
            list_adj=adjacency_count(ids, adj), chooser_adj=adjacency_count(c_order, adj), best_adj=best_adj,
            list_flow=flow_time(ids, times), chooser_flow=flow_time(c_order, times),
            best_flow_given_adj=best_flow_given, best_flow_any=best_flow_any,
            total_time=sum(times.values()), total_time_chooser=sum(times[j] for j in c_order),
            n_optimal=n_opt, adj=adj, times=times))

    n = len(rows)
    tj = sum(r["n"] for r in rows)
    print(f"PARTS: {n} seeded parts (seeds {args.seed0}..{args.seed0 + args.parts - 1}), {tj} joints, "
          f"3..{max(r['n'] for r in rows)} joints each, adjacency tolerance {TOL * 1000:.0f} mm")
    print("\n== Adjacent back-to-back welds (lower is better) ==")
    for key, label in (("list_adj", "plain list order"), ("chooser_adj", "chooser order"), ("best_adj", "best over ALL orderings")):
        print(f"  {label:26s} total={sum(r[key] for r in rows):4d}  mean per part={sum(r[key] for r in rows) / n:.3f}")
    opt = sum(r["chooser_adj"] == r["best_adj"] for r in rows)
    print(f"  chooser reaches the best possible count in {opt}/{n} parts; average excess over the best "
          f"{sum(r['chooser_adj'] - r['best_adj'] for r in rows) / n:.3f}; worst excess "
          f"{max(r['chooser_adj'] - r['best_adj'] for r in rows)}")
    better = sum(r["chooser_adj"] < r["list_adj"] for r in rows)
    equal = sum(r["chooser_adj"] == r["list_adj"] for r in rows)
    worse = [r for r in rows if r["chooser_adj"] > r["list_adj"]]
    print(f"  chooser vs list order per part: fewer={better} equal={equal} more={len(worse)}")
    print("\n== Time ==")
    print(f"  sum of weld durations (same for every ordering, check only): chooser == any order in "
          f"{sum(abs(r['total_time'] - r['total_time_chooser']) < 1e-9 for r in rows)}/{n} parts")
    print(f"  flow time = sum of completion times (lower is better), mean per part:")
    print(f"    plain list order           {sum(r['list_flow'] for r in rows) / n:9.1f} s")
    print(f"    chooser order              {sum(r['chooser_flow'] for r in rows) / n:9.1f} s")
    print(f"    best with fewest adjacent  {sum(r['best_flow_given_adj'] for r in rows) / n:9.1f} s")
    print(f"    best ignoring adjacency    {sum(r['best_flow_any'] for r in rows) / n:9.1f} s")
    ratio = [r["chooser_flow"] / r["best_flow_given_adj"] for r in rows]
    print(f"  chooser flow time / best-with-fewest-adjacent: mean {sum(ratio) / n:.3f}, worst {max(ratio):.3f}")
    ratio2 = [r["chooser_flow"] / r["best_flow_any"] for r in rows]
    print(f"  chooser flow time / best-ignoring-adjacency:   mean {sum(ratio2) / n:.3f}, worst {max(ratio2):.3f}")

    print(f"\n== Parts where the chooser has MORE adjacent welds than plain list order: {len(worse)} ==")
    for r in worse:
        print(f"\n  seed {r['seed']} ({r['n']} joints): list order adj={r['list_adj']}, chooser adj={r['chooser_adj']}, "
              f"best possible adj={r['best_adj']} ({r['n_optimal']} of {math.factorial(r['n'])} orderings reach it)")
        print(f"    list order   : {' '.join(r['ids'])}")
        print(f"    chooser order: {' '.join(r['chooser'])}")
        print(f"    best order   : {' '.join(r['best'])}")
        pairs = [(a, b) for i, a in enumerate(r["ids"]) for b in r["ids"][i + 1:] if r["adj"][a][b]]
        print(f"    adjacent pairs (share an endpoint): {pairs}")
        trail = [(a, b) for a, b in zip(r["chooser"], r["chooser"][1:]) if r["adj"][a][b]]
        print(f"    back-to-back adjacent in chooser order: {trail}")
        print("    durations: " + ", ".join(f"{j}={r['times'][j]:.1f}s" for j in r["chooser"]))
    print("\nWhy this happens: the chooser looks one step ahead only. It avoids a joint that touches the one just welded, "
          "then takes the shortest. It never asks whether that choice leaves two touching joints as the only ones "
          "left. When the remaining joints all touch each other (or the last one), the last welds must be adjacent. "
          "Plain list order sometimes avoids that by luck. This is expected for a greedy rule; the chooser was "
          "not changed.")


if __name__ == "__main__":
    main()
