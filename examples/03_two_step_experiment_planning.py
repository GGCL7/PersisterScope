#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example 03: Rolling two-step geometric projection planner (`P2` vs `Po` vs `Pw`)."""

import json
from pathlib import Path
import numpy as np

from persisterscope import (
    CandidatePool,
    LinearQuery,
    MixturePoolObservation,
    TwoStepProjectionPlanner,
)


def main() -> None:
    demo_path = Path(__file__).parent / "data" / "mixture_pools_demo.json"
    spec = json.loads(demo_path.read_text(encoding="utf-8"))

    history = MixturePoolObservation(
        pool_id="revealed_history",
        operator=np.vstack([np.asarray(p["operator"], dtype=np.float64) for p in spec["pools"]]),
        y_obs=np.concatenate([np.asarray(p["y_obs"], dtype=np.float64) for p in spec["pools"]]),
        half_width=np.concatenate([np.asarray(p["half_width"], dtype=np.float64) for p in spec["pools"]]),
    )
    queries = [
        LinearQuery(
            name=q["name"],
            contrast=np.asarray(q["contrast"], dtype=np.float64),
            offset=float(q.get("offset", 0.0)),
            margin=float(q.get("margin", 0.0)),
            weight=float(q.get("weight", 1.0)),
        )
        for q in spec["queries"]
    ]
    candidates = [
        CandidatePool(
            action_id=c["action_id"],
            weight_vector=np.asarray(c["weight_vector"], dtype=np.float64),
            half_width=float(c["half_width"]),
            noise_sd=float(c["noise_sd"]),
            cost=int(c["cost"]),
        )
        for c in spec["candidates"]
    ]

    planner_hull = TwoStepProjectionPlanner(num_states=spec["num_states"], use_2d_hull=True)
    planner_lp = TwoStepProjectionPlanner(num_states=spec["num_states"], use_2d_hull=False)

    dec_hull = planner_hull.select_next_experiment(history, candidates, queries, remaining_budget=4, policy="P2")
    dec_lp = planner_lp.select_next_experiment(history, candidates, queries, remaining_budget=4, policy="P2")

    max_diff = float(np.max(np.abs(dec_hull.candidate_scores - dec_lp.candidate_scores)))
    print(f"[Unresolved Queries] {dec_hull.unresolved_queries}")
    print(
        f"[2D Convex Hull P2]  selected={dec_hull.selected_action_id} "
        f"(score={dec_hull.selected_score:.4f}, time={dec_hull.elapsed_ms:.2f} ms)"
    )
    print(
        f"[Direct HiGHS LP P2] selected={dec_lp.selected_action_id} "
        f"(LP calls={dec_lp.metadata['lp_calls']}, time={dec_lp.elapsed_ms:.2f} ms)"
    )
    print(f"[Exactness Check]    max |score_hull - score_LP| = {max_diff:.2e}")


if __name__ == "__main__":
    main()
