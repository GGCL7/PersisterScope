# -*- coding: utf-8 -*-
"""Unit tests for 1D tie-band projection, 2D convex-hull two-step planning and S6 selection."""

import unittest
import numpy as np
from scipy.optimize import linprog

from persisterscope import (
    BoundaryActiveSelector,
    CandidatePool,
    LinearQuery,
    MixturePoolObservation,
    TwoStepProjectionPlanner,
    compute_tie_band_projection,
)


class TestTwoStepProjectionAndS6(unittest.TestCase):
    def test_single_tie_band_projection_exact_lp_equivalence(self) -> None:
        A_rev = np.array(
            [
                [0.25, 0.25, 0.25, 0.25],
                [0.24, 0.23, 0.01, 0.01],
            ],
            dtype=np.float64,
        )
        lo_rev = np.array([0.52, 0.21], dtype=np.float64)
        hi_rev = np.array([0.58, 0.26], dtype=np.float64)
        cand = CandidatePool("c0", np.array([0.65, 0.10, 0.15, 0.10]), half_width=0.025, noise_sd=0.012, cost=1)
        query = LinearQuery("q0", np.array([1.0, -1.0, 0.0, 0.0]), margin=0.02)

        proj = compute_tie_band_projection(A_rev, lo_rev, hi_rev, [cand], [query], r_max=1.5, solver_tol=1e-7)
        self.assertEqual(proj["status"], "ok")
        yl, yu = proj["I_expanded"][0]
        jl, jh = proj["J_expanded"][0][0]

        # Sample test readings across compatible interval [yl, yu] and verify Theorem 2 equivalence
        test_ys = np.linspace(yl + 1e-4, yu - 1e-4, 25)
        bounds = [(0.0, 1.5)] * 4
        band = query.margin + 1e-7
        for y_val in test_ys:
            A_ub = np.vstack([A_rev, -A_rev, cand.weight_vector, -cand.weight_vector])
            b_ub = np.r_[hi_rev, -lo_rev, y_val + cand.half_width, -(y_val - cand.half_width)]
            r_min = linprog(query.contrast, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            r_max = linprog(-query.contrast, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            self.assertEqual(r_min.status, 0)
            self.assertEqual(r_max.status, 0)
            lp_certifies = (float(r_min.fun) > band) or (float(-r_max.fun) < -band)
            proj_certifies = not (jl - 1e-8 <= y_val <= jh + 1e-8)
            if abs(y_val - jl) > 1e-5 and abs(y_val - jh) > 1e-5:
                self.assertEqual(lp_certifies, proj_certifies)

    def test_2d_convex_hull_two_step_matches_direct_highs_lp(self) -> None:
        history = MixturePoolObservation(
            pool_id="hist",
            operator=np.array(
                [
                    [0.25, 0.25, 0.25, 0.25],
                    [0.23, 0.22, 0.01, 0.01],
                    [0.55, 0.15, 0.20, 0.10],
                ],
                dtype=np.float64,
            ),
            y_obs=np.array([0.575, 0.242, 0.465], dtype=np.float64),
            half_width=np.array([0.025, 0.020, 0.025], dtype=np.float64),
        )
        candidates = [
            CandidatePool("a0", np.array([0.15, 0.55, 0.20, 0.10]), 0.024, 0.012, cost=2),
            CandidatePool("a1", np.array([0.10, 0.10, 0.65, 0.15]), 0.024, 0.012, cost=2),
            CandidatePool("a2", np.array([0.30, 0.30, 0.20, 0.20]), 0.035, 0.018, cost=1),
            CandidatePool("a3", np.array([0.15, 0.15, 0.15, 0.55]), 0.032, 0.016, cost=1),
        ]
        queries = [
            LinearQuery("q01", np.array([1.0, -1.0, 0.0, 0.0])),
            LinearQuery("q23", np.array([0.0, 0.0, 1.0, -1.0])),
        ]

        hull_planner = TwoStepProjectionPlanner(num_states=4, quadrature_nodes_per_segment=8, use_2d_hull=True)
        lp_planner = TwoStepProjectionPlanner(num_states=4, quadrature_nodes_per_segment=8, use_2d_hull=False)

        for pol in ("P2", "Po", "Pw"):
            d_hull = hull_planner.select_next_experiment(history, candidates, queries, remaining_budget=4, policy=pol)
            d_lp = lp_planner.select_next_experiment(history, candidates, queries, remaining_budget=4, policy=pol)
            self.assertEqual(d_hull.selected_action_id, d_lp.selected_action_id)
            self.assertLess(float(np.max(np.abs(d_hull.candidate_scores - d_lp.candidate_scores))), 1e-9)

    def test_s6_boundary_active_selector(self) -> None:
        rng = np.random.default_rng(2026)
        V = rng.standard_normal((15, 5))
        mu = np.linspace(-0.05, 0.38, 15)
        sd = np.full(15, 0.09)
        sel = BoundaryActiveSelector(threshold=0.16).select_batch(V, mu, sd, budget=5)
        idx = sel["selected_indices"]
        self.assertEqual(len(idx), 5)
        self.assertEqual(len(set(idx)), 5)


if __name__ == "__main__":
    unittest.main()
