# -*- coding: utf-8 -*-
"""Regression tests covering all mathematical, numerical and CLI edge cases."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

import persisterscope as ps
from persisterscope.cli import main as cli_main


class TestAuditRegressions(unittest.TestCase):
    def test_multipool_target_invariance_and_nested_monotonicity(self) -> None:
        cert = ps.PolyhedralCertifier(num_states=3)
        query = ps.LinearQuery("state_0_minus_1", np.array([1.0, -1.0, 0.0]))
        gate = np.array([1.0, 0.0, 0.5])

        def make_pool(name: str, pi: list[float], r: np.ndarray) -> ps.MixturePoolObservation:
            A = np.vstack([pi, gate * np.asarray(pi)])
            return ps.MixturePoolObservation(name, A, A @ r, np.full(2, 0.001))

        truth = np.array([[0.48, 0.52, 0.50], [0.57, 0.43, 0.50]], dtype=np.float64)
        pools = [make_pool("p0", [0.4, 0.4, 0.2], truth[0]), make_pool("p1", [0.45, 0.45, 0.1], truth[1])]
        prior = (np.array([0.10, 0.10, 0.10]), np.array([0.95, 0.95, 0.95]))

        for p_idx, expected_sign in ((0, -1), (1, 1)):
            lat = cert.certify_lattice(
                pools, query, target_pool_index=p_idx, sharing_eps=0.055, prior_bounds=prior
            )
            c_m = lat[ps.AssumptionSet.C_M]
            c_ms = lat[ps.AssumptionSet.C_MS]
            c_mp = lat[ps.AssumptionSet.C_MP]
            c_msp = lat[ps.AssumptionSet.C_MSP]

            for c in (c_m, c_ms, c_mp, c_msp):
                self.assertEqual(c.certified_sign, expected_sign)
                assert c.lower_bound is not None and c.upper_bound is not None
                self.assertLessEqual(c.lower_bound, float(truth[p_idx] @ query.contrast) + 1e-7)
                self.assertGreaterEqual(c.upper_bound, float(truth[p_idx] @ query.contrast) - 1e-7)

            # Nested polytope monotonicity: C_MSP subset C_MS subset C_M
            assert c_m.lower_bound is not None and c_ms.lower_bound is not None and c_msp.lower_bound is not None
            assert c_m.upper_bound is not None and c_ms.upper_bound is not None and c_msp.upper_bound is not None
            self.assertGreaterEqual(c_ms.lower_bound, c_m.lower_bound - 1e-8)
            self.assertLessEqual(c_ms.upper_bound, c_m.upper_bound + 1e-8)
            self.assertGreaterEqual(c_msp.lower_bound, c_ms.lower_bound - 1e-8)
            self.assertLessEqual(c_msp.upper_bound, c_ms.upper_bound + 1e-8)

        # Explicit weighted-mean target evaluates cross-pool mean (+0.05) across all sets
        c_mean_m = cert.certify_query(pools, query, ps.AssumptionSet.C_M, target_pool_index=None)
        c_mean_ms = cert.certify_query(pools, query, ps.AssumptionSet.C_MS, target_pool_index=None, sharing_eps=0.055)
        self.assertEqual(c_mean_m.target_scope, "weighted_mean")
        self.assertEqual(c_mean_ms.target_scope, "weighted_mean")
        self.assertEqual(c_mean_m.certified_sign, 1)
        self.assertEqual(c_mean_ms.certified_sign, 1)

    def test_near_boundary_empty_set_and_exact_lp_inflation_alpha(self) -> None:
        cert = ps.PolyhedralCertifier(num_states=3)
        offset_q = ps.LinearQuery("r0_minus_0.2", np.array([1.0, 0.0, 0.0]), offset=0.2)

        def repeated(y0: float, y1: float, h: float) -> ps.MixturePoolObservation:
            return ps.MixturePoolObservation(
                "test", np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.array([y0, y1]), np.array([h, h])
            )

        # Disjoint by 5e-8: must never produce lower_bound > upper_bound or certified_positive
        thin = repeated(0.49, 0.51000005, 0.01)
        c_thin = cert.certify_query([thin], offset_q, ps.AssumptionSet.C_M)
        self.assertEqual(c_thin.state, ps.EpistemicState.INCOMPATIBLE_CONFLICT)
        self.assertEqual(c_thin.certified_sign, 0)
        self.assertIsNone(c_thin.lower_bound)
        self.assertIsNone(c_thin.upper_bound)

        # Exact LP alpha* for h = 0.01 (20x), h = 0.0001 (2000x), and h = 0 (unrepairable -> None)
        c_20 = cert.certify_query([repeated(0.3, 0.7, 0.01)], offset_q)
        assert c_20.farkas_witness is not None and c_20.farkas_witness.min_inflation_alpha is not None
        self.assertAlmostEqual(c_20.farkas_witness.min_inflation_alpha, 20.0, places=6)

        c_2000 = cert.certify_query([repeated(0.3, 0.7, 0.0001)], offset_q)
        assert c_2000.farkas_witness is not None and c_2000.farkas_witness.min_inflation_alpha is not None
        self.assertAlmostEqual(c_2000.farkas_witness.min_inflation_alpha, 2000.0, places=4)

        c_zero = cert.certify_query([repeated(0.3, 0.7, 0.0)], offset_q)
        assert c_zero.farkas_witness is not None
        self.assertIsNone(c_zero.farkas_witness.min_inflation_alpha)
        self.assertEqual(c_zero.farkas_witness.inflation_status, "unrepairable_zero_half_width")

        # Second-pool conflict respects target_pool_index=1
        c_p1 = cert.certify_query([repeated(0.5, 0.5, 0.2), repeated(0.3, 0.7, 0.01)], offset_q, target_pool_index=1)
        assert c_p1.farkas_witness is not None and c_p1.farkas_witness.min_inflation_alpha is not None
        self.assertAlmostEqual(c_p1.farkas_witness.min_inflation_alpha, 20.0, places=6)

        # Prior conflict under C_MP and C_MSP forwards prior_bounds cleanly (alpha* = 50.0)
        prior = (np.array([0.8, 0.0, 0.0]), np.ones(3))
        for aset in (ps.AssumptionSet.C_MP, ps.AssumptionSet.C_MSP):
            c_pr = cert.certify_query([repeated(0.3, 0.3, 0.01)] * 2, offset_q, aset, prior_bounds=prior)
            self.assertEqual(c_pr.state, ps.EpistemicState.INCOMPATIBLE_CONFLICT)
            assert c_pr.farkas_witness is not None and c_pr.farkas_witness.min_inflation_alpha is not None
            self.assertAlmostEqual(c_pr.farkas_witness.min_inflation_alpha, 50.0, places=5)

    def test_count_optimizer_convergence_validation_and_ungrouped_intervals(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        plate = pd.read_csv(repo_root / "examples" / "data" / "plate_counts_demo.csv")

        res = ps.fit_plate_counts_table(plate, latent_dim=8, strict_convergence=True)
        self.assertTrue(res["optimizer_converged"])
        self.assertEqual(res["calibration"].jacobian_rank, 5)
        self.assertEqual(res["max_zero_dose_deviation"], 0.0)

        # Single-specimen table warns on rank deficiency
        small = plate.iloc[:5].copy()
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            ps.fit_plate_counts_table(small, latent_dim=2)
        self.assertTrue(any("rank 1/5" in str(w.message) for w in ws))

        # Invalid n_gate > n_all raises ValueError
        bad = small.copy()
        bad.loc[2, "n_gate"] = 9999
        with self.assertRaises(ValueError):
            ps.fit_plate_counts_table(bad, latent_dim=2)

        # Ungrouped DonorPredictionIntervalCalibrator is strictly invariant to row permutation
        X_fwd = np.arange(8.0)[:, None]
        X_rev = X_fwd[::-1]
        cal_fwd = ps.DonorPredictionIntervalCalibrator().fit(X_fwd, X_fwd[:, 0])
        cal_rev = ps.DonorPredictionIntervalCalibrator().fit(X_rev, X_rev[:, 0])
        self.assertAlmostEqual(cal_fwd._df, cal_rev._df, places=12)
        p_fwd = cal_fwd.predict_interval([[3.0]])
        p_rev = cal_rev.predict_interval([[3.0]])
        self.assertAlmostEqual(float(p_fwd["pi_lower"][0]), float(p_rev["pi_lower"][0]), places=12)
        self.assertAlmostEqual(float(p_fwd["pi_upper"][0]), float(p_rev["pi_upper"][0]), places=12)

    def test_kl_box_bounds_extreme_shifts_and_rna_identifiability_guards(self) -> None:
        pi = np.ones(3, dtype=np.float64) / 3.0
        b = np.array([0.9, 0.9, 0.1], dtype=np.float64)
        observed = np.array([1.0, 1.9 / 3.0], dtype=np.float64)

        # Box-constrained KL projection respects r_max = 1.5 exactly
        proj = ps.retract_onto_observed_moments([1.4, 0.1, 1.0], observed, pi, b, r_max=1.5)
        self.assertIsNotNone(proj)
        assert proj is not None
        self.assertTrue(proj.converged)
        self.assertLessEqual(float(np.max(proj.r_star)), 1.5 + 1e-12)
        self.assertLess(proj.moment_linf_residual, 1e-12)
        self.assertTrue(np.allclose(proj.r_star, [1.5, 0.5, 1.0], atol=1e-9))

        # Extreme shift stress test [-40, +40, 0] converges cleanly
        stress = ps.retract_kl_constant_moment(np.ones(3), [-40.0, 40.0, 0.0], pi, b)
        self.assertTrue(stress.converged)
        self.assertLess(stress.moment_linf_residual, 1e-12)

        # Zero observed moments yield 0.0 malignant retention (never r_base = 1.0)
        z_tgt = ps.TranscriptomicDistiller.compute_mil_kl_malignant_targets(np.ones(3), [0.0, 0.0], pi, b)
        self.assertEqual(float(z_tgt[0]), 0.0)

        # Infeasible moments raise ValueError by default instead of silently leaking r_base
        with self.assertRaises(ValueError):
            ps.TranscriptomicDistiller.compute_mil_kl_malignant_targets(np.ones(3), [0.5, 0.8], pi, b)

        tgt_nan, audit = ps.TranscriptomicDistiller.compute_mil_kl_malignant_targets(
            np.ones((2, 3)), [[0.0, 0.0], [0.5, 0.8]], pi, b, on_infeasible="nan", return_audit=True
        )
        self.assertEqual(float(tgt_nan[0]), 0.0)
        self.assertTrue(np.isnan(tgt_nan[1]))
        self.assertEqual(audit["status_counts"]["converged_zero_boundary"], 1)
        self.assertEqual(audit["status_counts"]["infeasible"], 1)

        # Equal-gate 2-compartment call raises ValueError (rank-1 operator)
        with self.assertRaises(ValueError):
            ps.deconfound_two_compartment_retention([0.5], [0.25], [0.6], b_malignant=0.5, b_bystander=0.5)

        # Partial 4-gene input rejected by default min_genes_per_multi_module=3
        sparse_expr = {g: [1.0, 2.0, 3.0] for g in ("CD36", "MCL1", "NDUFA4", "BCL2")}
        with self.assertRaises(ValueError):
            ps.score_frozen_persisterscope(sparse_expr, n_samples=3)

        # Out-of-sample single-specimen scoring works via fit_cohort_gene_standardizer
        rng = np.random.default_rng(77)
        all_genes = [g for mod in ps.CANONICAL_MODULE_ORDER for g in ps.CANONICAL_4PATHWAY_GENES[mod]]
        ref_expr = {g: rng.normal(5.0, 1.5, size=20) for g in all_genes}
        ref_stats = ps.fit_cohort_gene_standardizer(ref_expr, n_samples=20)
        single_expr = {g: np.array([ref_expr[g][0]]) for g in all_genes}
        s_one = ps.score_frozen_persisterscope(
            single_expr, n_samples=1, reference_gene_stats=ref_stats, require_complete_panel=True
        )
        s_batch = ps.score_frozen_persisterscope(
            ref_expr, n_samples=20, reference_gene_stats=ref_stats, require_complete_panel=True
        )
        self.assertAlmostEqual(float(s_one["scores"][0]), float(s_batch["scores"][0]), places=12)

    def test_planner_stopping_triage_lodo_and_cli_strict_json(self) -> None:
        # Already-certified query returns selected_action_id=None and selected_index=-1
        A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        hist = ps.MixturePoolObservation("done", A, np.array([0.2, 0.7]), np.array([0.01, 0.01]))
        cand = [ps.CandidatePool("c0", np.ones(3) / 3.0, 0.02, 0.01)]
        q = [ps.LinearQuery("r0_minus_r1", np.array([1.0, -1.0, 0.0]))]
        dec = ps.TwoStepProjectionPlanner(num_states=3).select_next_experiment(hist, cand, q)
        self.assertIsNone(dec.selected_action_id)
        self.assertEqual(dec.selected_index, -1)
        self.assertEqual(dec.unresolved_queries, ())

        # Triage all-referred case reports direct_blood_concordance=None and supports LODO CV
        tri_all = ps.BloodFirstGreyZoneCalibrator().fit([0.0, 0.2], [0.2, 0.0])
        self.assertEqual(tri_all.direct_blood_fraction, 0.0)
        self.assertEqual(tri_all.referral_fraction, 1.0)
        self.assertIsNone(tri_all.direct_blood_concordance)

        rng = np.random.default_rng(19)
        bm = rng.uniform(-0.1, 0.35, size=30)
        pb = bm + rng.normal(0.0, 0.03, size=30)
        lodo = ps.BloodFirstGreyZoneCalibrator(threshold_center=0.10, target_agreement=0.90).evaluate_leave_one_donor_out(pb, bm)
        self.assertEqual(lodo["evaluation_mode"], "leave_one_donor_out")
        self.assertAlmostEqual(float(lodo["direct_blood_fraction"]) + float(lodo["referral_fraction"]), 1.0, places=12)

        # CLI --help for root and all 8 subcommands, C_MP/C_MSP with --prior-lower/--prior-upper, and strict JSON on conflict
        for help_args in (
            ["--help"],
            ["fit-counts", "--help"],
            ["retract-kl", "--help"],
            ["certify", "--help"],
            ["plan-pools", "--help"],
            ["select-wells", "--help"],
            ["score-rna", "--help"],
            ["audit-pk", "--help"],
            ["plasticity-bound", "--help"],
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    cli_main(help_args)
            self.assertEqual(cm.exception.code, 0)

        repo_root = Path(__file__).resolve().parents[1]
        demo_json = repo_root / "examples" / "data" / "mixture_pools_demo.json"
        for aset in ("C_MP", "C_MSP"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main([
                    "certify",
                    "--input", str(demo_json),
                    "--assumption-set", aset,
                    "--prior-lower", "0.05,0.05,0.05,0.05",
                    "--prior-upper", "1.20,1.20,1.20,1.20",
                ])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(len(parsed), 3)

        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "conflict.json"
            cpath.write_text(
                json.dumps({
                    "num_states": 3,
                    "pools": [{"pool_id": "p", "operator": [[1, 0, 0], [1, 0, 0]], "y_obs": [0.3, 0.7], "half_width": [0.01, 0.01]}],
                    "queries": [{"name": "q", "contrast": [1, -1, 0]}],
                }),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["certify", "--input", str(cpath), "--assumption-set", "C_M"])
            self.assertEqual(rc, 0)
            rows = json.loads(buf.getvalue(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            self.assertEqual(rows[0]["state"], "incompatible_conflict")
            self.assertIsNone(rows[0]["lower_bound"])
            self.assertAlmostEqual(rows[0]["min_inflation_alpha"], 20.0, places=6)

    def test_followup_review_edge_cases_and_verifiable_certificates(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        df = pd.read_csv(repo_root / "examples" / "data" / "plate_counts_demo.csv")

        # 1. Zero-count DMSO controls are rejected by default, and excluded from informative rank if allowed
        df_zero_ctrl = df.copy()
        mask = (df_zero_ctrl["drug_id"] == "DMSO") & df_zero_ctrl["specimen_id"].isin(["SPEC_01", "SPEC_02"])
        df_zero_ctrl.loc[mask, ["n_all", "n_gate"]] = 0
        with self.assertRaises(ValueError):
            ps.fit_plate_counts_table(df_zero_ctrl, strict_convergence=True)

        pi_base = np.eye(6, 3, dtype=np.float64) + 0.1
        pi_base /= pi_base.sum(axis=1, keepdims=True)
        n_all_d = np.array([0, 0, 1800, 1750, 1900, 1850], dtype=np.int64)
        n_gate_d = np.array([0, 0, 950, 820, 700, 620], dtype=np.int64)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            cal_relaxed = ps.VehicleBaselineCalibrator().fit(
                np.arange(6), pi_base, n_all_d, n_gate_d, allow_zero_vehicle_yield=True
            )
        self.assertLessEqual(cal_relaxed.jacobian_rank, 4)
        self.assertFalse(cal_relaxed.is_locally_identifiable)
        self.assertTrue(any("4 informative specimen(s)" in str(w.message) for w in ws))

        # Single treated well with zero cells remains completely valid
        df_zero_treated = df.copy()
        tr_idx = int(np.flatnonzero(df_zero_treated["concentration_um"] > 0)[0])
        df_zero_treated.loc[tr_idx, ["n_all", "n_gate"]] = 0
        fit_zt = ps.fit_plate_counts_table(df_zero_treated, strict_convergence=True)
        self.assertTrue(fit_zt["optimizer_converged"])

        # 2. Replicate weight invariance on per-well counts & area_offset scaling on pooled counts
        pi_1 = np.ones((1, 3), dtype=np.float64) / 3.0
        Z_1, E_1 = np.ones((1, 3, 2), dtype=np.float64), np.ones((1, 2), dtype=np.float64)
        b_1, lam_1 = np.array([0.9, 0.5, 0.1]), np.array([1000.0])

        m_two = ps.ZeroDoseCountMIL(num_states=3, latent_dim=2).fit(
            Z_1, E_1, pi_1, b_1, lam_1, np.zeros(2, dtype=int), np.zeros(2, dtype=int), np.ones(2),
            np.array([500, 500]), np.array([250, 250]), replicate_weights=np.ones(2), strict_convergence=True,
        )
        m_wt2 = ps.ZeroDoseCountMIL(num_states=3, latent_dim=2).fit(
            Z_1, E_1, pi_1, b_1, lam_1, np.zeros(1, dtype=int), np.zeros(1, dtype=int), np.ones(1),
            np.array([500]), np.array([250]), replicate_weights=np.array([2.0]), strict_convergence=True,
        )
        m_pool = ps.ZeroDoseCountMIL(num_states=3, latent_dim=2).fit(
            Z_1, E_1, pi_1, b_1, lam_1, np.zeros(1, dtype=int), np.zeros(1, dtype=int), np.ones(1),
            np.array([1000]), np.array([500]), area_offset=np.array([2.0]), strict_convergence=True,
        )
        r_two = float(m_two.predict_retentions(Z_1, E_1, [0], [0], [1.0])[0] @ pi_1[0])
        r_wt2 = float(m_wt2.predict_retentions(Z_1, E_1, [0], [0], [1.0])[0] @ pi_1[0])
        r_pool = float(m_pool.predict_retentions(Z_1, E_1, [0], [0], [1.0])[0] @ pi_1[0])
        self.assertAlmostEqual(r_two, r_wt2, places=10)
        self.assertAlmostEqual(r_two, r_pool, places=3)

        # 3. Solver-free Farkas conflict witness verification with equality multipliers
        cert = ps.PolyhedralCertifier(3)
        q = ps.LinearQuery("r0_minus_half", np.array([1.0, 0.0, 0.0]), offset=0.5)
        pools = [
            ps.MixturePoolObservation(f"p{i}", np.array([[1.0, 0.0, 0.0]]), np.array([y]), np.array([0.01]))
            for i, y in enumerate([0.1, 0.1, 0.7])
        ]
        c_conf = cert.certify_query(pools, q, ps.AssumptionSet.C_MS, sharing_eps=0.32)
        self.assertEqual(c_conf.state, ps.EpistemicState.INCOMPATIBLE_CONFLICT)
        assert c_conf.farkas_witness is not None
        G, h, E, f, lo, hi, *_ = cert._assemble_polytope(pools, ps.AssumptionSet.C_MS, sharing_eps=0.32)
        verified_margin = ps.verify_farkas_conflict_witness(c_conf.farkas_witness, G, h, lo, hi, A_eq=E, b_eq=f)
        self.assertGreater(verified_margin, 0.0199)
        self.assertAlmostEqual(verified_margin, c_conf.farkas_witness.dual_contradiction_margin, places=12)

        # 4. Per-pool P*K priors across certify_lattice and tiny positive half-widths (1e-9 -> 2e8)
        per_pool_bounds = (np.zeros(6), np.array([0.85, 1.0, 1.0, 0.95, 1.0, 1.0]))
        lat = cert.certify_lattice(pools[:2], q, target_pool_index=1, prior_bounds=per_pool_bounds)
        self.assertEqual(set(lat.keys()), set(ps.AssumptionSet))
        for cert_a in lat.values():
            self.assertEqual(cert_a.state, ps.EpistemicState.CERTIFIED_NEGATIVE)

        tiny_pool = ps.MixturePoolObservation("p", np.array([[1.0, 0.0, 0.0]] * 2), np.array([0.3, 0.7]), np.full(2, 1e-9))
        w_tiny = cert.certify_query([tiny_pool], q).farkas_witness
        assert w_tiny is not None and w_tiny.min_inflation_alpha is not None
        self.assertEqual(w_tiny.inflation_status, "finite")
        self.assertLess(abs(w_tiny.min_inflation_alpha - 2.0e8) / 2.0e8, 1e-9)

        # 5. Box-constrained KL 250-case random feasible stress suite
        res_simple = ps.retract_onto_observed_moments(
            np.array([0.05, 0.7, 1.4]),
            np.stack([np.array([0.5, 0.25, 0.25]), np.array([0.5, 0.25, 0.25]) * np.array([0.55, 0.9, 0.1])]) @ np.array([1.0, 0.2, 0.1]),
            np.array([0.5, 0.25, 0.25]),
            np.array([0.55, 0.9, 0.1]),
            r_max=1.5,
        )
        assert res_simple is not None
        self.assertTrue(res_simple.converged)
        self.assertLess(res_simple.moment_linf_residual, 1e-11)

        rng = np.random.default_rng(384)
        for _ in range(250):
            pi_r = rng.dirichlet(np.ones(3))
            b_r = rng.uniform(0.01, 0.99, 3)
            feas_r = rng.uniform(0.02, 1.49, 3)
            prior_r = rng.uniform(0.02, 1.49, 3)
            m_r = np.stack([pi_r, pi_r * b_r]) @ feas_r
            out_r = ps.retract_onto_observed_moments(prior_r, m_r, pi_r, b_r, r_max=1.5)
            assert out_r is not None
            self.assertTrue(out_r.converged)
            self.assertLess(out_r.moment_linf_residual, 1e-10)
            self.assertLessEqual(float(np.max(out_r.r_star)), 1.5 + 1e-12)



if __name__ == "__main__":
    unittest.main()
