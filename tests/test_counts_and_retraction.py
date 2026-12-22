# -*- coding: utf-8 -*-
"""Unit tests for dual-channel count likelihood, zero-dose anchoring and KL retraction."""

import unittest
import numpy as np

from persisterscope import (
    DonorPredictionIntervalCalibrator,
    VehicleBaselineCalibrator,
    ZeroDoseCountMIL,
    compute_oblique_kl_projector,
    forward_channel_moments,
    joint_dual_channel_loglik,
    log_bb_pmf,
    log_nb_pmf,
    retract_kl_constant_moment,
    retract_onto_observed_moments,
)


class TestCountsAndRetraction(unittest.TestCase):
    def test_joint_nb_bb_pmf_normalizes_to_unity_including_boundaries(self) -> None:
        n_grid = np.arange(0, 140, dtype=np.int64)
        for mu in (0.0, 4.5, 18.0):
            nb_mass = float(np.sum(np.exp(log_nb_pmf(n_grid, mu, phi=15.0))))
            self.assertLess(abs(nb_mass - 1.0), 1e-8)

        for n_tot in (0, 1, 12):
            g_grid = np.arange(0, n_tot + 1, dtype=np.int64)
            for q in (0.0, 0.35, 1.0):
                bb_mass = float(np.sum(np.exp(log_bb_pmf(g_grid, n_tot, q, kappa=30.0))))
                self.assertLess(abs(bb_mass - 1.0), 1e-12)

    def test_vehicle_baseline_jacobian_full_rank_and_zero_dose_identity(self) -> None:
        rng = np.random.default_rng(123)
        pi_base = np.array(
            [
                [0.60, 0.25, 0.15],
                [0.15, 0.65, 0.20],
                [0.20, 0.20, 0.60],
                [0.45, 0.15, 0.40],
                [0.30, 0.50, 0.20],
                [0.10, 0.35, 0.55],
            ],
            dtype=np.float64,
        )
        b_true = np.array([0.94, 0.85, 0.05], dtype=np.float64)
        s_idx = np.repeat(np.arange(6), 2)
        n_all = rng.poisson(1800, size=s_idx.size)
        n_gate = rng.binomial(n_all, (pi_base @ b_true)[s_idx])

        fit = VehicleBaselineCalibrator().fit(s_idx, pi_base, n_all, n_gate)
        self.assertEqual(fit.jacobian_rank, 5)
        self.assertTrue(fit.is_locally_identifiable)
        self.assertTrue(fit.optimizer_converged)

        Z = rng.standard_normal((6, 3, 4))
        E = rng.standard_normal((3, 4))
        obs_s = rng.integers(0, 6, size=30)
        obs_d = rng.integers(0, 3, size=30)
        concs = rng.choice([0.0, 0.5, 2.0], size=30)
        n_all_tr = rng.poisson(1200, size=30)
        q_tr = np.clip((fit.pi_dmso @ fit.b_gate)[obs_s], 0.05, 0.95)
        n_gate_tr = rng.binomial(n_all_tr, q_tr)
        model = ZeroDoseCountMIL(num_states=3, latent_dim=4).fit(
            Z, E, fit.pi_dmso, fit.b_gate, fit.lambda_0, obs_s, obs_d, concs,
            n_all_tr, n_gate_tr, max_iter=1500
        )
        self.assertTrue(model.converged_)
        r_zero = model.predict_retentions(Z, E, np.arange(6), np.zeros(6, dtype=int), np.zeros(6))
        self.assertLess(float(np.max(np.abs(r_zero - 1.0))), 1e-15)

    def test_constant_moment_kl_retraction_and_riemannian_limit(self) -> None:
        r0 = np.array([0.38, 0.62, 0.88, 0.74], dtype=np.float64)
        pi = np.array([0.30, 0.30, 0.25, 0.15], dtype=np.float64)
        b = np.array([0.95, 0.89, 0.06, 0.03], dtype=np.float64)
        delta = np.array([-0.80, +0.75, -0.10, +0.20], dtype=np.float64)

        res = retract_kl_constant_moment(r0, delta, pi, b)
        self.assertTrue(res.converged)
        self.assertLess(res.moment_linf_residual, 1e-13)
        self.assertLess(res.kkt_stationarity_residual, 1e-13)

        mu0, q0 = forward_channel_moments(r0, pi, b, lambda_0=2000.0)
        mu1, q1 = forward_channel_moments(res.r_star, pi, b, lambda_0=2000.0)
        ll_diff = abs(
            float(joint_dual_channel_loglik(1200, 610, mu1, q1))
            - float(joint_dual_channel_loglik(1200, 610, mu0, q0))
        )
        self.assertLess(ll_diff, 1e-11)

        # Riemannian tangent limit d/deps log r*(eps * delta) |_{eps=0} == P_KL delta
        eps = 1e-7
        r_eps = retract_kl_constant_moment(r0, eps * delta, pi, b).r_star
        fd_tangent = (np.log(r_eps) - np.log(r0)) / eps
        P_kl = compute_oblique_kl_projector(pi, r0, b)
        self.assertLess(float(np.max(np.abs(fd_tangent - P_kl @ delta))), 1e-5)

    def test_kl_anchor_invariance_and_donor_pi_calibrator(self) -> None:
        pi = np.array([0.40, 0.35, 0.25], dtype=np.float64)
        b = np.array([0.92, 0.88, 0.04], dtype=np.float64)
        r_true = np.array([0.30, 0.60, 0.90], dtype=np.float64)
        m_obs = np.array([float(pi @ r_true), float((pi * b) @ r_true)], dtype=np.float64)

        r_prior = np.array([0.55, 0.35, 0.85], dtype=np.float64)
        direct = retract_onto_observed_moments(r_prior, m_obs, pi, b, r_max=None)
        self.assertIsNotNone(direct)
        assert direct is not None

        # Starting from a different moment-compatible anchor r_true yields the identical unbounded I-projection
        via_true = retract_kl_constant_moment(r_true, np.log(r_prior) - np.log(r_true), pi, b)
        self.assertLess(float(np.max(np.abs(direct.r_star - via_true.r_star))), 1e-12)

        rng = np.random.default_rng(9)
        X = rng.standard_normal((24, 3))
        donors = [f"D_{i // 2}" for i in range(24)]
        y = 0.6 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 0.25, size=24)
        cal = DonorPredictionIntervalCalibrator(nominal_level=0.90).fit(X, y, donor_ids=donors)
        pred = cal.predict_interval(X[:4])
        self.assertTrue(np.all((pred["pi_upper"] - pred["pi_lower"]) > (pred["mean_ci_upper"] - pred["mean_ci_lower"])))


if __name__ == "__main__":
    unittest.main()
