#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example 01: Vehicle-anchored dual-channel count learning & constant-moment KL retraction."""

import numpy as np

from persisterscope import (
    VehicleBaselineCalibrator,
    ZeroDoseCountMIL,
    forward_channel_moments,
    joint_dual_channel_loglik,
    retract_kl_constant_moment,
)


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Calibrate untreated DMSO yields and shared gate positivities across 6 specimens (K=3 states)
    pi_base = np.array(
        [
            [0.50, 0.30, 0.20],
            [0.20, 0.25, 0.55],
            [0.65, 0.20, 0.15],
            [0.15, 0.60, 0.25],
            [0.35, 0.15, 0.50],
            [0.25, 0.50, 0.25],
        ],
        dtype=np.float64,
    )
    true_b = np.array([0.93, 0.86, 0.04], dtype=np.float64)
    spec_idx_dmso = np.repeat(np.arange(6), 3)
    n_all_dmso = rng.poisson(2000, size=spec_idx_dmso.size)
    q0_true = (pi_base @ true_b)[spec_idx_dmso]
    n_gate_dmso = rng.binomial(n_all_dmso, q0_true)

    cal = VehicleBaselineCalibrator().fit(spec_idx_dmso, pi_base, n_all_dmso, n_gate_dmso)
    print(f"[Vehicle Calibration] Jacobian rank = {cal.jacobian_rank}/5")
    print(f"[Vehicle Calibration] Estimated gate positivities b = {np.round(cal.b_gate, 3)}")

    # 2. Fit zero-dose-anchored dual-channel count MIL model and verify exact r_k(d, 0) == 1
    Z_states = rng.standard_normal((6, 3, 4))
    E_drugs = rng.standard_normal((4, 5))
    s_idx = rng.integers(0, 6, size=48)
    d_idx = rng.integers(0, 4, size=48)
    concs = rng.choice([0.0, 0.2, 1.0, 5.0], size=48)

    r_synth = np.exp(-0.35 * np.log1p(concs)[:, None] * np.array([[1.3, 0.5, 0.15]]))
    mu_synth, q_synth = forward_channel_moments(r_synth, cal.pi_dmso[s_idx], cal.b_gate, cal.lambda_0[s_idx])
    n_all_obs = rng.poisson(np.maximum(mu_synth, 1.0))
    n_gate_obs = rng.binomial(n_all_obs, np.clip(q_synth, 0.01, 0.99))

    model = ZeroDoseCountMIL(num_states=3, latent_dim=8).fit(
        Z_states, E_drugs, cal.pi_dmso, cal.b_gate, cal.lambda_0, s_idx, d_idx, concs, n_all_obs, n_gate_obs
    )
    r_zero = model.predict_retentions(
        Z_states, E_drugs, np.arange(6), np.zeros(6, dtype=int), np.zeros(6, dtype=np.float64)
    )
    print(f"[Zero-Dose Identity]  max |r_k(d, 0) - 1| = {np.max(np.abs(r_zero - 1.0)):.2e}")

    # 3. Apply a biological prior shift via exact 2-multiplier constant-moment KL retraction
    r_base = np.array([0.42, 0.58, 0.91], dtype=np.float64)
    delta_prior = np.array([-0.65, +0.65, 0.00], dtype=np.float64)
    pi_spec = cal.pi_dmso[0]

    kl_res = retract_kl_constant_moment(r_base, delta_prior, pi_spec, cal.b_gate)
    mu_before, q_before = forward_channel_moments(r_base, pi_spec, cal.b_gate, cal.lambda_0[0])
    mu_after, q_after = forward_channel_moments(kl_res.r_star, pi_spec, cal.b_gate, cal.lambda_0[0])
    ll_drift = abs(
        float(joint_dual_channel_loglik(1100, 620, mu_after, q_after))
        - float(joint_dual_channel_loglik(1100, 620, mu_before, q_before))
    )
    print(f"[KL Retraction]       r_base -> r_star = {np.round(r_base, 3)} -> {np.round(kl_res.r_star, 3)}")
    print(f"[KL Retraction]       Moment residual = {kl_res.moment_linf_residual:.2e}, LogLik drift = {ll_drift:.2e}")


if __name__ == "__main__":
    main()
