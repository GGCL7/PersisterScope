# -*- coding: utf-8 -*-
"""Constant-moment Kullback-Leibler retraction (unbounded and box-constrained).

Projects exploratory biological prior shifts onto the constant-count manifold
{r : A_p r == m^(0)} via damped two-variable Newton ascent on the concave
Lagrangian dual, with explicit convergence verification, boundary-face handling
and box-constrained [0, r_max]^K projection.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from scipy.optimize import linprog, minimize

from persisterscope.types import KLRetractionResult

_HIGHS_OPTS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


def moment_operator(pi_dmso: np.ndarray, b_gate: Optional[np.ndarray] = None) -> np.ndarray:
    """Constructs the 2 x K (or 1 x K) linear moment operator A_p = [pi^T; (pi * b)^T]."""
    pi = np.asarray(pi_dmso, dtype=np.float64).reshape(-1)
    if np.any(pi < 0.0) or float(np.sum(pi)) <= 0.0:
        raise ValueError("pi_dmso must be non-negative with positive sum.")
    pi = pi / float(np.sum(pi))
    if b_gate is None:
        return pi.reshape(1, -1)
    b = np.asarray(b_gate, dtype=np.float64).reshape(-1)
    if b.size != pi.size:
        raise ValueError(f"b_gate length {b.size} must match pi_dmso length {pi.size}")
    active = pi > 0.0
    if float(np.max(b[active]) - np.min(b[active])) < 1e-10:
        return pi.reshape(1, -1)
    return np.vstack([pi, pi * b])


def compute_oblique_kl_projector(
    pi_dmso: np.ndarray,
    r_base: np.ndarray,
    b_gate: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Computes the W-weighted Riemannian Fisher oblique projector P_KL = I - C(C^T W C)^+ C^T W."""
    pi = np.asarray(pi_dmso, dtype=np.float64).reshape(-1)
    pi = pi / float(np.sum(pi))
    r0 = np.maximum(np.asarray(r_base, dtype=np.float64).reshape(-1), 1e-15)
    K = pi.size
    W = np.diag(pi * r0)
    active = pi > 0.0
    if b_gate is None or float(np.max(np.asarray(b_gate)[active]) - np.min(np.asarray(b_gate)[active])) < 1e-10:
        C = np.ones((K, 1), dtype=np.float64)
    else:
        b = np.asarray(b_gate, dtype=np.float64).reshape(K)
        C = np.column_stack([np.ones(K, dtype=np.float64), b])
    gram_inv = np.linalg.pinv(C.T @ W @ C, rcond=1e-13)
    return np.eye(K, dtype=np.float64) - C @ gram_inv @ (C.T @ W)


def retract_kl_constant_moment(
    r_base: np.ndarray,
    delta_prior: np.ndarray,
    pi_dmso: np.ndarray,
    b_gate: Optional[np.ndarray] = None,
    tol: float = 1e-14,
    max_iter: int = 80,
    strict: bool = False,
) -> KLRetractionResult:
    """Solves exact unbounded constant-moment generalized KL retraction (Csiszar I-projection).

    Minimizes over r in R_{>=0}^K:
        sum_{k=1}^K pi_k [ r_k log(r_k / (r_k^(0) exp(Delta_k))) - r_k + r_k^(0) exp(Delta_k) ]
    subject to:
        A_p r == m^(0) := A_p r^(0).
    """
    r0_in = np.asarray(r_base, dtype=np.float64).reshape(-1)
    delta = np.asarray(delta_prior, dtype=np.float64).reshape(-1)
    pi_in = np.asarray(pi_dmso, dtype=np.float64).reshape(-1)
    K = pi_in.size
    if r0_in.size != K or delta.size != K:
        raise ValueError("r_base, delta_prior and pi_dmso must have identical length K.")
    if not (np.all(np.isfinite(r0_in)) and np.all(np.isfinite(delta)) and np.all(np.isfinite(pi_in))):
        raise ValueError("r_base, delta_prior and pi_dmso must be finite.")
    if np.any(r0_in <= 0.0):
        raise ValueError("retract_kl_constant_moment requires strictly positive interior r_base > 0.")
    if np.any(pi_in < 0.0) or float(np.sum(pi_in)) <= 0.0:
        raise ValueError("pi_dmso must be non-negative with positive sum.")

    pi = pi_in / float(np.sum(pi_in))
    active = pi > 1e-15

    single_channel = b_gate is None or (
        float(np.max(np.asarray(b_gate)[active]) - np.min(np.asarray(b_gate)[active])) < 1e-10
    )
    if single_channel:
        C_full = np.ones((K, 1), dtype=np.float64)
        A_full = pi.reshape(1, K)
    else:
        b = np.asarray(b_gate, dtype=np.float64).reshape(K)
        C_full = np.column_stack([np.ones(K, dtype=np.float64), b])
        A_full = np.vstack([pi, pi * b])

    C = C_full[active]
    r0 = r0_in[active]
    delta_act = delta[active]
    pi_act = pi[active]
    m_target = A_full @ r0_in
    w0 = pi_act * r0

    # Shift-compensated initialization keeps exponents near 0 even for large |delta| (e.g. +-40)
    gram_unw = C.T @ C
    lam = -np.linalg.pinv(gram_unw, rcond=1e-13) @ (C.T @ delta_act)

    def _dual_and_grad(lam_vec: np.ndarray):
        exponent = np.clip(delta_act + C @ lam_vec, -500.0, 500.0)
        w = w0 * np.exp(exponent)
        dual_val = -float(np.sum(w)) + float(lam_vec @ m_target)
        grad = m_target - C.T @ w
        return dual_val, grad, w

    n_steps = 0
    for step in range(1, int(max_iter) + 1):
        dual_val, grad, w = _dual_and_grad(lam)
        if float(np.max(np.abs(grad))) <= tol:
            break
        n_steps = step
        H = C.T @ (w[:, None] * C)
        reg = 1e-15 * max(1.0, float(np.trace(H)))
        H_reg = H + reg * np.eye(H.shape[0], dtype=np.float64)
        direction = np.linalg.solve(H_reg, grad)

        slope = float(grad @ direction)
        if slope <= 0.0:
            direction = grad / max(float(np.linalg.norm(H_reg)), 1.0)
            slope = float(grad @ direction)

        zeta = 1.0
        for _ in range(45):
            cand_lam = lam + zeta * direction
            cand_dual, _, _ = _dual_and_grad(cand_lam)
            if np.isfinite(cand_dual) and cand_dual >= dual_val + 1e-4 * zeta * slope - 1e-15:
                lam = cand_lam
                break
            zeta *= 0.5
        else:
            lam = lam + zeta * direction

    r_star = r0_in.copy()
    exp_final = np.clip(delta_act + C @ lam, -500.0, 500.0)
    r_star[active] = r0 * np.exp(exp_final)
    if np.any(~active):
        r_star[~active] = r0_in[~active] * np.exp(np.clip(delta[~active], -50.0, 50.0))

    m_ach = A_full @ r_star
    mom_res = float(np.max(np.abs(m_ach - m_target)))
    kkt_res = float(np.max(np.abs(pi_act * (np.log(r_star[active]) - np.log(r0) - delta_act - C @ lam))))
    conv_thresh = max(100.0 * float(tol), 1e-10)
    converged = bool(np.isfinite(mom_res) and np.isfinite(kkt_res) and mom_res <= conv_thresh and kkt_res <= conv_thresh)
    status = "converged_interior" if converged else "max_iter_unconverged"

    if strict and not converged:
        raise RuntimeError(
            f"KL retraction failed to converge within {max_iter} steps "
            f"(moment residual={mom_res:.3e}, KKT residual={kkt_res:.3e})."
        )

    r_unshift = r0 * np.exp(np.clip(delta_act, -500.0, 500.0))
    kl_val = float(
        np.sum(pi_act * (r_star[active] * (np.log(r_star[active]) - np.log(r_unshift)) - r_star[active] + r_unshift))
    )
    lam_out = np.array([lam[0], 0.0], dtype=np.float64) if single_channel else lam.copy()

    return KLRetractionResult(
        r_star=r_star,
        lambda_star=lam_out,
        moments_target=m_target,
        moments_achieved=m_ach,
        moment_linf_residual=mom_res,
        kkt_stationarity_residual=kkt_res,
        kl_divergence=max(0.0, kl_val),
        newton_iterations=n_steps,
        tangent_projector=compute_oblique_kl_projector(pi, r0_in, b_gate),
        converged=converged,
        status=status,
    )


def _solve_box_kl_on_support(
    q_prior: np.ndarray,
    pi_sup: np.ndarray,
    C_sup: np.ndarray,
    m_rem: np.ndarray,
    r_max: float,
    tol: float,
    max_iter: int = 100,
) -> Tuple[np.ndarray, np.ndarray, int, bool]:
    """Solves box-constrained generalized KL on active free support `0 <= r_k <= r_max`:
        min_{0 <= r <= r_max} sum_k pi_k [r_k log(r_k / q_k) - r_k + q_k]  s.t.  C_sup^T (pi_sup * r) == m_rem.

    Combines shift-compensated damped dual Newton ascent (with positive curvature floor across
    saturated kinks) and an exact strictly-convex primal fallback + KKT dual recovery so boundary-adjacent
    feasible inputs converge reliably while preserving strict residual verification.
    """
    q = np.maximum(q_prior, 1e-15)
    rm = float(r_max)
    n_f, m_c = C_sup.shape
    A_f = (C_sup * pi_sup[:, None]).T  # (m_c, n_f)

    # Initialize near a strictly feasible interior point r_0 in (0, r_max) via LP slack maximization
    c_sl = np.r_[np.zeros(n_f), -1.0]
    A_eq_sl = np.column_stack([A_f, np.zeros((m_c, 1))])
    A_ub_sl = np.vstack([
        np.column_stack([-np.eye(n_f), np.ones((n_f, 1))]),
        np.column_stack([np.eye(n_f), np.ones((n_f, 1))]),
    ])
    b_ub_sl = np.r_[np.zeros(n_f), np.full(n_f, rm)]
    lp_sl = linprog(
        c_sl,
        A_ub=A_ub_sl,
        b_ub=b_ub_sl,
        A_eq=A_eq_sl,
        b_eq=m_rem,
        bounds=[(0.0, rm)] * n_f + [(0.0, 0.5 * rm)],
        method="highs-ds",
        options=_HIGHS_OPTS,
    )
    if lp_sl.status == 0 and lp_sl.x is not None:
        r_feas0 = np.clip(lp_sl.x[:n_f], 1e-12, rm - 1e-12)
        lam = np.linalg.lstsq(C_sup, np.log(r_feas0 / q), rcond=None)[0]
    else:
        r_feas0 = np.full(n_f, 0.5 * rm, dtype=np.float64)
        lam = -np.linalg.pinv(C_sup.T @ C_sup, rcond=1e-13) @ (C_sup.T @ np.log(q))

    def _dual_grad_hess(lam_vec: np.ndarray):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            cl = np.clip(C_sup @ lam_vec, -500.0, 500.0)
            u = q * np.exp(cl)
            free = u < rm
            r_cur = np.where(free, u, rm)
            term_free = -u
            term_cap = rm * np.log(rm / q) - rm - rm * cl
            dual_val = float(lam_vec @ m_rem + np.sum(pi_sup * np.where(free, term_free, term_cap)))
            grad = m_rem - C_sup.T @ (pi_sup * r_cur)
            # Soft curvature floor prevents rank collapse when >=2 coordinates transiently saturate u >= r_max
            w_true = np.where(free, pi_sup * u, 0.0)
            if int(np.sum(free)) < m_c:
                w_hess = np.maximum(w_true, 1e-3 * rm * pi_sup)
            else:
                w_hess = np.maximum(w_true, 1e-12 * pi_sup)
            H = C_sup.T @ (w_hess[:, None] * C_sup)
            return dual_val, grad, H, r_cur

    n_steps = 0
    for step in range(1, int(max_iter) + 1):
        dual_val, grad, H, _ = _dual_grad_hess(lam)
        if float(np.max(np.abs(grad))) <= tol:
            break
        n_steps = step
        reg = max(1e-12, 1e-11 * float(np.trace(H)))
        H_reg = H + reg * np.eye(m_c, dtype=np.float64)
        try:
            direction = np.linalg.solve(H_reg, grad)
        except np.linalg.LinAlgError:
            direction = grad
        slope = float(grad @ direction)
        if not np.isfinite(slope) or slope <= 0.0:
            direction = grad
            slope = float(grad @ direction)

        accepted = False
        zeta = 1.0
        for _ in range(45):
            cand_lam = lam + zeta * direction
            cand_dual, _, _, _ = _dual_grad_hess(cand_lam)
            if np.isfinite(cand_dual) and cand_dual >= dual_val + 1e-4 * zeta * slope - 1e-15:
                lam = cand_lam
                accepted = True
                break
            zeta *= 0.5

        if not accepted:
            # Backtrack along steepest ascent direction instead of taking a rejected Newton jump
            g_norm = max(float(np.linalg.norm(grad)), 1e-12)
            g_dir = grad / g_norm
            g_slope = float(grad @ g_dir)
            zeta_g = 1.0
            for _ in range(45):
                cand_lam = lam + zeta_g * g_dir
                cand_dual, _, _, _ = _dual_grad_hess(cand_lam)
                if np.isfinite(cand_dual) and cand_dual >= dual_val + 1e-4 * zeta_g * g_slope - 1e-15:
                    lam = cand_lam
                    break
                zeta_g *= 0.5
            else:
                break

    _, grad_f, _, r_f = _dual_grad_hess(lam)
    target_tol = max(100.0 * tol, 1e-10)
    if float(np.max(np.abs(grad_f))) > target_tol:
        def _neg_dual(lv: np.ndarray):
            dv, gv, _, _ = _dual_grad_hess(lv)
            if not (np.isfinite(dv) and np.all(np.isfinite(gv))):
                return 1e30, np.zeros_like(lv)
            return -dv, -gv

        opt = minimize(_neg_dual, lam, jac=True, method="L-BFGS-B", options={"gtol": 1e-13, "ftol": 1e-15, "maxiter": 200})
        lam = opt.x
        n_steps += int(opt.nit)
        _, grad_f, _, r_f = _dual_grad_hess(lam)

    # Independent strictly-convex primal fallback when semismooth dual kinks stall near active box caps
    if float(np.max(np.abs(grad_f))) > target_tol:
        log_q = np.log(q)

        def _primal_kl(r_vec: np.ndarray) -> float:
            rs = np.maximum(r_vec, 1e-300)
            return float(np.sum(pi_sup * (r_vec * (np.log(rs) - log_q) - r_vec + q)))

        def _primal_grad(r_vec: np.ndarray) -> np.ndarray:
            rs = np.maximum(r_vec, 1e-300)
            return pi_sup * (np.log(rs) - log_q)

        p_opt = minimize(
            _primal_kl,
            r_feas0,
            jac=_primal_grad,
            method="SLSQP",
            bounds=[(0.0, rm)] * n_f,
            constraints={"type": "eq", "fun": lambda rv: A_f @ rv - m_rem, "jac": lambda rv: A_f},
            options={"ftol": 1e-15, "maxiter": 300},
        )
        r_cand = np.clip(p_opt.x, 0.0, rm)
        p_res = float(np.max(np.abs(A_f @ r_cand - m_rem)))
        if p_res < float(np.max(np.abs(grad_f))):
            # Recover consistent KKT dual multipliers lam from interior & capped coordinates
            int_mask = (r_cand > 1e-11) & (r_cand < rm - 1e-9)
            cap_mask = r_cand >= rm - 1e-9
            zero_mask = r_cand <= 1e-11
            if int(np.sum(int_mask)) >= m_c:
                lam_rec = np.linalg.lstsq(C_sup[int_mask], np.log(r_cand[int_mask] / q[int_mask]), rcond=None)[0]
            else:
                # Solve small feasibility LP for dual multipliers matching KKT active-set signs
                A_eq_d = C_sup[int_mask] if np.any(int_mask) else None
                b_eq_d = np.log(r_cand[int_mask] / q[int_mask]) if np.any(int_mask) else None
                ub_rows_d, ub_rhs_d = [], []
                if np.any(cap_mask):
                    ub_rows_d.append(-C_sup[cap_mask])
                    ub_rhs_d.append(-np.log(rm / q[cap_mask]))
                if np.any(zero_mask):
                    ub_rows_d.append(C_sup[zero_mask])
                    ub_rhs_d.append(np.log(1e-12 / q[zero_mask]))
                A_ub_d = np.vstack(ub_rows_d) if ub_rows_d else None
                b_ub_d = np.concatenate(ub_rhs_d) if ub_rhs_d else None
                d_lp = linprog(
                    np.zeros(m_c),
                    A_ub=A_ub_d,
                    b_ub=b_ub_d,
                    A_eq=A_eq_d,
                    b_eq=b_eq_d,
                    bounds=[(-500.0, 500.0)] * m_c,
                    method="highs-ds",
                    options=_HIGHS_OPTS,
                )
                lam_rec = d_lp.x if (d_lp.status == 0 and d_lp.x is not None) else lam
            r_f = r_cand
            lam = lam_rec
            n_steps += int(p_opt.nit)
            grad_f = m_rem - A_f @ r_f

    conv = bool(float(np.max(np.abs(grad_f))) <= max(100.0 * tol, 1e-9))
    return r_f, lam, n_steps, conv


def retract_onto_observed_moments(
    r_prior: np.ndarray,
    moments_observed: np.ndarray,
    pi_dmso: np.ndarray,
    b_gate: np.ndarray,
    r_max: Optional[float] = 1.5,
    tol: float = 1e-13,
) -> Optional[KLRetractionResult]:
    """Minimizes generalized KL(r || r_prior) onto observed moments A_p r == m_obs.

    - When `r_max` is a finite float (default `1.5`), enforces `0 <= r_k <= r_max` exactly.
    - When `r_max is None`, solves over the unbounded non-negative orthant `r_k >= 0`.
    - Handles boundary solutions (such as `m_obs == [0, 0]` -> `r* = 0`, or zero gated moment
      forcing marker-positive states to zero, or active upper caps `r_k* = r_max`).
    - Returns `None` when no vector in the domain satisfies `A_p r == m_obs`.
    """
    pi_in = np.asarray(pi_dmso, dtype=np.float64).reshape(-1)
    if np.any(pi_in < 0.0) or float(np.sum(pi_in)) <= 0.0:
        raise ValueError("pi_dmso must be non-negative with positive sum.")
    pi = pi_in / float(np.sum(pi_in))
    b = np.asarray(b_gate, dtype=np.float64).reshape(-1)
    m_obs = np.asarray(moments_observed, dtype=np.float64).reshape(2)
    rp_in = np.asarray(r_prior, dtype=np.float64).reshape(-1)
    K = pi.size
    if b.size != K or rp_in.size != K:
        raise ValueError("r_prior, pi_dmso and b_gate must have matching length K.")
    if not (np.all(np.isfinite(m_obs)) and np.all(np.isfinite(rp_in))):
        raise ValueError("moments_observed and r_prior must be finite.")
    if np.any(m_obs < -1e-12):
        return None
    m_obs = np.maximum(m_obs, 0.0)
    rp = np.maximum(rp_in, 1e-12)
    A_p = np.vstack([pi, pi * b])

    # 1. Exact zero-total-moment boundary: sum_k pi_k r_k == 0 with r >= 0
    if m_obs[0] <= 1e-15:
        if m_obs[1] > 1e-12:
            return None
        r_zero = np.zeros(K, dtype=np.float64)
        r_zero[pi <= 1e-15] = (
            np.clip(rp_in[pi <= 1e-15], 0.0, float(r_max)) if r_max is not None else np.maximum(rp_in[pi <= 1e-15], 0.0)
        )
        m_ach = A_p @ r_zero
        kl_z = float(np.sum(pi * rp))
        return KLRetractionResult(
            r_star=r_zero,
            lambda_star=np.array([-np.inf, 0.0], dtype=np.float64),
            moments_target=m_obs,
            moments_achieved=m_ach,
            moment_linf_residual=float(np.max(np.abs(m_ach - m_obs))),
            kkt_stationarity_residual=0.0,
            kl_divergence=kl_z,
            newton_iterations=0,
            tangent_projector=np.zeros((K, K), dtype=np.float64),
            converged=True,
            status="converged_zero_boundary",
        )

    upper_bound = None if r_max is None else float(r_max)
    bounds_lp = [(0.0, upper_bound)] * K

    # 2. Check LP feasibility of {r in domain : A_p r == m_obs}
    feas_lp = linprog(np.zeros(K), A_eq=A_p, b_eq=m_obs, bounds=bounds_lp, method="highs-ds", options=_HIGHS_OPTS)
    if int(feas_lp.status) != 0 or feas_lp.x is None:
        return None

    # 3. Detect face-pinned coordinates (forced to 0 or forced to r_max across the entire feasible set)
    pinned_zero = np.zeros(K, dtype=bool)
    pinned_upper = np.zeros(K, dtype=bool)
    inactive = pi <= 1e-15

    for k in range(K):
        if inactive[k]:
            continue
        ek = np.zeros(K, dtype=np.float64)
        ek[k] = -1.0
        rmax_k = linprog(ek, A_eq=A_p, b_eq=m_obs, bounds=bounds_lp, method="highs-ds", options=_HIGHS_OPTS)
        if rmax_k.status == 0 and float(-rmax_k.fun) <= 1e-11:
            pinned_zero[k] = True
            continue
        if upper_bound is not None:
            ek_min = np.zeros(K, dtype=np.float64)
            ek_min[k] = 1.0
            rmin_k = linprog(ek_min, A_eq=A_p, b_eq=m_obs, bounds=bounds_lp, method="highs-ds", options=_HIGHS_OPTS)
            if rmin_k.status == 0 and float(rmin_k.fun) >= upper_bound - 1e-11:
                pinned_upper[k] = True

    r_star = np.zeros(K, dtype=np.float64)
    if upper_bound is not None:
        r_star[pinned_upper] = upper_bound
        r_star[inactive] = np.clip(rp[inactive], 0.0, upper_bound)
    else:
        r_star[inactive] = rp[inactive]

    free_mask = (~inactive) & (~pinned_zero) & (~pinned_upper)
    if not np.any(free_mask):
        m_ach = A_p @ r_star
        mom_res = float(np.max(np.abs(m_ach - m_obs)))
        if mom_res > 1e-8:
            return None
        terms = np.where(r_star > 0.0, r_star * np.log(np.maximum(r_star, 1e-30) / rp) - r_star + rp, rp)
        return KLRetractionResult(
            r_star=r_star,
            lambda_star=np.zeros(2, dtype=np.float64),
            moments_target=m_obs,
            moments_achieved=m_ach,
            moment_linf_residual=mom_res,
            kkt_stationarity_residual=0.0,
            kl_divergence=max(0.0, float(np.sum(pi * terms))),
            newton_iterations=0,
            tangent_projector=compute_oblique_kl_projector(pi, np.maximum(r_star, 1e-12), b),
            converged=True,
            status="converged_boundary_unique",
        )

    # Subtract pinned moment contributions and solve on free support
    m_rem = m_obs - A_p[:, ~free_mask] @ r_star[~free_mask]
    pi_f = pi[free_mask]
    b_f = b[free_mask]
    q_f = rp[free_mask]

    single_f = float(np.max(b_f) - np.min(b_f)) < 1e-10
    if single_f:
        C_f = np.ones(( int(np.sum(free_mask)), 1 ), dtype=np.float64)
        m_rem_use = m_rem[:1]
    else:
        C_f = np.column_stack([np.ones(int(np.sum(free_mask)), dtype=np.float64), b_f])
        m_rem_use = m_rem

    if upper_bound is None:
        # Unbounded Csiszar I-projection on free face
        pi_f_norm = pi_f / float(np.sum(pi_f))
        # Find positive anchor on free face
        n_f = int(np.sum(free_mask))
        A_f = (C_f * pi_f[:, None]).T
        c_sl = np.r_[np.zeros(n_f), -1.0]
        A_eq_sl = np.column_stack([A_f, np.zeros((A_f.shape[0], 1))])
        A_ub_sl = np.column_stack([-np.eye(n_f), np.ones((n_f, 1))])
        lp_sl = linprog(
            c_sl, A_ub=A_ub_sl, b_ub=np.zeros(n_f), A_eq=A_eq_sl, b_eq=m_rem_use,
            bounds=[(0.0, None)] * n_f + [(0.0, 1.0)], method="highs-ds", options=_HIGHS_OPTS
        )
        if lp_sl.status != 0 or lp_sl.x is None:
            return None
        r_anc_f = np.maximum(lp_sl.x[:n_f], 1e-12)
        sub = retract_kl_constant_moment(
            r_anc_f,
            np.log(q_f) - np.log(r_anc_f),
            pi_f_norm,
            None if single_f else b_f,
            tol=tol,
        )
        r_star[free_mask] = sub.r_star
        lam_out = sub.lambda_star
        n_it = sub.newton_iterations
        conv = sub.converged
        st_name = "converged_face_boundary" if np.any(pinned_zero) else sub.status
    else:
        r_f, lam_f, n_it, conv = _solve_box_kl_on_support(q_f, pi_f, C_f, m_rem_use, upper_bound, tol=tol)
        r_star[free_mask] = np.clip(r_f, 0.0, upper_bound)
        lam_out = np.array([lam_f[0], 0.0], dtype=np.float64) if single_f else lam_f.copy()
        hit_box = bool(np.any(pinned_zero) or np.any(pinned_upper) or np.any(r_star[free_mask] >= upper_bound - 1e-10))
        st_name = ("converged_box_boundary" if hit_box else "converged_interior") if conv else "max_iter_unconverged"

    m_ach = A_p @ r_star
    mom_res = float(np.max(np.abs(m_ach - m_obs)))
    conv = bool(conv and mom_res <= max(100.0 * float(tol), 1e-9))
    if not conv:
        st_name = "max_iter_unconverged"

    # Compute box-aware KKT stationarity residual on free interior coordinates
    cl_free = C_f @ (lam_out[:1] if single_f else lam_out)
    u_free = q_f * np.exp(np.clip(cl_free, -500.0, 500.0))
    if upper_bound is not None:
        r_kkt_expected = np.minimum(upper_bound, u_free)
    else:
        r_kkt_expected = u_free
    kkt_res = float(np.max(np.abs(r_star[free_mask] - r_kkt_expected)))

    terms = np.where(r_star > 0.0, r_star * np.log(np.maximum(r_star, 1e-30) / rp) - r_star + rp, rp)
    kl_val = max(0.0, float(np.sum(pi * terms)))

    return KLRetractionResult(
        r_star=r_star,
        lambda_star=lam_out,
        moments_target=m_obs,
        moments_achieved=m_ach,
        moment_linf_residual=mom_res,
        kkt_stationarity_residual=kkt_res,
        kl_divergence=kl_val,
        newton_iterations=n_it,
        tangent_projector=compute_oblique_kl_projector(pi, np.maximum(r_star, 1e-12), b),
        converged=conv,
        status=st_name,
    )
