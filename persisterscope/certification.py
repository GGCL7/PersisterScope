# -*- coding: utf-8 -*-
"""Assumption-attributed polyhedral certification and Phase-I Farkas conflict diagnosis.

Computes worst-case lower and upper bounds on subpopulation contrasts across the
four-set partial-identification lattice (C_M, C_MS, C_MP, C_MSP), keeping the target
functional identical across nested assumption sets and safeguarding bounds with
outward IEEE-754 weak-dual padding, primal witness verification and Phase-I Farkas
infeasibility certificates.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import OptimizeResult, linprog

from persisterscope.types import (
    AssumptionSet,
    ContrastCertificate,
    EpistemicState,
    FarkasConflictWitness,
    LinearQuery,
    MixturePoolObservation,
)

IEEE754_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) * 0.5
HIGHS_TIGHT_OPTIONS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


def _higham_pad(num_terms: int, scale: float) -> float:
    ku = min(0.25, float(max(num_terms, 4)) * IEEE754_UNIT_ROUNDOFF)
    gamma = ku / (1.0 - ku)
    return float(16.0 * gamma * max(1.0, scale))


def _max_primal_violation(
    x: np.ndarray,
    G_ub: np.ndarray,
    h_ub: np.ndarray,
    A_eq: Optional[np.ndarray],
    b_eq: Optional[np.ndarray],
    r_lower: np.ndarray,
    r_upper: np.ndarray,
) -> float:
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    viol = 0.0
    if G_ub.shape[0] > 0:
        viol = max(viol, float(np.max(np.maximum(0.0, (G_ub @ xv) - h_ub))))
    if A_eq is not None and b_eq is not None and A_eq.shape[0] > 0:
        viol = max(viol, float(np.max(np.abs((A_eq @ xv) - b_eq))))
    viol = max(viol, float(np.max(np.maximum(0.0, r_lower - xv))))
    viol = max(viol, float(np.max(np.maximum(0.0, xv - r_upper))))
    return viol


def _verified_weak_dual_min(
    res: OptimizeResult,
    c_min: np.ndarray,
    G_ub: np.ndarray,
    h_ub: np.ndarray,
    A_eq: Optional[np.ndarray],
    b_eq: Optional[np.ndarray],
    r_lower: np.ndarray,
    r_upper: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Computes a rigorous outward-padded weak-dual lower bound for `min c^T x`.

    For any x in [r_lower, r_upper] satisfying G_ub x <= h_ub and A_eq x == b_eq,
    and any dual multipliers y >= 0, nu in R^k:
        c^T x >= -y^T h_ub - nu^T b_eq + sum_j min_{x_j in [l_j, u_j]} d_j x_j,
    where d = c + G_ub^T y + A_eq^T nu.
    Does NOT clamp raw_dual down to primal_val when primal_val is slightly infeasible,
    preserving the weak-duality emptiness test L_dual > U_dual.
    """
    primal_val = float(res.fun)
    marg_ub = getattr(getattr(res, "ineqlin", None), "marginals", None)
    if marg_ub is None or G_ub.shape[0] == 0:
        y = np.zeros(G_ub.shape[0], dtype=np.float64)
    else:
        y = np.maximum(0.0, -np.asarray(marg_ub, dtype=np.float64).reshape(-1))

    d = c_min + (G_ub.T @ y if G_ub.shape[0] > 0 else np.zeros_like(c_min))
    eq_dual_term = 0.0
    eq_scale = 0.0
    if A_eq is not None and b_eq is not None and A_eq.shape[0] > 0:
        marg_eq = getattr(getattr(res, "eqlin", None), "marginals", None)
        nu = (
            np.zeros(A_eq.shape[0], dtype=np.float64)
            if marg_eq is None
            else -np.asarray(marg_eq, dtype=np.float64).reshape(-1)
        )
        d = d + A_eq.T @ nu
        eq_dual_term = float(-nu @ b_eq)
        eq_scale = float(np.abs(nu) @ np.abs(b_eq))

    box_term = np.where(d >= 0.0, d * r_lower, d * r_upper)
    ub_dual_term = float(-y @ h_ub) if G_ub.shape[0] > 0 else 0.0
    raw_dual = ub_dual_term + eq_dual_term + float(np.sum(box_term))
    ub_scale = float(np.abs(y) @ np.abs(h_ub)) if G_ub.shape[0] > 0 else 0.0
    scale = ub_scale + eq_scale + float(np.sum(np.abs(box_term))) + abs(raw_dual)
    n_eq = 0 if A_eq is None else A_eq.shape[0]
    pad = _higham_pad(G_ub.shape[0] + n_eq + c_min.size, scale)
    dual_safe = raw_dual - pad
    gap = abs(primal_val - raw_dual)
    return dual_safe, primal_val, gap, pad


def extract_farkas_conflict_witness(
    G_ub: np.ndarray,
    h_ub: np.ndarray,
    r_lower: np.ndarray,
    r_upper: np.ndarray,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    constraint_labels: Optional[Sequence[str]] = None,
    farkas_tol: float = 1e-12,
) -> FarkasConflictWitness:
    """Solves bounded Phase-I LP and independently verifies the Farkas dual contradiction margin."""
    m, n = G_ub.shape
    labels = tuple(f"row_{i}" for i in range(m)) if constraint_labels is None else tuple(constraint_labels)

    if np.any(r_lower > r_upper + farkas_tol):
        margin = float(np.max(r_lower - r_upper))
        return FarkasConflictWitness(
            is_infeasible=True,
            dual_contradiction_margin=margin,
            measurement_weights=np.zeros(m, dtype=np.float64),
            conflicting_constraint_indices=(),
            constraint_labels=labels,
        )

    if m == 0 and (A_eq is None or A_eq.shape[0] == 0):
        return FarkasConflictWitness(False, 0.0, np.zeros(0, dtype=np.float64), (), constraint_labels=labels)

    # Convert equalities E x == f into two inequalities E x <= f and -E x <= -f for unified Phase-I slab relaxation
    has_eq = A_eq is not None and b_eq is not None and A_eq.shape[0] > 0
    m_eq = int(A_eq.shape[0]) if has_eq else 0  # type: ignore[union-attr]
    G_all_list = [G_ub] if m > 0 else []
    h_all_list = [h_ub] if m > 0 else []
    if has_eq:
        G_all_list.extend([A_eq, -A_eq])  # type: ignore[list-item]
        h_all_list.extend([b_eq, -b_eq])  # type: ignore[list-item]
    G_all = np.vstack(G_all_list)
    h_all = np.concatenate(h_all_list)
    m_all = G_all.shape[0]

    # Phase-I primal problem: min s >= 0 subject to G_all x - s * 1 <= h_all, r_lower <= x <= r_upper
    c_p1 = np.r_[np.zeros(n, dtype=np.float64), 1.0]
    A_p1 = np.column_stack([G_all, -np.ones((m_all, 1), dtype=np.float64)])
    bounds_p1 = list(zip(r_lower.tolist(), r_upper.tolist())) + [(0.0, None)]
    res = linprog(c_p1, A_ub=A_p1, b_ub=h_all, bounds=bounds_p1, method="highs-ds", options=HIGHS_TIGHT_OPTIONS)
    if res.status != 0 or res.x is None:
        return FarkasConflictWitness(False, 0.0, np.zeros(m, dtype=np.float64), (), constraint_labels=labels)

    marg = getattr(getattr(res, "ineqlin", None), "marginals", None)
    y_all = np.maximum(0.0, -np.asarray(marg, dtype=np.float64).reshape(m_all)) if marg is not None else np.zeros(m_all)
    y_ub_raw = y_all[:m].copy()
    if m_eq > 0:
        nu_eq_raw = y_all[m : m + m_eq] - y_all[m + m_eq : m + 2 * m_eq]
    else:
        nu_eq_raw = np.zeros(0, dtype=np.float64)

    # Joint L1 normalization across inequality and net equality multipliers preserves exact dual margin scale
    joint_l1 = float(np.sum(y_ub_raw) + np.sum(np.abs(nu_eq_raw)))
    if joint_l1 > 0.0:
        y_ub_norm = y_ub_raw / joint_l1
        nu_eq_norm = nu_eq_raw / joint_l1
    else:
        y_ub_norm = y_ub_raw
        nu_eq_norm = nu_eq_raw

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        gt_comb = -(G_ub.T @ y_ub_norm) if m > 0 else np.zeros(n, dtype=np.float64)
        rhs_comb = float(y_ub_norm @ h_ub) if m > 0 else 0.0
        rhs_abs = float(np.abs(y_ub_norm) @ np.abs(h_ub)) if m > 0 else 0.0
        if m_eq > 0 and A_eq is not None and b_eq is not None:
            gt_comb = gt_comb - (A_eq.T @ nu_eq_norm)
            rhs_comb += float(nu_eq_norm @ b_eq)
            rhs_abs += float(np.abs(nu_eq_norm) @ np.abs(b_eq))
        box_sup = np.where(gt_comb >= 0.0, gt_comb * r_upper, gt_comb * r_lower)
        tau_raw = float(-rhs_comb - np.sum(box_sup))
        pad = _higham_pad(m + m_eq + n, float(rhs_abs + np.sum(np.abs(box_sup))))
        tau_verified = tau_raw - pad

    active_idx = tuple(int(i) for i in np.flatnonzero(y_ub_norm > 1e-6))
    active_labels = tuple(labels[i] for i in active_idx if i < len(labels))

    return FarkasConflictWitness(
        is_infeasible=bool(tau_verified > farkas_tol),
        dual_contradiction_margin=max(0.0, float(tau_verified)),
        measurement_weights=y_ub_norm,
        conflicting_constraint_indices=active_idx,
        constraint_labels=active_labels,
        equality_weights=nu_eq_norm,
    )


def verify_farkas_conflict_witness(
    witness: FarkasConflictWitness,
    G_ub: np.ndarray,
    h_ub: np.ndarray,
    r_lower: np.ndarray,
    r_upper: np.ndarray,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    include_fp64_padding: bool = True,
) -> float:
    """Independently evaluates the Farkas dual contradiction margin without running an LP solver."""
    y_ub = np.asarray(witness.measurement_weights, dtype=np.float64).reshape(-1)
    if np.any(y_ub < -1e-15):
        raise ValueError("Farkas inequality multipliers measurement_weights must be non-negative.")
    y_ub = np.maximum(0.0, y_ub)
    nu_eq = np.asarray(witness.equality_weights, dtype=np.float64).reshape(-1)
    n = r_lower.size
    m = G_ub.shape[0]
    m_eq = 0 if A_eq is None else int(A_eq.shape[0])

    gt_comb = -(G_ub.T @ y_ub) if m > 0 else np.zeros(n, dtype=np.float64)
    rhs_comb = float(y_ub @ h_ub) if m > 0 else 0.0
    rhs_abs = float(np.abs(y_ub) @ np.abs(h_ub)) if m > 0 else 0.0
    if m_eq > 0 and A_eq is not None and b_eq is not None:
        if nu_eq.size != m_eq:
            raise ValueError(f"Expected equality_weights of length {m_eq}, got {nu_eq.size}.")
        gt_comb = gt_comb - (A_eq.T @ nu_eq)
        rhs_comb += float(nu_eq @ b_eq)
        rhs_abs += float(np.abs(nu_eq) @ np.abs(b_eq))
    box_sup = np.where(gt_comb >= 0.0, gt_comb * r_upper, gt_comb * r_lower)
    raw = float(-rhs_comb - np.sum(box_sup))
    if not include_fp64_padding:
        return raw
    pad = _higham_pad(m + m_eq + n, float(rhs_abs + np.sum(np.abs(box_sup))))
    return raw - pad


class PolyhedralCertifier:
    """Certifies worst-case subpopulation contrasts across the four-set assumption lattice.

    Target invariance rule:
      - If `target_pool_index` is an int `p* in {0, ..., P-1}` (default `0`), all four sets
        (`C_M`, `C_MS`, `C_MP`, `C_MSP`) evaluate `c_q^T r_{p*} - offset` on that exact pool `p*`.
      - If `target_pool_index is None`, all four sets evaluate the weighted cross-pool mean
        `sum_{p=0}^{P-1} w_p (c_q^T r_p) - offset`.
    Because adding cross-pool sharing or prior bounds only shrinks the feasible set for the
    same target vector, feasible nested sets never invert a certified direction.
    """

    def __init__(
        self,
        num_states: int,
        r_max: float = 1.5,
        solver_tol: float = 1e-7,
        feas_tol: float = 1e-9,
        cross_check_ipm: bool = True,
    ) -> None:
        self.num_states = int(num_states)
        self.r_max = float(r_max)
        self.solver_tol = float(solver_tol)
        self.feas_tol = float(feas_tol)
        self.cross_check_ipm = bool(cross_check_ipm)

    def _normalize_pool_weights(
        self,
        n_pools: int,
        pool_weights: Optional[Sequence[float]],
    ) -> np.ndarray:
        if pool_weights is None:
            return np.full(n_pools, 1.0 / float(n_pools), dtype=np.float64)
        w = np.asarray(pool_weights, dtype=np.float64).reshape(-1)
        if w.size != n_pools or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError(f"pool_weights must be {n_pools} non-negative numbers with positive sum.")
        return w / float(np.sum(w))

    def _parse_prior_bounds(
        self,
        prior_bounds: Optional[Tuple[np.ndarray, np.ndarray]],
        n_total_pools: int,
        single_pool_index: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        K = self.num_states
        n_out = 1 if single_pool_index is not None else n_total_pools
        r_lo_base = np.zeros(n_out * K, dtype=np.float64)
        r_hi_base = np.full(n_out * K, self.r_max, dtype=np.float64)
        if prior_bounds is None:
            return r_lo_base, r_hi_base
        lo_in = np.asarray(prior_bounds[0], dtype=np.float64).reshape(-1)
        hi_in = np.asarray(prior_bounds[1], dtype=np.float64).reshape(-1)
        if lo_in.size == K and hi_in.size == K:
            lo_full = np.tile(lo_in, n_total_pools)
            hi_full = np.tile(hi_in, n_total_pools)
        elif lo_in.size == n_total_pools * K and hi_in.size == n_total_pools * K:
            lo_full = lo_in
            hi_full = hi_in
        else:
            raise ValueError(f"prior_bounds arrays must have length K={K} or P*K={n_total_pools * K}.")
        if single_pool_index is not None:
            p = int(single_pool_index)
            lo_sel = lo_full[p * K : (p + 1) * K]
            hi_sel = hi_full[p * K : (p + 1) * K]
        else:
            lo_sel = lo_full
            hi_sel = hi_full
        return np.maximum(r_lo_base, lo_sel), np.minimum(r_hi_base, hi_sel)

    def _assemble_polytope(
        self,
        pools: Sequence[MixturePoolObservation],
        assumption_set: AssumptionSet,
        target_pool_index: Optional[int] = 0,
        sharing_eps: float = 0.055,
        prior_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        pool_weights: Optional[Sequence[float]] = None,
        inflation_alpha: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray, str, List[str]]:
        """Builds linear system G_ub x <= h_ub, A_eq x == b_eq, r_lo <= x <= r_hi and full query vector c_full."""
        K = self.num_states
        P = len(pools)
        if P == 0:
            raise ValueError("At least one MixturePoolObservation is required.")
        if target_pool_index is not None and not (0 <= int(target_pool_index) < P):
            raise ValueError(f"target_pool_index={target_pool_index} out of range for {P} pools.")

        use_sharing = assumption_set in (AssumptionSet.C_MS, AssumptionSet.C_MSP) and P > 1
        use_prior = assumption_set in (AssumptionSet.C_MP, AssumptionSet.C_MSP)
        if use_prior and prior_bounds is None:
            raise ValueError(f"{assumption_set.value} requires explicit prior_bounds=(r_prior_lo, r_prior_hi).")

        w = self._normalize_pool_weights(P, pool_weights)

        # Single-pool scope when not sharing and a specific target_pool_index is queried
        if (not use_sharing) and (target_pool_index is not None):
            p_idx = int(target_pool_index)
            pool = pools[p_idx]
            A = np.atleast_2d(np.asarray(pool.operator, dtype=np.float64))
            if A.shape[1] != K:
                raise ValueError(f"Pool '{pool.pool_id}' operator has {A.shape[1]} columns, expected {K}.")
            y = np.asarray(pool.y_obs, dtype=np.float64).reshape(-1)
            hw = float(inflation_alpha) * np.asarray(pool.half_width, dtype=np.float64).reshape(-1)
            G_rows: List[np.ndarray] = []
            h_rows: List[float] = []
            labels: List[str] = []
            for row_i in range(A.shape[0]):
                if not np.isfinite(hw[row_i]):
                    continue
                G_rows.append(A[row_i])
                h_rows.append(float(y[row_i] + hw[row_i]))
                labels.append(f"{pool.pool_id}:row{row_i}:upper")
                G_rows.append(-A[row_i])
                h_rows.append(float(-(y[row_i] - hw[row_i])))
                labels.append(f"{pool.pool_id}:row{row_i}:lower")

            G_ub = np.vstack(G_rows) if G_rows else np.zeros((0, K), dtype=np.float64)
            h_ub = np.asarray(h_rows, dtype=np.float64)
            r_lo, r_hi = self._parse_prior_bounds(prior_bounds if use_prior else None, P, single_pool_index=p_idx)
            target_weights_on_x = np.eye(K, dtype=np.float64)
            return G_ub, h_ub, None, None, r_lo, r_hi, target_weights_on_x, str(pool.pool_id), labels

        # Multi-pool representation: x = [r_0, ..., r_{P-1}] (if not use_sharing) or [r_0, ..., r_{P-1}, r_bar]
        n_vars = (P + 1) * K if use_sharing else P * K
        G_rows = []
        h_rows = []
        labels = []

        for p_idx, pool in enumerate(pools):
            A = np.atleast_2d(np.asarray(pool.operator, dtype=np.float64))
            if A.shape[1] != K:
                raise ValueError(f"Pool '{pool.pool_id}' operator has {A.shape[1]} columns, expected {K}.")
            y = np.asarray(pool.y_obs, dtype=np.float64).reshape(-1)
            hw = float(inflation_alpha) * np.asarray(pool.half_width, dtype=np.float64).reshape(-1)
            for row_i in range(A.shape[0]):
                if not np.isfinite(hw[row_i]):
                    continue
                g_pos = np.zeros(n_vars, dtype=np.float64)
                g_pos[p_idx * K : (p_idx + 1) * K] = A[row_i]
                G_rows.append(g_pos)
                h_rows.append(float(y[row_i] + hw[row_i]))
                labels.append(f"{pool.pool_id}:row{row_i}:upper")
                G_rows.append(-g_pos)
                h_rows.append(float(-(y[row_i] - hw[row_i])))
                labels.append(f"{pool.pool_id}:row{row_i}:lower")

        A_eq: Optional[np.ndarray] = None
        b_eq: Optional[np.ndarray] = None
        r_lo_p, r_hi_p = self._parse_prior_bounds(prior_bounds if use_prior else None, P)

        if use_sharing:
            bar_offset = P * K
            for p_idx, pool in enumerate(pools):
                for k in range(K):
                    g_diff = np.zeros(n_vars, dtype=np.float64)
                    g_diff[p_idx * K + k] = 1.0
                    g_diff[bar_offset + k] = -1.0
                    G_rows.append(g_diff)
                    h_rows.append(float(sharing_eps))
                    labels.append(f"{pool.pool_id}:state{k}:share_upper")
                    G_rows.append(-g_diff)
                    h_rows.append(float(sharing_eps))
                    labels.append(f"{pool.pool_id}:state{k}:share_lower")

            # Enforce exact weighted-mean identity r_bar_k == sum_p w_p r_{p,k}
            A_eq = np.zeros((K, n_vars), dtype=np.float64)
            b_eq = np.zeros(K, dtype=np.float64)
            for k in range(K):
                for p_idx in range(P):
                    A_eq[k, p_idx * K + k] = float(w[p_idx])
                A_eq[k, bar_offset + k] = -1.0

            r_lo = np.r_[r_lo_p, np.zeros(K, dtype=np.float64)]
            r_hi = np.r_[r_hi_p, np.full(K, self.r_max, dtype=np.float64)]
        else:
            r_lo = r_lo_p
            r_hi = r_hi_p

        G_ub = np.vstack(G_rows) if G_rows else np.zeros((0, n_vars), dtype=np.float64)
        h_ub = np.asarray(h_rows, dtype=np.float64)

        # Target map M_target (n_vars x K) such that c_full = M_target @ c_q acts on the EXACT requested target!
        target_map = np.zeros((n_vars, K), dtype=np.float64)
        if target_pool_index is not None:
            p_star = int(target_pool_index)
            target_map[p_star * K : (p_star + 1) * K, :] = np.eye(K, dtype=np.float64)
            scope = str(pools[p_star].pool_id)
        else:
            for p_idx in range(P):
                target_map[p_idx * K : (p_idx + 1) * K, :] = float(w[p_idx]) * np.eye(K, dtype=np.float64)
            scope = "weighted_mean"

        return G_ub, h_ub, A_eq, b_eq, r_lo, r_hi, target_map, scope, labels

    def compute_minimum_inflation_alpha(
        self,
        pools: Sequence[MixturePoolObservation],
        assumption_set: AssumptionSet = AssumptionSet.C_MS,
        target_pool_index: Optional[int] = 0,
        sharing_eps: float = 0.0,
        prior_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        pool_weights: Optional[Sequence[float]] = None,
    ) -> Tuple[Optional[float], str]:
        """Solves a single exact linear program for the minimum noise-bound inflation multiplier alpha* >= 1.0.

        Inflates measurement half-widths `h_i -> alpha * h_i` while holding physical box limits,
        `prior_bounds` and `sharing_eps` fixed. Returns `(None, "unrepairable_zero_half_width")`
        when zero half-widths or mutually contradictory prior box bounds prevent any finite alpha.
        """
        K = self.num_states
        P = len(pools)
        use_sharing = assumption_set in (AssumptionSet.C_MS, AssumptionSet.C_MSP) and P > 1
        use_prior = assumption_set in (AssumptionSet.C_MP, AssumptionSet.C_MSP)
        if use_prior and prior_bounds is None:
            raise ValueError(f"{assumption_set.value} requires explicit prior_bounds=(r_prior_lo, r_prior_hi).")

        w = self._normalize_pool_weights(P, pool_weights)
        single_only = (not use_sharing) and (target_pool_index is not None)
        active_pools = (
            [(0, pools[int(target_pool_index)])]
            if single_only
            else list(enumerate(pools))
        )
        P_act = len(active_pools)
        r_lo_p, r_hi_p = self._parse_prior_bounds(
            prior_bounds if use_prior else None,
            P,
            single_pool_index=int(target_pool_index) if single_only else None,
        )
        if np.any(r_lo_p > r_hi_p + 1e-12):
            return None, "incompatible_box_bounds"

        # Collect finite half-widths to scale excess slack beta = h_scale * (alpha - 1.0) >= 0 to O(1)
        finite_hws: List[float] = []
        for _, pool in active_pools:
            hw_vec = np.asarray(pool.half_width, dtype=np.float64).reshape(-1)
            for val in hw_vec:
                if np.isfinite(val):
                    if val < 0.0:
                        raise ValueError("Measurement half_width must be non-negative.")
                    finite_hws.append(float(val))
        h_scale = max(finite_hws) if finite_hws else 0.0
        if h_scale == 0.0:
            return None, "unrepairable_zero_half_width"

        # Variables: [r_active (P_act*K), (optional r_bar (K)), beta (1)] where alpha = 1.0 + beta / h_scale
        n_state_vars = (P_act + 1) * K if use_sharing else P_act * K
        beta_idx = n_state_vars
        n_vars = n_state_vars + 1

        G_rows: List[np.ndarray] = []
        h_rows: List[float] = []

        for local_p, (_, pool) in enumerate(active_pools):
            A = np.atleast_2d(np.asarray(pool.operator, dtype=np.float64))
            y = np.asarray(pool.y_obs, dtype=np.float64).reshape(-1)
            hw = np.asarray(pool.half_width, dtype=np.float64).reshape(-1)
            for row_i in range(A.shape[0]):
                if not np.isfinite(hw[row_i]):
                    continue
                h_i = float(hw[row_i])
                h_rel = h_i / h_scale
                # A_i r_p - (h_i / h_scale) * beta <= y_i + h_i
                g_u = np.zeros(n_vars, dtype=np.float64)
                g_u[local_p * K : (local_p + 1) * K] = A[row_i]
                g_u[beta_idx] = -h_rel
                G_rows.append(g_u)
                h_rows.append(float(y[row_i]) + h_i)

                # -A_i r_p - (h_i / h_scale) * beta <= -y_i + h_i
                g_l = np.zeros(n_vars, dtype=np.float64)
                g_l[local_p * K : (local_p + 1) * K] = -A[row_i]
                g_l[beta_idx] = -h_rel
                G_rows.append(g_l)
                h_rows.append(float(-y[row_i]) + h_i)

        A_eq: Optional[np.ndarray] = None
        b_eq: Optional[np.ndarray] = None
        if use_sharing:
            bar_offset = P_act * K
            for local_p in range(P_act):
                for k in range(K):
                    g_p = np.zeros(n_vars, dtype=np.float64)
                    g_p[local_p * K + k] = 1.0
                    g_p[bar_offset + k] = -1.0
                    G_rows.append(g_p)
                    h_rows.append(float(sharing_eps))

                    g_n = np.zeros(n_vars, dtype=np.float64)
                    g_n[local_p * K + k] = -1.0
                    g_n[bar_offset + k] = 1.0
                    G_rows.append(g_n)
                    h_rows.append(float(sharing_eps))

            A_eq = np.zeros((K, n_vars), dtype=np.float64)
            b_eq = np.zeros(K, dtype=np.float64)
            for k in range(K):
                for local_p in range(P_act):
                    A_eq[k, local_p * K + k] = float(w[local_p])
                A_eq[k, bar_offset + k] = -1.0
            bounds = list(zip(r_lo_p.tolist(), r_hi_p.tolist())) + [(0.0, self.r_max)] * K + [(0.0, None)]
        else:
            bounds = list(zip(r_lo_p.tolist(), r_hi_p.tolist())) + [(0.0, None)]

        G_ub = np.vstack(G_rows) if G_rows else np.zeros((0, n_vars), dtype=np.float64)
        h_ub = np.asarray(h_rows, dtype=np.float64)
        c_obj = np.zeros(n_vars, dtype=np.float64)
        c_obj[beta_idx] = 1.0

        res = linprog(
            c_obj, A_ub=G_ub, b_ub=h_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
            method="highs-ds", options=HIGHS_TIGHT_OPTIONS
        )
        if int(res.status) == 0 and res.x is not None:
            beta_star = max(0.0, float(res.x[beta_idx]))
            return 1.0 + beta_star / h_scale, "finite"
        if int(res.status) == 2:
            return None, "unrepairable_zero_half_width"
        return None, "solver_unresolved"

    def _compute_flip_radius_details(
        self,
        pools: Sequence[MixturePoolObservation],
        query: LinearQuery,
        target_pool_index: Optional[int] = 0,
        prior_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        pool_weights: Optional[Sequence[float]] = None,
    ) -> Tuple[Optional[float], Optional[float], bool]:
        """Computes `(h_crit, min_feasibility_eps, is_unbounded)` under cross-pool sharing.

        - `min_feasibility_eps`: smallest `eps >= 0` for which the multi-pool system is feasible
          (`None` if base observations/priors are incompatible for all `eps >= 0`).
        - `h_crit`: defined when the system is feasible at `eps = 0` (`min_feasibility_eps == 0`).
          Equals `0.0` if already uncertified at `eps = 0`, finite `eps* > 0` if touching the tie
          band at `eps*`, or `None` with `is_unbounded=True` if certified even without sharing (`eps -> inf`).
        """
        K = self.num_states
        P = len(pools)
        if P <= 1:
            return None, None, False

        w = self._normalize_pool_weights(P, pool_weights)
        r_lo_p, r_hi_p = self._parse_prior_bounds(prior_bounds, P)
        if np.any(r_lo_p > r_hi_p + 1e-12):
            return None, None, False

        # Variables: [r_0 .. r_{P-1}, r_bar, eps] of dimension (P+1)*K + 1
        bar_offset = P * K
        eps_idx = (P + 1) * K
        n_vars = (P + 1) * K + 1

        G_rows: List[np.ndarray] = []
        h_rows: List[float] = []
        for p_idx, pool in enumerate(pools):
            A = np.atleast_2d(np.asarray(pool.operator, dtype=np.float64))
            y = np.asarray(pool.y_obs, dtype=np.float64).reshape(-1)
            hw = np.asarray(pool.half_width, dtype=np.float64).reshape(-1)
            for row_i in range(A.shape[0]):
                if not np.isfinite(hw[row_i]):
                    continue
                g_pos = np.zeros(n_vars, dtype=np.float64)
                g_pos[p_idx * K : (p_idx + 1) * K] = A[row_i]
                G_rows.append(g_pos)
                h_rows.append(float(y[row_i] + hw[row_i]))
                G_rows.append(-g_pos)
                h_rows.append(float(-(y[row_i] - hw[row_i])))

        for p_idx in range(P):
            for k in range(K):
                g_p = np.zeros(n_vars, dtype=np.float64)
                g_p[p_idx * K + k] = 1.0
                g_p[bar_offset + k] = -1.0
                g_p[eps_idx] = -1.0
                G_rows.append(g_p)
                h_rows.append(0.0)

                g_n = np.zeros(n_vars, dtype=np.float64)
                g_n[p_idx * K + k] = -1.0
                g_n[bar_offset + k] = 1.0
                g_n[eps_idx] = -1.0
                G_rows.append(g_n)
                h_rows.append(0.0)

        A_eq = np.zeros((K, n_vars), dtype=np.float64)
        b_eq = np.zeros(K, dtype=np.float64)
        for k in range(K):
            for p_idx in range(P):
                A_eq[k, p_idx * K + k] = float(w[p_idx])
            A_eq[k, bar_offset + k] = -1.0

        G_ub = np.vstack(G_rows) if G_rows else np.zeros((0, n_vars), dtype=np.float64)
        h_ub = np.asarray(h_rows, dtype=np.float64)
        bounds = list(zip(r_lo_p.tolist(), r_hi_p.tolist())) + [(0.0, self.r_max)] * K + [(0.0, None)]

        c_eps = np.zeros(n_vars, dtype=np.float64)
        c_eps[eps_idx] = 1.0
        res_feas = linprog(
            c_eps, A_ub=G_ub, b_ub=h_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
            method="highs-ds", options=HIGHS_TIGHT_OPTIONS
        )
        if int(res_feas.status) != 0 or res_feas.x is None:
            return None, None, False

        eps_feas = max(0.0, float(res_feas.x[eps_idx]))
        if eps_feas > self.feas_tol:
            # Infeasible at eps = 0 => critical flip radius from eps = 0 is not applicable (None)
            return None, eps_feas, False

        aset_zero = AssumptionSet.C_MSP if prior_bounds is not None else AssumptionSet.C_MS
        cert0 = self.certify_query(
            pools,
            query,
            assumption_set=aset_zero,
            target_pool_index=target_pool_index,
            sharing_eps=0.0,
            prior_bounds=prior_bounds,
            pool_weights=pool_weights,
            compute_h_crit=False,
        )
        if cert0.state == EpistemicState.INCOMPATIBLE_CONFLICT or cert0.state == EpistemicState.SOLVER_UNRESOLVED:
            return None, eps_feas, False
        if cert0.certified_sign == 0:
            return 0.0, 0.0, False

        cq = np.asarray(query.contrast, dtype=np.float64).reshape(K)
        band = float(query.margin) + self.solver_tol
        g_tie = np.zeros(n_vars, dtype=np.float64)
        if target_pool_index is not None:
            p_star = int(target_pool_index)
            g_tie[p_star * K : (p_star + 1) * K] = cq if cert0.certified_sign > 0 else -cq
        else:
            for p_idx in range(P):
                g_tie[p_idx * K : (p_idx + 1) * K] = float(w[p_idx]) * (cq if cert0.certified_sign > 0 else -cq)

        rhs_tie = (float(query.offset) + band) if cert0.certified_sign > 0 else -(float(query.offset) - band)
        res_flip = linprog(
            c_eps,
            A_ub=np.vstack([G_ub, g_tie.reshape(1, n_vars)]),
            b_ub=np.r_[h_ub, rhs_tie],
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs-ds",
            options=HIGHS_TIGHT_OPTIONS,
        )
        if int(res_flip.status) == 0 and res_flip.x is not None:
            return max(0.0, float(res_flip.x[eps_idx])), 0.0, False
        if int(res_flip.status) == 2:
            # Target remains certified even without cross-pool sharing (no finite flip radius)
            return None, 0.0, True
        return None, 0.0, False

    def compute_critical_flip_radius(
        self,
        pools: Sequence[MixturePoolObservation],
        query: LinearQuery,
        target_pool_index: Optional[int] = 0,
        prior_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        pool_weights: Optional[Sequence[float]] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Computes exact `(critical_flip_radius, min_feasibility_eps)` by linear programming."""
        h_crit, eps_feas, _ = self._compute_flip_radius_details(
            pools,
            query,
            target_pool_index=target_pool_index,
            prior_bounds=prior_bounds,
            pool_weights=pool_weights,
        )
        return h_crit, eps_feas

    def certify_query(
        self,
        pools: Sequence[MixturePoolObservation],
        query: LinearQuery,
        assumption_set: AssumptionSet = AssumptionSet.C_M,
        target_pool_index: Optional[int] = 0,
        sharing_eps: float = 0.055,
        prior_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        pool_weights: Optional[Sequence[float]] = None,
        compute_h_crit: bool = True,
    ) -> ContrastCertificate:
        """Computes certified worst-case bounds [L_q, U_q] and discrete epistemic classification."""
        K = self.num_states
        cq = np.asarray(query.contrast, dtype=np.float64).reshape(K)
        G_ub, h_ub, A_eq, b_eq, r_lo, r_hi, target_map, scope, labels = self._assemble_polytope(
            pools,
            assumption_set=assumption_set,
            target_pool_index=target_pool_index,
            sharing_eps=sharing_eps,
            prior_bounds=prior_bounds,
            pool_weights=pool_weights,
        )

        c_full = target_map @ cq
        bounds = list(zip(r_lo.tolist(), r_hi.tolist()))

        def _conflict_or_unresolved() -> ContrastCertificate:
            witness = extract_farkas_conflict_witness(
                G_ub, h_ub, r_lo, r_hi, A_eq=A_eq, b_eq=b_eq, constraint_labels=labels
            )
            if witness.is_infeasible:
                alpha_star, alpha_status = self.compute_minimum_inflation_alpha(
                    pools,
                    assumption_set=assumption_set,
                    target_pool_index=target_pool_index,
                    sharing_eps=sharing_eps,
                    prior_bounds=prior_bounds,
                    pool_weights=pool_weights,
                )
                witness = FarkasConflictWitness(
                    is_infeasible=True,
                    dual_contradiction_margin=witness.dual_contradiction_margin,
                    measurement_weights=witness.measurement_weights,
                    conflicting_constraint_indices=witness.conflicting_constraint_indices,
                    min_inflation_alpha=alpha_star,
                    inflation_status=alpha_status,
                    constraint_labels=witness.constraint_labels,
                    equality_weights=witness.equality_weights,
                )
                return ContrastCertificate(
                    query_name=query.name,
                    assumption_set=assumption_set,
                    state=EpistemicState.INCOMPATIBLE_CONFLICT,
                    certified_sign=0,
                    lower_bound=None,
                    upper_bound=None,
                    primal_lower=None,
                    primal_upper=None,
                    indifference_margin=float(query.margin),
                    dual_padding=0.0,
                    primal_dual_gap=0.0,
                    farkas_witness=witness,
                    target_scope=scope,
                )
            return ContrastCertificate(
                query_name=query.name,
                assumption_set=assumption_set,
                state=EpistemicState.SOLVER_UNRESOLVED,
                certified_sign=0,
                lower_bound=None,
                upper_bound=None,
                primal_lower=None,
                primal_upper=None,
                indifference_margin=float(query.margin),
                dual_padding=0.0,
                primal_dual_gap=0.0,
                farkas_witness=None,
                target_scope=scope,
            )

        if np.any(r_lo > r_hi + 1e-12):
            return _conflict_or_unresolved()

        res_min = linprog(
            c_full, A_ub=G_ub, b_ub=h_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
            method="highs-ds", options=HIGHS_TIGHT_OPTIONS
        )
        if int(res_min.status) != 0 or res_min.x is None:
            return _conflict_or_unresolved()

        res_max = linprog(
            -c_full, A_ub=G_ub, b_ub=h_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
            method="highs-ds", options=HIGHS_TIGHT_OPTIONS
        )
        if int(res_max.status) != 0 or res_max.x is None:
            return _conflict_or_unresolved()

        L_dual, L_prim, gap_l, pad_l = _verified_weak_dual_min(res_min, c_full, G_ub, h_ub, A_eq, b_eq, r_lo, r_hi)
        neg_U_dual, neg_U_prim, gap_u, pad_u = _verified_weak_dual_min(res_max, -c_full, G_ub, h_ub, A_eq, b_eq, r_lo, r_hi)

        L_q = L_dual - float(query.offset)
        U_q = -neg_U_dual - float(query.offset)
        prim_lo = float(c_full @ res_min.x) - float(query.offset)
        prim_hi = float(c_full @ res_max.x) - float(query.offset)

        viol_min = _max_primal_violation(res_min.x, G_ub, h_ub, A_eq, b_eq, r_lo, r_hi)
        viol_max = _max_primal_violation(res_max.x, G_ub, h_ub, A_eq, b_eq, r_lo, r_hi)
        max_pad = float(max(pad_l, pad_u))

        # Guard against near-boundary empty sets (where unpadded dual lower > dual upper or primal witnesses violate slabs)
        raw_L = L_q + pad_l
        raw_U = U_q - pad_u
        if (raw_L > raw_U + 2.0 * max_pad) or (prim_lo > prim_hi + self.feas_tol) or (max(viol_min, viol_max) > self.feas_tol):
            return _conflict_or_unresolved()

        if self.cross_check_ipm:
            ipm_min = linprog(
                c_full, A_ub=G_ub, b_ub=h_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                method="highs-ipm", options=HIGHS_TIGHT_OPTIONS
            )
            ipm_max = linprog(
                -c_full, A_ub=G_ub, b_ub=h_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                method="highs-ipm", options=HIGHS_TIGHT_OPTIONS
            )
            if int(ipm_min.status) == 2 or int(ipm_max.status) == 2:
                return _conflict_or_unresolved()
            if int(ipm_min.status) == 0 and int(ipm_max.status) == 0 and ipm_min.x is not None and ipm_max.x is not None:
                L_ipm, _, _, pad_il = _verified_weak_dual_min(ipm_min, c_full, G_ub, h_ub, A_eq, b_eq, r_lo, r_hi)
                neg_U_ipm, _, _, pad_iu = _verified_weak_dual_min(ipm_max, -c_full, G_ub, h_ub, A_eq, b_eq, r_lo, r_hi)
                L_q = min(L_q, L_ipm - float(query.offset))
                U_q = max(U_q, -neg_U_ipm - float(query.offset))
                max_pad = max(max_pad, pad_il, pad_iu)

        if L_q > U_q:
            return _conflict_or_unresolved()

        band = float(query.margin) + self.solver_tol
        has_pos_wit = bool((viol_max <= self.feas_tol) and (prim_hi > band))
        has_neg_wit = bool((viol_min <= self.feas_tol) and (prim_lo < -band))

        if L_q > band and has_pos_wit:
            state = EpistemicState.CERTIFIED_POSITIVE
            sign = 1
        elif U_q < -band and has_neg_wit:
            state = EpistemicState.CERTIFIED_NEGATIVE
            sign = -1
        else:
            state = EpistemicState.UNCERTIFIED_ABSTAINED
            sign = 0

        h_crit: Optional[float] = None
        eps_feas: Optional[float] = None
        h_crit_unbounded = False
        if compute_h_crit and assumption_set in (AssumptionSet.C_MS, AssumptionSet.C_MSP) and len(pools) > 1:
            h_crit, eps_feas, h_crit_unbounded = self._compute_flip_radius_details(
                pools,
                query,
                target_pool_index=target_pool_index,
                prior_bounds=prior_bounds if assumption_set == AssumptionSet.C_MSP else None,
                pool_weights=pool_weights,
            )

        return ContrastCertificate(
            query_name=query.name,
            assumption_set=assumption_set,
            state=state,
            certified_sign=sign,
            lower_bound=float(L_q),
            upper_bound=float(U_q),
            primal_lower=float(prim_lo),
            primal_upper=float(prim_hi),
            indifference_margin=float(query.margin),
            dual_padding=max_pad,
            primal_dual_gap=float(max(gap_l, gap_u)),
            critical_flip_radius=h_crit,
            critical_flip_radius_unbounded=h_crit_unbounded,
            min_feasibility_eps=eps_feas,
            farkas_witness=None,
            target_scope=scope,
            has_verified_positive_witness=has_pos_wit,
            has_verified_negative_witness=has_neg_wit,
        )

    def certify_lattice(
        self,
        pools: Sequence[MixturePoolObservation],
        query: LinearQuery,
        target_pool_index: Optional[int] = 0,
        sharing_eps: float = 0.055,
        prior_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        pool_weights: Optional[Sequence[float]] = None,
    ) -> Dict[AssumptionSet, ContrastCertificate]:
        """Evaluates a query on the exact same target across all applicable assumption sets."""
        results: Dict[AssumptionSet, ContrastCertificate] = {}
        results[AssumptionSet.C_M] = self.certify_query(
            pools, query, AssumptionSet.C_M, target_pool_index=target_pool_index, pool_weights=pool_weights
        )
        results[AssumptionSet.C_MS] = self.certify_query(
            pools,
            query,
            AssumptionSet.C_MS,
            target_pool_index=target_pool_index,
            sharing_eps=sharing_eps,
            pool_weights=pool_weights,
        )
        if prior_bounds is not None:
            results[AssumptionSet.C_MP] = self.certify_query(
                pools,
                query,
                AssumptionSet.C_MP,
                target_pool_index=target_pool_index,
                prior_bounds=prior_bounds,
                pool_weights=pool_weights,
            )
            results[AssumptionSet.C_MSP] = self.certify_query(
                pools,
                query,
                AssumptionSet.C_MSP,
                target_pool_index=target_pool_index,
                sharing_eps=sharing_eps,
                prior_bounds=prior_bounds,
                pool_weights=pool_weights,
            )
        return results


def audit_retained_mass_widths(
    pi_dmso: np.ndarray,
    b_gate: np.ndarray,
    m_obs: np.ndarray,
    m_half_width: np.ndarray,
    r_max: float = 1.5,
) -> Dict[str, float]:
    """Compares worst-case interval widths of total malignant mass vs intra-malignant difference (Theorem 1.3).

    Assumes states k=0, 1 are malignant substates and state k=2 is non-malignant bystander.
    """
    pi = np.asarray(pi_dmso, dtype=np.float64).reshape(3)
    pi = pi / float(np.sum(pi))
    b = np.asarray(b_gate, dtype=np.float64).reshape(3)
    A_p = np.vstack([pi, pi * b])
    pool = MixturePoolObservation("specimen", A_p, np.asarray(m_obs).reshape(2), np.asarray(m_half_width).reshape(2))
    cert = PolyhedralCertifier(num_states=3, r_max=r_max)

    q_sum = LinearQuery("total_malignant_mass", np.array([pi[0], pi[1], 0.0], dtype=np.float64))
    q_diff = LinearQuery("substate_mass_difference", np.array([pi[0], -pi[1], 0.0], dtype=np.float64))
    c_sum = cert.certify_query([pool], q_sum, AssumptionSet.C_M)
    c_diff = cert.certify_query([pool], q_diff, AssumptionSet.C_M)

    if (
        c_sum.state in (EpistemicState.INCOMPATIBLE_CONFLICT, EpistemicState.SOLVER_UNRESOLVED)
        or c_sum.lower_bound is None
        or c_sum.upper_bound is None
        or c_diff.lower_bound is None
        or c_diff.upper_bound is None
    ):
        return {"feasible": 0.0, "total_malignant_width": np.nan, "substate_diff_width": np.nan, "ratio": np.nan}

    m1 = max(float(m_obs[0]), 1e-12)
    w_sum = (c_sum.upper_bound - c_sum.lower_bound) / m1
    w_diff = (c_diff.upper_bound - c_diff.lower_bound) / m1
    return {
        "feasible": 1.0,
        "total_malignant_width": float(w_sum),
        "substate_diff_width": float(w_diff),
        "ratio": float(w_diff / max(w_sum, 1e-15)),
    }
