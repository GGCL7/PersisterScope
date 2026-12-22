# -*- coding: utf-8 -*-
"""Experimental planning via 1D tie-band projection, 2D convex-hull lookahead and S6 active selection.

Implements:
  - Single tie-band projection (Theorem 2.1-2.2) reducing single-step expected certification
    gain to closed-form Gaussian tail intervals.
  - Segmented CDF Gauss-Legendre quadrature (`split8`) paired with exact node-wise 2D
    monotone-chain convex-hull slice clipping (Theorem 2.3 & Algorithm 2) for rolling
    two-step adaptive (`P2`) and open-loop (`Po`) planning.
  - Batch boundary-active primary biopsy well selection (`S6`, Algorithm 3) via sequential
    Sherman-Morrison inverse-design updates.
"""

from __future__ import annotations

from functools import lru_cache
import itertools as it
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr, ndtri

from persisterscope.types import (
    CandidatePool,
    LinearQuery,
    MixturePoolObservation,
    PlanningDecision,
)


@lru_cache(maxsize=16)
def _gauss_legendre_nodes(n: int) -> Tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(int(n))


def _gaussian_interval_prob(lo: np.ndarray | float, hi: np.ndarray | float, mean: np.ndarray | float, sd: np.ndarray | float) -> np.ndarray:
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    m_a = np.asarray(mean, dtype=np.float64)
    s_a = np.maximum(np.asarray(sd, dtype=np.float64), 1e-15)
    lo_b, hi_b, m_b, s_b = np.broadcast_arrays(lo_a, hi_a, m_a, s_a)
    out = np.zeros(lo_b.shape, dtype=np.float64)
    valid = hi_b > lo_b
    if np.any(valid):
        out[valid] = np.maximum(
            0.0,
            ndtr((hi_b[valid] - m_b[valid]) / s_b[valid]) - ndtr((lo_b[valid] - m_b[valid]) / s_b[valid]),
        )
    return out


def build_2d_envelope(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Constructs exact 2D convex lower and upper chains via Andrew's monotone chain in O(V log V)."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]
    ux_l: List[float] = []
    ymin_l: List[float] = []
    ymax_l: List[float] = []
    i = 0
    n = len(xs)
    while i < n:
        xi = float(xs[i])
        lo = float(ys[i])
        hi = float(ys[i])
        j = i + 1
        while j < n and float(xs[j]) - xi <= 1e-13:
            yj = float(ys[j])
            if yj < lo:
                lo = yj
            if yj > hi:
                hi = yj
            j += 1
        ux_l.append(xi)
        ymin_l.append(lo)
        ymax_l.append(hi)
        i = j

    lx: List[float] = []
    ly: List[float] = []
    for px, py in zip(ux_l, ymin_l):
        while len(lx) >= 2 and (lx[-1] - lx[-2]) * (py - ly[-2]) - (ly[-1] - ly[-2]) * (px - lx[-2]) <= 0.0:
            lx.pop()
            ly.pop()
        lx.append(px)
        ly.append(py)

    ux: List[float] = []
    uy: List[float] = []
    for px, py in zip(ux_l, ymax_l):
        while len(ux) >= 2 and (ux[-1] - ux[-2]) * (py - uy[-2]) - (uy[-1] - uy[-2]) * (px - ux[-2]) >= 0.0:
            ux.pop()
            uy.pop()
        ux.append(px)
        uy.append(py)

    return (
        np.asarray(lx, dtype=np.float64),
        np.asarray(ly, dtype=np.float64),
        np.asarray(ux, dtype=np.float64),
        np.asarray(uy, dtype=np.float64),
    )


def envelope_slab_range(
    lx: np.ndarray,
    ly: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    lo: float,
    hi: float,
) -> Optional[Tuple[float, float]]:
    """Evaluates exact [min y, max y] over a 2D convex hull intersected with lo <= x <= hi."""
    if lx.size == 0:
        return None
    xmin = float(lx[0])
    xmax = float(lx[-1])
    a = lo if lo > xmin else xmin
    b = hi if hi < xmax else xmax
    if a > b + 1e-12:
        return None
    if b < a:
        b = a
    ymin = min(float(np.interp(a, lx, ly)), float(np.interp(b, lx, ly)))
    mask_l = (lx > a) & (lx < b)
    if np.any(mask_l):
        ymin = min(ymin, float(ly[mask_l].min()))
    ymax = max(float(np.interp(a, ux, uy)), float(np.interp(b, ux, uy)))
    mask_u = (ux > a) & (ux < b)
    if np.any(mask_u):
        ymax = max(ymax, float(uy[mask_u].max()))
    return ymin, ymax


def clip_vertices_by_slab(vertices: np.ndarray, proj_vals: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clips convex polytope vertices (V, K) by scalar slab lo <= proj_vals <= hi."""
    in_mask = (proj_vals >= lo - 1e-13) & (proj_vals <= hi + 1e-13)
    pts = [vertices[in_mask]] if np.any(in_mask) else []
    for bound in (lo, hi):
        l_idx = np.flatnonzero(proj_vals < bound - 1e-13)
        h_idx = np.flatnonzero(proj_vals > bound + 1e-13)
        if l_idx.size > 0 and h_idx.size > 0:
            vl = proj_vals[l_idx][:, None]
            vh = proj_vals[h_idx][None, :]
            t = (bound - vl) / (vh - vl)
            interp = (1.0 - t[:, :, None]) * vertices[l_idx, None, :] + t[:, :, None] * vertices[h_idx][None, :, :]
            pts.append(interp.reshape(-1, vertices.shape[1]))
    if not pts:
        return np.empty((0, vertices.shape[1]), dtype=np.float64)
    return np.vstack(pts)


def enumerate_polytope_vertices(
    A_rows: np.ndarray,
    lo_rows: np.ndarray,
    hi_rows: np.ndarray,
    r_max: float = 1.5,
    feas_tol: float = 1e-9,
) -> np.ndarray:
    """Enumerates exact extreme points of {0 <= r <= r_max : lo_rows <= A_rows r <= hi_rows} for K <= 5."""
    A = np.atleast_2d(np.asarray(A_rows, dtype=np.float64))
    K = A.shape[1]
    if K > 5:
        raise ValueError(f"Direct vertex enumeration is intended for K <= 5, got K={K}; use LP fallback.")
    M_mat = np.vstack([np.eye(K, dtype=np.float64), A])
    lo_full = np.r_[np.zeros(K, dtype=np.float64), np.asarray(lo_rows, dtype=np.float64).reshape(-1)]
    hi_full = np.r_[np.full(K, float(r_max), dtype=np.float64), np.asarray(hi_rows, dtype=np.float64).reshape(-1)]

    n_m = M_mat.shape[0]
    comb_idx = np.array(list(it.combinations(range(n_m), K)), dtype=int)
    sub_mats = M_mat[comb_idx]
    dets = np.linalg.det(sub_mats)
    valid = np.abs(dets) > 1e-11
    if not np.any(valid):
        return np.zeros((0, K), dtype=np.float64)

    bits = np.array(list(it.product([0, 1], repeat=K)), dtype=int)
    inv_mats = np.linalg.inv(sub_mats[valid])
    c_val = comb_idx[valid]
    rhs = np.c_[lo_full, hi_full][c_val[:, None, :], bits[None, :, :]]
    verts = np.einsum("bij,bkj->bki", inv_mats, rhs).reshape(-1, K)
    proj = verts @ M_mat.T
    ok = np.all((proj >= lo_full[None, :] - feas_tol) & (proj <= hi_full[None, :] + feas_tol), axis=1)
    feas_verts = verts[ok]
    if feas_verts.shape[0] <= 1:
        return feas_verts
    rounded = np.round(feas_verts, decimals=11)
    _, uniq_idx = np.unique(rounded, axis=0, return_index=True)
    return feas_verts[np.sort(uniq_idx)]


def _lp_range(c_vec: np.ndarray, A_ub: np.ndarray, b_ub: np.ndarray, r_max: float) -> Optional[Tuple[float, float]]:
    bounds = [(0.0, float(r_max))] * int(c_vec.size)
    r_min = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if int(r_min.status) != 0:
        return None
    r_max_lp = linprog(-c_vec, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if int(r_max_lp.status) != 0:
        return None
    return float(r_min.fun), float(-r_max_lp.fun)


def compute_tie_band_projection(
    A_revealed: np.ndarray,
    lo_revealed: np.ndarray,
    hi_revealed: np.ndarray,
    candidates: Sequence[CandidatePool],
    queries: Sequence[LinearQuery],
    r_max: float = 1.5,
    solver_tol: float = 1e-7,
) -> Dict[str, object]:
    """Computes exact single tie-band projection intervals I_j and J_{jq} via 2Q + 2M + 2M|U_t| LPs."""
    A_rev = np.atleast_2d(np.asarray(A_revealed, dtype=np.float64))
    K = A_rev.shape[1]
    M = len(candidates)
    Q = len(queries)
    A_ub = np.vstack([A_rev, -A_rev])
    b_ub = np.r_[np.asarray(hi_revealed, dtype=np.float64), -np.asarray(lo_revealed, dtype=np.float64)]
    lp_calls = 0

    query_ranges = np.zeros((Q, 2), dtype=np.float64)
    unresolved: List[int] = []
    for q_idx, q in enumerate(queries):
        cq = np.asarray(q.contrast, dtype=np.float64).reshape(K)
        rng = _lp_range(cq, A_ub, b_ub, r_max)
        lp_calls += 2
        if rng is None:
            return {"status": "infeasible", "unresolved": [], "lp_calls": lp_calls}
        lq = rng[0] - float(q.offset)
        uq = rng[1] - float(q.offset)
        query_ranges[q_idx] = [lq, uq]
        band_q = float(q.margin) + float(solver_tol)
        if not (lq > band_q or uq < -band_q):
            unresolved.append(q_idx)

    I_raw = np.zeros((M, 2), dtype=np.float64)
    I_expanded = np.zeros((M, 2), dtype=np.float64)
    for j, cand in enumerate(candidates):
        aj = np.asarray(cand.weight_vector, dtype=np.float64).reshape(K)
        rng = _lp_range(aj, A_ub, b_ub, r_max)
        lp_calls += 2
        if rng is None:
            return {"status": "infeasible", "unresolved": [], "lp_calls": lp_calls}
        I_raw[j] = [rng[0], rng[1]]
        I_expanded[j] = [rng[0] - float(cand.half_width), rng[1] + float(cand.half_width)]

    # Exact single tie-band projection J_{jq} = [min_{P_t cap T_q} a_j^T r, max_{P_t cap T_q} a_j^T r]
    J_expanded: Dict[int, np.ndarray] = {}
    for q_idx in unresolved:
        q = queries[q_idx]
        cq = np.asarray(q.contrast, dtype=np.float64).reshape(1, K)
        band_q = float(q.margin) + float(solver_tol)
        A_tie = np.vstack([A_ub, cq, -cq])
        b_tie = np.r_[b_ub, float(q.offset) + band_q, -(float(q.offset) - band_q)]
        jq_arr = np.full((M, 2), [np.inf, -np.inf], dtype=np.float64)
        for j, cand in enumerate(candidates):
            aj = np.asarray(cand.weight_vector, dtype=np.float64).reshape(K)
            rng_jq = _lp_range(aj, A_tie, b_tie, r_max)
            lp_calls += 2
            if rng_jq is not None:
                hj = float(cand.half_width)
                jq_arr[j] = [
                    max(I_expanded[j, 0], rng_jq[0] - hj),
                    min(I_expanded[j, 1], rng_jq[1] + hj),
                ]
        J_expanded[q_idx] = jq_arr

    return {
        "status": "ok",
        "unresolved": unresolved,
        "query_ranges": query_ranges,
        "I_raw": I_raw,
        "I_expanded": I_expanded,
        "J_expanded": J_expanded,
        "lp_calls": lp_calls,
    }


def linear_gaussian_posterior(
    A_revealed: np.ndarray,
    y_revealed: np.ndarray,
    noise_sd_revealed: np.ndarray,
    prior_mean: np.ndarray,
    prior_cov: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes Bayesian linear-Gaussian design posterior (mu_t, V_t) from public history."""
    A = np.atleast_2d(np.asarray(A_revealed, dtype=np.float64))
    y = np.asarray(y_revealed, dtype=np.float64).reshape(-1)
    var = np.maximum(np.square(np.asarray(noise_sd_revealed, dtype=np.float64).reshape(-1)), 1e-10)
    mu0 = np.asarray(prior_mean, dtype=np.float64).reshape(-1)
    V0 = np.asarray(prior_cov, dtype=np.float64)
    K = mu0.size
    P0 = np.linalg.inv(V0 + 1e-9 * np.eye(K, dtype=np.float64))
    w = 1.0 / var
    AtW = A.T * w[None, :]
    Prec = P0 + AtW @ A
    V_post = np.linalg.inv(Prec)
    mu_post = V_post @ (P0 @ mu0 + AtW @ y)
    return mu_post, V_post


class TwoStepProjectionPlanner:
    """Rolling two-step geometric experiment planner (`P2`, `Po`, `Pw`, `P1`).

    Accelerates two-step lookahead ~20-fold over nested linear programming via
    exact 1D tie-band breakpoint segmentation (`split8`) and node-wise 2D
    monotone-chain convex-hull clipping.
    """

    def __init__(
        self,
        num_states: int,
        r_max: float = 1.5,
        solver_tol: float = 1e-7,
        quadrature_nodes_per_segment: int = 8,
        use_2d_hull: bool = True,
    ) -> None:
        self.num_states = int(num_states)
        self.r_max = float(r_max)
        self.solver_tol = float(solver_tol)
        self.quadrature_nodes = int(quadrature_nodes_per_segment)
        self.use_2d_hull = bool(use_2d_hull)

    def select_next_experiment(
        self,
        history: MixturePoolObservation,
        candidates: Sequence[CandidatePool],
        queries: Sequence[LinearQuery],
        remaining_budget: int = 4,
        policy: str = "P2",
        prior_mean: Optional[np.ndarray] = None,
        prior_cov: Optional[np.ndarray] = None,
    ) -> PlanningDecision:
        """Scores affordable candidate pools and returns the top experimental action."""
        policy_norm = str(policy).strip()
        if policy_norm not in ("P2", "Po", "Pw", "P1"):
            raise ValueError(f"Unsupported policy '{policy_norm}'. Choose from 'P2', 'Po', 'Pw', 'P1'.")

        t0 = perf_counter()
        K = self.num_states
        B_t = int(remaining_budget)
        affordable = [c for c in candidates if int(c.cost) <= B_t]
        if not affordable:
            raise ValueError(f"No candidate pools fit within remaining_budget={B_t}.")

        A_rev = np.atleast_2d(np.asarray(history.operator, dtype=np.float64))
        y_rev = np.asarray(history.y_obs, dtype=np.float64).reshape(-1)
        hw_rev = np.asarray(history.half_width, dtype=np.float64).reshape(-1)
        sd_rev = (
            0.5 * hw_rev
            if history.noise_sd is None
            else np.asarray(history.noise_sd, dtype=np.float64).reshape(-1)
        )
        lo_rev = y_rev - hw_rev
        hi_rev = y_rev + hw_rev

        mu0 = np.full(K, 0.65, dtype=np.float64) if prior_mean is None else np.asarray(prior_mean, dtype=np.float64)
        V0 = (0.35**2) * np.eye(K, dtype=np.float64) if prior_cov is None else np.asarray(prior_cov, dtype=np.float64)
        mu_t, V_t = linear_gaussian_posterior(A_rev, y_rev, sd_rev, mu0, V0)

        M = len(affordable)
        A_cand = np.vstack([np.asarray(c.weight_vector, dtype=np.float64).reshape(K) for c in affordable])
        h_cand = np.asarray([float(c.half_width) for c in affordable], dtype=np.float64)
        sig_cand = np.asarray([float(c.noise_sd) for c in affordable], dtype=np.float64)
        d_cand = np.asarray([int(c.cost) for c in affordable], dtype=int)

        T_mat = np.vstack([np.asarray(q.contrast, dtype=np.float64).reshape(K) for q in queries])
        b_off = np.asarray([float(q.offset) for q in queries], dtype=np.float64)
        tau_arr = np.asarray([float(q.margin) for q in queries], dtype=np.float64)
        w_q = np.asarray([float(q.weight) for q in queries], dtype=np.float64)
        band = tau_arr + self.solver_tol

        mY = A_cand @ mu_t
        sdY = np.sqrt(np.maximum(1e-14, np.sum((A_cand @ V_t) * A_cand, axis=1) + sig_cand**2))

        use_fast_hull = self.use_2d_hull and (K <= 5)
        total_lp_calls = 0

        if use_fast_hull:
            verts = enumerate_polytope_vertices(A_rev, lo_rev, hi_rev, r_max=self.r_max)
            if verts.shape[0] == 0:
                raise ValueError("Current measurement history is infeasible (empty polytope).")
            t_vals = verts @ T_mat.T - b_off[None, :]
            lo_q = t_vals.min(axis=0)
            hi_q = t_vals.max(axis=0)
            U_idx = [int(q) for q in np.flatnonzero((lo_q <= band) & (hi_q >= -band))]

            az = verts @ A_cand.T
            I_exp = np.column_stack([az.min(axis=0) - h_cand, az.max(axis=0) + h_cand])
            J_exp: Dict[int, np.ndarray] = {}
            for q in U_idx:
                jq = np.full((M, 2), [np.inf, -np.inf], dtype=np.float64)
                for j in range(M):
                    env = build_2d_envelope(t_vals[:, q], az[:, j])
                    rng = envelope_slab_range(*env, -float(band[q]), float(band[q]))
                    if rng is not None:
                        jq[j] = [
                            max(I_exp[j, 0], rng[0] - h_cand[j]),
                            min(I_exp[j, 1], rng[1] + h_cand[j]),
                        ]
                J_exp[q] = jq
        else:
            proj = compute_tie_band_projection(
                A_rev, lo_rev, hi_rev, affordable, queries, r_max=self.r_max, solver_tol=self.solver_tol
            )
            if proj["status"] != "ok":
                raise ValueError("Current measurement history is infeasible (empty polytope).")
            verts = np.empty((0, K), dtype=np.float64)
            U_idx = list(proj["unresolved"])  # type: ignore[arg-type]
            I_exp = proj["I_expanded"]        # type: ignore[assignment]
            J_exp = proj["J_expanded"]        # type: ignore[assignment]
            total_lp_calls += int(proj["lp_calls"])  # type: ignore[arg-type]

        p_comp = _gaussian_interval_prob(I_exp[:, 0], I_exp[:, 1], mY, sdY)
        if len(U_idx) == 0:
            elapsed = 1000.0 * (perf_counter() - t0)
            return PlanningDecision(
                policy=policy_norm,
                selected_index=-1,
                selected_action_id=None,
                selected_score=0.0,
                candidate_scores=np.zeros(M, dtype=np.float64),
                step1_immediate_gains=np.zeros(M, dtype=np.float64),
                compatibility_probs=p_comp,
                unresolved_queries=(),
                elapsed_ms=elapsed,
                metadata={
                    "used_2d_convex_hull": use_fast_hull,
                    "lp_calls": total_lp_calls,
                    "affordable_action_ids": [c.action_id for c in affordable],
                    "all_queries_certified": True,
                },
            )

        G_step1 = np.zeros(M, dtype=np.float64)
        for q in U_idx:
            jq = J_exp[q]
            valid_j = jq[:, 1] > jq[:, 0]
            p_tie = np.where(
                valid_j,
                _gaussian_interval_prob(
                    np.where(valid_j, jq[:, 0], 0.0),
                    np.where(valid_j, jq[:, 1], 0.0),
                    mY,
                    sdY,
                ),
                0.0,
            )
            G_step1 += w_q[q] * np.maximum(0.0, p_comp - p_tie)

        w1 = (B_t - d_cand + 1.0) / float(B_t)
        if policy_norm == "P1":
            scores = G_step1 / np.maximum(d_cand.astype(np.float64), 1.0)
        elif policy_norm == "Pw" or len(U_idx) == 0:
            scores = w1 * G_step1
        else:
            scores = w1 * G_step1
            xx_gl, ww_gl = _gauss_legendre_nodes(self.quadrature_nodes)
            A_ub_base = np.vstack([A_rev, -A_rev])
            b_ub_base = np.r_[hi_rev, -lo_rev]

            for j in range(M):
                a2_indices = [k for k in range(M) if k != j and (d_cand[j] + d_cand[k] <= B_t)]
                if not a2_indices:
                    continue

                yl, yu = float(I_exp[j, 0]), float(I_exp[j, 1])
                if yu <= yl + 1e-12 or sdY[j] <= 1e-12:
                    continue

                # Partition [yl, yu] at exact tie-band projection breakpoints
                breaks = [yl, yu]
                for q in U_idx:
                    jq = J_exp[q][j]
                    if np.isfinite(jq[0]) and np.isfinite(jq[1]) and jq[1] >= jq[0]:
                        breaks.extend([float(jq[0]), float(jq[1])])
                b_arr = np.clip(np.asarray(breaks, dtype=np.float64), yl, yu)
                u_breaks = np.unique(ndtr((b_arr - mY[j]) / sdY[j]))

                quad_nodes: List[Tuple[float, float]] = []
                for ua, ub in zip(u_breaks[:-1], u_breaks[1:]):
                    du = float(ub - ua)
                    if du <= 1e-13:
                        continue
                    ps = ua + 0.5 * (1.0 + xx_gl) * du
                    ws = 0.5 * du * ww_gl
                    ok_p = (ps > 1e-15) & (ps < 1.0 - 1e-15)
                    if np.any(ok_p):
                        ys = mY[j] + sdY[j] * ndtri(ps[ok_p])
                        for yv, wv in zip(ys, ws[ok_p]):
                            if yl + 1e-11 < yv < yu - 1e-11:
                                quad_nodes.append((float(yv), float(wv)))

                if not quad_nodes:
                    continue

                # Conditional Gaussian posterior update constants given action j
                aj = A_cand[j]
                hj = float(h_cand[j])
                kalman_j = (V_t @ aj) / (sdY[j] ** 2)
                V_t_given_j = V_t - np.outer(V_t @ aj, V_t @ aj) / (sdY[j] ** 2)
                A_sub = A_cand[a2_indices]
                h_sub = h_cand[a2_indices]
                sig_sub = sig_cand[a2_indices]
                d_sub = d_cand[a2_indices]
                w2_sub = (B_t - d_cand[j] - d_sub + 1.0) / float(B_t)
                sdY_sub = np.sqrt(
                    np.maximum(1e-14, np.sum((A_sub @ V_t_given_j) * A_sub, axis=1) + sig_sub**2)
                )

                open_loop_acc = np.zeros(len(a2_indices), dtype=np.float64)
                adaptive_acc = 0.0

                for y_node, w_node in quad_nodes:
                    mu_node = mu_t + kalman_j * (y_node - mY[j])
                    mY_sub = A_sub @ mu_node

                    if use_fast_hull:
                        z_slice = clip_vertices_by_slab(verts, verts @ aj, y_node - hj, y_node + hj)
                        if z_slice.shape[0] == 0:
                            continue
                        t_slice = z_slice @ T_mat.T - b_off[None, :]
                        lo_s = t_slice.min(axis=0)
                        hi_s = t_slice.max(axis=0)
                        rem_u = [q for q in U_idx if lo_s[q] <= band[q] and hi_s[q] >= -band[q]]
                        if not rem_u:
                            continue
                        ak_slice = z_slice @ A_sub.T
                        Ik_lo = ak_slice.min(axis=0) - h_sub
                        Ik_hi = ak_slice.max(axis=0) + h_sub
                        pc_2 = _gaussian_interval_prob(Ik_lo, Ik_hi, mY_sub, sdY_sub)

                        g2 = np.zeros(len(a2_indices), dtype=np.float64)
                        for q in rem_u:
                            ptie_k = np.zeros(len(a2_indices), dtype=np.float64)
                            for idx_k in range(len(a2_indices)):
                                env_qk = build_2d_envelope(t_slice[:, q], ak_slice[:, idx_k])
                                rng_qk = envelope_slab_range(*env_qk, -float(band[q]), float(band[q]))
                                if rng_qk is not None:
                                    jl = max(Ik_lo[idx_k], rng_qk[0] - h_sub[idx_k])
                                    jh = min(Ik_hi[idx_k], rng_qk[1] + h_sub[idx_k])
                                    if jh > jl:
                                        ptie_k[idx_k] = float(
                                            _gaussian_interval_prob(jl, jh, mY_sub[idx_k], sdY_sub[idx_k])
                                        )
                            g2 += w_q[q] * np.maximum(0.0, pc_2 - ptie_k)
                    else:
                        # Reference direct HiGHS LP path for exact cross-verification
                        A_ub_node = np.vstack([A_ub_base, aj.reshape(1, K), -aj.reshape(1, K)])
                        b_ub_node = np.r_[b_ub_base, y_node + hj, -(y_node - hj)]
                        rem_u = []
                        for q in U_idx:
                            rng_q = _lp_range(T_mat[q], A_ub_node, b_ub_node, self.r_max)
                            total_lp_calls += 2
                            if rng_q is None:
                                rem_u = []
                                break
                            if (rng_q[0] - b_off[q] <= band[q]) and (rng_q[1] - b_off[q] >= -band[q]):
                                rem_u.append(q)
                        if not rem_u:
                            continue

                        Ik_lo = np.zeros(len(a2_indices), dtype=np.float64)
                        Ik_hi = np.zeros(len(a2_indices), dtype=np.float64)
                        feas_node = True
                        for idx_k, k_orig in enumerate(a2_indices):
                            rng_k = _lp_range(A_cand[k_orig], A_ub_node, b_ub_node, self.r_max)
                            total_lp_calls += 2
                            if rng_k is None:
                                feas_node = False
                                break
                            Ik_lo[idx_k] = rng_k[0] - h_sub[idx_k]
                            Ik_hi[idx_k] = rng_k[1] + h_sub[idx_k]
                        if not feas_node:
                            continue

                        pc_2 = _gaussian_interval_prob(Ik_lo, Ik_hi, mY_sub, sdY_sub)
                        g2 = np.zeros(len(a2_indices), dtype=np.float64)
                        for q in rem_u:
                            cq_row = T_mat[q].reshape(1, K)
                            A_tie_2 = np.vstack([A_ub_node, cq_row, -cq_row])
                            b_tie_2 = np.r_[b_ub_node, b_off[q] + band[q], -(b_off[q] - band[q])]
                            ptie_k = np.zeros(len(a2_indices), dtype=np.float64)
                            for idx_k, k_orig in enumerate(a2_indices):
                                rng_qk = _lp_range(A_cand[k_orig], A_tie_2, b_tie_2, self.r_max)
                                total_lp_calls += 2
                                if rng_qk is not None:
                                    jl = max(Ik_lo[idx_k], rng_qk[0] - h_sub[idx_k])
                                    jh = min(Ik_hi[idx_k], rng_qk[1] + h_sub[idx_k])
                                    if jh > jl:
                                        ptie_k[idx_k] = float(
                                            _gaussian_interval_prob(jl, jh, mY_sub[idx_k], sdY_sub[idx_k])
                                        )
                            g2 += w_q[q] * np.maximum(0.0, pc_2 - ptie_k)

                    weighted_g2 = w2_sub * g2
                    adaptive_acc += w_node * float(np.max(weighted_g2))
                    open_loop_acc += w_node * weighted_g2

                if policy_norm == "P2":
                    scores[j] += adaptive_acc
                else:  # "Po"
                    scores[j] += float(np.max(open_loop_acc))

        best_idx = int(np.argmax(scores))
        elapsed = 1000.0 * (perf_counter() - t0)

        return PlanningDecision(
            policy=policy_norm,
            selected_index=best_idx,
            selected_action_id=affordable[best_idx].action_id,
            selected_score=float(scores[best_idx]),
            candidate_scores=scores,
            step1_immediate_gains=G_step1,
            compatibility_probs=p_comp,
            unresolved_queries=tuple(queries[q].name for q in U_idx),
            elapsed_ms=elapsed,
            metadata={
                "used_2d_convex_hull": use_fast_hull,
                "lp_calls": total_lp_calls,
                "affordable_action_ids": [c.action_id for c in affordable],
                "all_queries_certified": False,
            },
        )


class BoundaryActiveSelector:
    """Batch boundary-active primary biopsy well selector (`S6`, Algorithm 3).

    Selects a fixed-budget batch of unassayed drug/concentration wells on a primary
    biopsy plate prior to reading experimental outcomes by sequentially updating
    the Sherman-Morrison inverse design matrix weighted toward the clinical
    selectivity boundary tau.
    """

    def __init__(
        self,
        threshold: float = 0.16,
        ridge_lambda: float = 0.12,
        exploration_beta: float = 0.35,
        sd_floor: float = 0.05,
        boundary_floor: float = 0.08,
    ) -> None:
        self.threshold = float(threshold)
        self.ridge_lambda = float(ridge_lambda)
        self.exploration_beta = float(exploration_beta)
        self.sd_floor = float(sd_floor)
        self.boundary_floor = float(boundary_floor)

    def select_batch(
        self,
        drug_embeddings: np.ndarray,
        prior_means: np.ndarray,
        prior_sds: np.ndarray,
        budget: int,
        candidate_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, object]:
        """Selects `budget` candidate wells maximizing boundary-weighted transductive leverage."""
        V = np.atleast_2d(np.asarray(drug_embeddings, dtype=np.float64))
        M, D = V.shape
        if budget <= 0 or budget > M:
            raise ValueError(f"budget must lie in [1, {M}], got {budget}")

        mu = np.asarray(prior_means, dtype=np.float64).reshape(M)
        raw_sd = np.asarray(prior_sds, dtype=np.float64).reshape(M)
        s_stab = np.where(~np.isfinite(raw_sd) | (raw_sd <= 0.02), max(self.sd_floor, 0.08), np.maximum(raw_sd, self.sd_floor))
        sigma_sq = s_stab**2

        p_win = np.clip(ndtr((mu - self.threshold) / s_stab), 0.02, 0.98)
        a_wt = p_win * (1.0 - p_win) + self.boundary_floor

        P_inv = np.eye(D, dtype=np.float64) / max(self.ridge_lambda, 1e-8)
        selected_indices: List[int] = []
        acquisition_trace: List[float] = []
        available = np.ones(M, dtype=bool)

        for _ in range(int(budget)):
            PV = V @ P_inv                      # (M, D)
            G_cross = PV @ V.T                  # (M, M): v_w^T P v_j
            denom = 1.0 + np.sum(PV * V, axis=1)
            transductive_term = (np.square(G_cross) @ a_wt) / np.maximum(denom, 1e-12)
            scores = transductive_term + self.exploration_beta * a_wt * sigma_sq
            scores_masked = np.where(available, scores, -np.inf)

            pick = int(np.argmax(scores_masked))
            selected_indices.append(pick)
            acquisition_trace.append(float(scores[pick]))
            available[pick] = False

            # Exact Sherman-Morrison rank-1 inverse update: P <- P - (P v)(P v)^T / (1 + v^T P v)
            pv = P_inv @ V[pick]
            P_inv = P_inv - np.outer(pv, pv) / max(1.0 + float(V[pick] @ pv), 1e-12)

        names = [f"well_{i}" for i in range(M)] if candidate_ids is None else [str(x) for x in candidate_ids]
        return {
            "selected_indices": selected_indices,
            "selected_ids": [names[i] for i in selected_indices],
            "acquisition_scores": np.asarray(acquisition_trace, dtype=np.float64),
            "boundary_weights": a_wt,
        }
