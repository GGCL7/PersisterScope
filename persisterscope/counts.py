# -*- coding: utf-8 -*-
"""Vehicle-anchored dual-channel integer count learning and prediction intervals.

Implements the joint Negative-Binomial (NB) total-count and conditional
Beta-Binomial (BB) marker-gated count model anchored to untreated on-plate
DMSO vehicle controls (r_k(d, 0) == 1 identically).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit, gammaln, psi
from scipy.stats import t as student_t

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    TORCH_AVAILABLE = False


def _validate_count_arrays(
    n_all: np.ndarray,
    n_gate: np.ndarray,
    area_offset: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validates finite non-negative integer well counts satisfying 0 <= n_gate <= n_all and area_offset > 0."""
    na_raw = np.asarray(n_all)
    ng_raw = np.asarray(n_gate)
    if not (np.all(np.isfinite(na_raw)) and np.all(np.isfinite(ng_raw))):
        raise ValueError("Cell counts n_all and n_gate must be finite.")
    if np.any(np.floor(na_raw) != na_raw) or np.any(np.floor(ng_raw) != ng_raw):
        raise ValueError("Cell counts n_all and n_gate must be integer-valued.")
    na = na_raw.astype(np.int64)
    ng = ng_raw.astype(np.int64)
    if na.shape != ng.shape:
        raise ValueError(f"n_all shape {na.shape} must match n_gate shape {ng.shape}.")
    if np.any(na < 0) or np.any(ng < 0):
        raise ValueError("Cell counts n_all and n_gate must be non-negative.")
    if np.any(ng > na):
        bad = int(np.flatnonzero(ng > na)[0])
        raise ValueError(f"Invalid well count at index {bad}: n_gate ({ng[bad]}) exceeds n_all ({na[bad]}).")

    if area_offset is None:
        gamma = np.ones(na.shape, dtype=np.float64)
    else:
        gamma = np.asarray(area_offset, dtype=np.float64)
        if gamma.shape != na.shape or not np.all(np.isfinite(gamma)) or np.any(gamma <= 0.0):
            raise ValueError("area_offset must be strictly positive, finite and match n_all shape.")
    return na, ng, gamma


def concentration_basis(c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-dose-anchored concentration basis functions satisfying phi_l(0) == 0.

    phi_1(c) = log(1 + c)
    phi_2(c) = c / (1 + c) - 0.5 * log(1 + c)
    """
    c_arr = np.asarray(c, dtype=np.float64)
    if not np.all(np.isfinite(c_arr)) or np.any(c_arr < 0.0):
        raise ValueError("Concentrations c must be finite and non-negative.")
    phi1 = np.log1p(c_arr)
    phi2 = c_arr / (1.0 + c_arr) - 0.5 * phi1
    return phi1, phi2


def log_nb_pmf(n_all: np.ndarray, mu: np.ndarray, phi: float) -> np.ndarray:
    """Exact log-PMF of Negative Binomial with mean `mu >= 0` and inverse dispersion `phi > 0`.

    Var(N) = mu + mu^2 / phi. Preserves the exact degenerate point mass I{N == 0} at mu == 0.
    """
    if phi <= 0.0 or not np.isfinite(phi):
        raise ValueError(f"phi must be finite and strictly positive, got {phi}")
    n = np.asarray(n_all, dtype=np.int64)
    m = np.asarray(mu, dtype=np.float64)
    if np.any(n < 0) or np.any(m < 0.0) or not np.all(np.isfinite(m)):
        raise ValueError("Counts n_all and expected means mu must be finite and non-negative.")

    n_b, m_b = np.broadcast_arrays(n, m)
    out = np.full(n_b.shape, -np.inf, dtype=np.float64)

    zero_mu = m_b == 0.0
    if np.any(zero_mu):
        out[zero_mu] = np.where(n_b[zero_mu] == 0, 0.0, -np.inf)

    pos = ~zero_mu
    if np.any(pos):
        np_v = n_b[pos].astype(np.float64)
        mp_v = m_b[pos]
        log_p_phi = np.log(phi) - np.log(phi + mp_v)
        log_p_mu = np.log(mp_v) - np.log(phi + mp_v)
        out[pos] = (
            gammaln(np_v + phi)
            - gammaln(phi)
            - gammaln(np_v + 1.0)
            + phi * log_p_phi
            + np_v * log_p_mu
        )
    return out


def log_bb_pmf(n_gate: np.ndarray, n_all: np.ndarray, q: np.ndarray, kappa: float) -> np.ndarray:
    """Exact log-PMF of conditional Beta-Binomial(n_gate | n_all, q, kappa).

    Preserves exact point masses at n_all == 0 and boundary probabilities q in {0, 1}
    so the joint probability mass sums identically to 1 across the closed domain.
    """
    if kappa <= 0.0 or not np.isfinite(kappa):
        raise ValueError(f"kappa must be finite and strictly positive, got {kappa}")
    g = np.asarray(n_gate, dtype=np.int64)
    n = np.asarray(n_all, dtype=np.int64)
    qv = np.asarray(q, dtype=np.float64)
    if not np.all(np.isfinite(qv)) or np.any(qv < 0.0) or np.any(qv > 1.0):
        raise ValueError("Gate fraction q must be finite and lie in [0, 1].")

    g_b, n_b, q_b = np.broadcast_arrays(g, n, qv)
    out = np.full(g_b.shape, -np.inf, dtype=np.float64)

    valid_support = (g_b >= 0) & (g_b <= n_b)
    zero_n = valid_support & (n_b == 0)
    out[zero_n] = 0.0

    q_zero = valid_support & (n_b > 0) & (q_b == 0.0)
    out[q_zero] = np.where(g_b[q_zero] == 0, 0.0, -np.inf)

    q_one = valid_support & (n_b > 0) & (q_b == 1.0)
    out[q_one] = np.where(g_b[q_one] == n_b[q_one], 0.0, -np.inf)

    interior = valid_support & (n_b > 0) & (q_b > 0.0) & (q_b < 1.0)
    if np.any(interior):
        gi = g_b[interior].astype(np.float64)
        ni = n_b[interior].astype(np.float64)
        qi = q_b[interior]
        alpha = kappa * qi
        beta = kappa * (1.0 - qi)
        log_comb = gammaln(ni + 1.0) - gammaln(gi + 1.0) - gammaln(ni - gi + 1.0)
        out[interior] = log_comb + betaln(gi + alpha, ni - gi + beta) - betaln(alpha, beta)
    return out


def joint_dual_channel_loglik(
    n_all: np.ndarray,
    n_gate: np.ndarray,
    mu_all: np.ndarray,
    q_gate: np.ndarray,
    phi_all: float = 25.0,
    kappa_gate: float = 40.0,
    area_offset: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Elementwise log P(N^all, N^gate) under the joint NB + conditional BB count model."""
    gamma = 1.0 if area_offset is None else np.asarray(area_offset, dtype=np.float64)
    return log_nb_pmf(n_all, gamma * np.asarray(mu_all, dtype=np.float64), phi_all) + log_bb_pmf(
        n_gate, n_all, q_gate, kappa_gate
    )


def forward_channel_moments(
    r_states: np.ndarray,
    pi_dmso: np.ndarray,
    b_gate: np.ndarray,
    lambda_0: np.ndarray | float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Maps subpopulation survival retentions `r` (..., K) to `(mu_all, q_gate)`."""
    r = np.asarray(r_states, dtype=np.float64)
    pi = np.asarray(pi_dmso, dtype=np.float64)
    b = np.asarray(b_gate, dtype=np.float64)
    weighted = pi * r
    m_tot = np.sum(weighted, axis=-1)
    m_gate = np.sum(weighted * b, axis=-1)
    mu_all = np.asarray(lambda_0, dtype=np.float64) * m_tot
    q_gate = np.where(m_tot > 0.0, np.clip(m_gate / np.maximum(m_tot, 1e-30), 0.0, 1.0), 0.0)
    return mu_all, q_gate


def apply_compositional_drift(pi_baseline: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Computes vehicle-calibrated simplex proportions pi_tilde_k = pi_k exp(delta_k) / Z.

    Here `delta` has length `K - 1` with reference state `delta_K == 0`, or length `K`.
    """
    pi = np.asarray(pi_baseline, dtype=np.float64)
    K = pi.shape[-1]
    d = np.asarray(delta, dtype=np.float64).reshape(-1)
    if d.size == K - 1:
        d_full = np.r_[d, 0.0]
    elif d.size == K:
        d_full = d - d[-1]
    else:
        raise ValueError(f"Expected delta of length {K-1} or {K}, got {d.size}")
    d_shifted = d_full - np.max(d_full)
    unnorm = np.maximum(pi, 1e-15) * np.exp(d_shifted)
    return unnorm / np.sum(unnorm, axis=-1, keepdims=True)


@dataclass
class VehicleBaselineFit:
    """Calibrated untreated vehicle yields, compositional drift and marker-gate positivities."""

    lambda_0: np.ndarray          # (P,) specimen-specific untreated DMSO total yields
    delta_drift: np.ndarray       # (K-1,) baseline-to-DMSO log compositional drift (delta_K = 0)
    b_gate: np.ndarray            # (K,) marker-gate positivity rate per state
    pi_dmso: np.ndarray           # (P, K) calibrated vehicle proportions
    jacobian_singular_values: np.ndarray
    jacobian_rank: int
    required_jacobian_rank: int = 5
    is_locally_identifiable: bool = True
    optimizer_converged: bool = True
    optimizer_message: str = ""


class VehicleBaselineCalibrator:
    """Identifies specimen yields and shared nuisance parameters from untreated DMSO wells."""

    def __init__(self, phi_all: float = 25.0, kappa_gate: float = 40.0) -> None:
        self.phi_all = float(phi_all)
        self.kappa_gate = float(kappa_gate)

    @staticmethod
    def gate_jacobian(pi_baseline: np.ndarray, delta: np.ndarray, b_gate: np.ndarray) -> np.ndarray:
        """Computes the P x (2K - 1) vehicle-gate Frechet Jacobian wrt (delta_{1..K-1}, b_{1..K})."""
        pi_arr = np.atleast_2d(np.asarray(pi_baseline, dtype=np.float64))
        P, K = pi_arr.shape
        pi_tilde = apply_compositional_drift(pi_arr, delta)
        b = np.asarray(b_gate, dtype=np.float64).reshape(K)
        q0 = pi_tilde @ b
        jac = np.zeros((P, 2 * K - 1), dtype=np.float64)
        for k in range(K - 1):
            jac[:, k] = pi_tilde[:, k] * (b[k] - q0)
        jac[:, K - 1 :] = pi_tilde
        return jac

    def fit(
        self,
        specimen_idx: np.ndarray,
        pi_baseline: np.ndarray,
        n_all_dmso: np.ndarray,
        n_gate_dmso: np.ndarray,
        area_offset: Optional[np.ndarray] = None,
        b_init: Optional[Sequence[float]] = None,
        warn_on_rank_deficiency: bool = True,
        allow_zero_vehicle_yield: bool = False,
    ) -> VehicleBaselineFit:
        """Fits {Lambda_{p0}}, (delta_1..delta_{K-1}) and (b_1..b_K) on c=0 vehicle controls."""
        pi_arr = np.atleast_2d(np.asarray(pi_baseline, dtype=np.float64))
        if not np.all(np.isfinite(pi_arr)) or np.any(pi_arr < 0.0) or np.any(np.sum(pi_arr, axis=1) <= 0.0):
            raise ValueError("pi_baseline must contain finite non-negative proportions with positive row sums.")
        pi_arr = pi_arr / np.sum(pi_arr, axis=1, keepdims=True)
        P, K = pi_arr.shape

        s_idx = np.asarray(specimen_idx, dtype=np.int64).reshape(-1)
        n_all, n_gate, gamma = _validate_count_arrays(n_all_dmso, n_gate_dmso, area_offset)
        if s_idx.size != n_all.size:
            raise ValueError("specimen_idx length must match n_all_dmso length.")

        lambda_0 = np.zeros(P, dtype=np.float64)
        informative_specimens = np.zeros(P, dtype=bool)
        for p in range(P):
            mask = s_idx == p
            if not np.any(mask):
                raise ValueError(f"Specimen index {p} has no untreated DMSO control wells.")
            tot_cells_p = int(np.sum(n_all[mask]))
            if tot_cells_p <= 0:
                if not allow_zero_vehicle_yield:
                    raise ValueError(
                        f"Specimen index {p} has zero total viable cells across all untreated DMSO control wells; "
                        "positive vehicle counts are required to anchor lambda_0 and calibrate gate rates."
                    )
                lambda_0[p] = 0.0
            else:
                informative_specimens[p] = True
                lambda_0[p] = float(tot_cells_p) / float(np.sum(gamma[mask]))

        if b_init is None:
            b0 = np.linspace(0.92, 0.06, K, dtype=np.float64)
        else:
            b0 = np.clip(np.asarray(b_init, dtype=np.float64).reshape(K), 1e-3, 1.0 - 1e-3)
        logit_b0 = np.log(b0 / (1.0 - b0))
        theta0 = np.r_[np.zeros(K - 1, dtype=np.float64), logit_b0]

        na_f = n_all.astype(np.float64)
        ng_f = n_gate.astype(np.float64)
        pos_n = n_all > 0
        kap = self.kappa_gate
        eps_q = 1e-6

        def _nll_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                delta_cur = theta[: K - 1]
                z_b = theta[K - 1 :]
                b_cur = expit(z_b)
                pi_tilde = apply_compositional_drift(pi_arr, delta_cur)
                q_raw = pi_tilde @ b_cur                                     # (P,)
                q_safe = eps_q + (1.0 - 2.0 * eps_q) * q_raw                 # (P,) in (eps_q, 1-eps_q)
                q_obs = q_safe[s_idx]

                ll = log_bb_pmf(n_gate, n_all, q_obs, kap)
                reg = 1e-4 * float(np.sum(delta_cur**2))
                loss = float(-np.sum(ll) + reg)
                if not np.isfinite(loss):
                    return 1e30, np.zeros_like(theta)

                # Analytical derivative d(-log P_BB)/dq_obs via digamma
                dq_obs = np.zeros_like(q_obs)
                if np.any(pos_n):
                    al = kap * q_obs[pos_n]
                    be = kap * (1.0 - q_obs[pos_n])
                    gi = ng_f[pos_n]
                    ni = na_f[pos_n]
                    dq_obs[pos_n] = -kap * (psi(gi + al) - psi(al) - psi(ni - gi + be) + psi(be))

                dq_spec = np.bincount(s_idx, weights=dq_obs, minlength=P) * (1.0 - 2.0 * eps_q)
                jac_p = self.gate_jacobian(pi_arr, delta_cur, b_cur)         # (P, 2K-1) wrt (delta, b)
                grad_db = jac_p.T @ dq_spec
                grad_delta = grad_db[: K - 1] + 2e-4 * delta_cur
                grad_zb = grad_db[K - 1 :] * (b_cur * (1.0 - b_cur))
                grad_out = np.r_[grad_delta, grad_zb]
                if not np.all(np.isfinite(grad_out)):
                    return 1e30, np.zeros_like(theta)
                return loss, grad_out

        res = minimize(_nll_and_grad, theta0, jac=True, method="L-BFGS-B")
        delta_hat = res.x[: K - 1]
        b_hat = expit(res.x[K - 1 :])
        pi_dmso = apply_compositional_drift(pi_arr, delta_hat)
        jac_full = self.gate_jacobian(pi_arr, delta_hat, b_hat)
        jac_info = jac_full[informative_specimens]
        n_info = int(np.sum(informative_specimens))
        sv = (
            np.linalg.svd(jac_info, compute_uv=False)
            if n_info > 0
            else np.zeros(min(P, 2 * K - 1), dtype=np.float64)
        )
        rank = int(np.sum(sv > 1e-8 * max(float(sv[0]), 1.0))) if sv.size > 0 else 0
        req_rank = 2 * K - 1
        identifiable = bool(rank >= req_rank)
        if warn_on_rank_deficiency and not identifiable:
            warnings.warn(
                f"Vehicle-gate Jacobian has rank {rank}/{req_rank} across {n_info} informative specimen(s); "
                f"at least {req_rank} spanning baseline compositions with positive DMSO counts are required "
                "for local identifiability of shared drift and gate parameters.",
                UserWarning,
                stacklevel=2,
            )

        return VehicleBaselineFit(
            lambda_0=lambda_0,
            delta_drift=delta_hat,
            b_gate=b_hat,
            pi_dmso=pi_dmso,
            jacobian_singular_values=sv,
            jacobian_rank=rank,
            required_jacobian_rank=req_rank,
            is_locally_identifiable=identifiable,
            optimizer_converged=bool(res.success),
            optimizer_message=str(res.message),
        )


class ZeroDoseCountMIL:
    """Zero-dose-anchored bilinear set decoder trained under composite dual-channel supervision.

    Models log-retentions via:
        eta_theta(z_{pk}, d, c) = eta_cap * tanh(raw_eta(z_{pk}, d, c) / eta_cap),
        raw_eta(z_{pk}, d, c) = m_{0,k}(d, c) + sum_{l=1}^2 phi_l(c) h_z(z_{pk})^T W_l h_d(e_d),
    where m_{0,k}(d, 0) == 0 and phi_l(0) == 0 enforce r_{pk}(d, 0) == 1 identically,
    and smooth C^inf bounding prevents exponential overflow during optimization.

    Default composite loss weights follow Methods:
      - gate-fraction weighted MSE: `w_gate_mse = 1.0`
      - total relative-retention weighted MSE: `w_total_mse = 0.85`
      - two-compartment retention Smooth-L1 (beta=0.15): `w_compartment_l1 = 0.08`
      - pairwise selective-window softplus margin: `w_window_margin = 0.045`
      - joint NB + BB negative log-likelihood: `w_joint_nll = 0.0003`
      - L2 parameter weight decay: `l2_penalty = 1e-4`
    """

    def __init__(
        self,
        num_states: int = 3,
        latent_dim: int = 16,
        phi_all: float = 25.0,
        kappa_gate: float = 40.0,
        w_gate_mse: float = 1.0,
        w_total_mse: float = 0.85,
        w_compartment_l1: float = 0.08,
        w_window_margin: float = 0.045,
        w_joint_nll: float = 0.0003,
        l2_penalty: float = 1e-4,
        eta_cap: float = 8.0,
        seed: int = 42,
    ) -> None:
        self.num_states = int(num_states)
        self.latent_dim = int(latent_dim)
        self.phi_all = float(phi_all)
        self.kappa_gate = float(kappa_gate)
        self.w_gate_mse = float(w_gate_mse)
        self.w_total_mse = float(w_total_mse)
        self.w_compartment_l1 = float(w_compartment_l1)
        self.w_window_margin = float(w_window_margin)
        self.w_joint_nll = float(w_joint_nll)
        self.l2_penalty = float(l2_penalty)
        self.eta_cap = float(eta_cap)
        self.seed = int(seed)

        self._dim_z: Optional[int] = None
        self._dim_d: Optional[int] = None
        self._num_drugs: Optional[int] = None
        self.hill_log_: Optional[np.ndarray] = None    # (D_drugs, K)
        self.hill_sat_: Optional[np.ndarray] = None    # (D_drugs, K)
        self.proj_z_: Optional[np.ndarray] = None      # (D_lat, dim_z)
        self.proj_d_: Optional[np.ndarray] = None      # (D_lat, dim_d)
        self.W_bilinear_: Optional[np.ndarray] = None  # (2, D_lat, D_lat)
        self.converged_: bool = False
        self.optimizer_message_: str = ""
        self.n_iter_: int = 0
        self.n_fev_: int = 0
        self.final_loss_: float = np.nan

    def _unpack(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._num_drugs is not None and self._dim_z is not None and self._dim_d is not None
        D_drugs, K, L = self._num_drugs, self.num_states, self.latent_dim
        idx = 0
        n1 = D_drugs * K
        hill_log = theta[idx : idx + n1].reshape(D_drugs, K)
        idx += n1
        hill_sat = theta[idx : idx + n1].reshape(D_drugs, K)
        idx += n1
        n_pz = L * self._dim_z
        proj_z = theta[idx : idx + n_pz].reshape(L, self._dim_z)
        idx += n_pz
        n_pd = L * self._dim_d
        proj_d = theta[idx : idx + n_pd].reshape(L, self._dim_d)
        idx += n_pd
        W = theta[idx:].reshape(2, L, L)
        return hill_log, hill_sat, proj_z, proj_d, W

    @staticmethod
    def _forward_with_cache(
        state_features: np.ndarray,
        drug_features: np.ndarray,
        specimen_idx: np.ndarray,
        drug_idx: np.ndarray,
        phi1: np.ndarray,
        phi2: np.ndarray,
        hill_log: np.ndarray,
        hill_sat: np.ndarray,
        proj_z: np.ndarray,
        proj_d: np.ndarray,
        W_bilinear: np.ndarray,
        eta_cap: float,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        uz = np.einsum("pkf,lf->pkl", state_features, proj_z)  # (P, K, L)
        hz = np.tanh(uz)                                       # (P, K, L)
        ud = drug_features @ proj_d.T                          # (D, L)
        hd = np.tanh(ud)                                       # (D, L)

        hz_obs = hz[specimen_idx]                              # (N, K, L)
        hd_obs = hd[drug_idx]                                  # (N, L)
        wh1 = hd_obs @ W_bilinear[0].T                         # (N, L)
        wh2 = hd_obs @ W_bilinear[1].T                         # (N, L)
        inter1 = np.sum(hz_obs * wh1[:, None, :], axis=-1)     # (N, K)
        inter2 = np.sum(hz_obs * wh2[:, None, :], axis=-1)     # (N, K)

        raw_eta = (
            phi1[:, None] * (hill_log[drug_idx] + inter1)
            + phi2[:, None] * (hill_sat[drug_idx] + inter2)
        )
        tanh_eta = np.tanh(raw_eta / eta_cap)
        eta = eta_cap * tanh_eta
        r_pred = np.exp(eta)
        cache = {
            "hz": hz,
            "hd": hd,
            "hz_obs": hz_obs,
            "hd_obs": hd_obs,
            "wh1": wh1,
            "wh2": wh2,
            "tanh_eta": tanh_eta,
        }
        return r_pred, cache

    def fit(
        self,
        state_features: np.ndarray,
        drug_features: np.ndarray,
        pi_dmso: np.ndarray,
        b_gate: np.ndarray,
        lambda_0: np.ndarray,
        specimen_idx: np.ndarray,
        drug_idx: np.ndarray,
        concentration: np.ndarray,
        n_all: np.ndarray,
        n_gate: np.ndarray,
        area_offset: Optional[np.ndarray] = None,
        replicate_weights: Optional[np.ndarray] = None,
        max_iter: int = 1200,
        strict_convergence: bool = False,
    ) -> "ZeroDoseCountMIL":
        """Fits the zero-dose-anchored dual-channel count decoder with exact analytical gradients.

        Count and weight conventions:
          - `n_all` and `n_gate` are per-well integer counts scaled against `area_offset * lambda_0`.
            When physical replicate wells are summed into one row, pass the pooled exposure factor via
            `area_offset` (for example `area_offset = 2.0` for two summed equal-area wells).
          - `replicate_weights` are strictly positive per-row observation loss weights normalized by
            `sum(replicate_weights)` across all data terms without rescaling `lambda_0`.
        """
        Z = np.asarray(state_features, dtype=np.float64)
        E = np.asarray(drug_features, dtype=np.float64)
        pi = np.asarray(pi_dmso, dtype=np.float64)
        b = np.asarray(b_gate, dtype=np.float64).reshape(self.num_states)
        lam0 = np.asarray(lambda_0, dtype=np.float64)
        s_idx = np.asarray(specimen_idx, dtype=np.int64).reshape(-1)
        d_idx = np.asarray(drug_idx, dtype=np.int64).reshape(-1)
        conc = np.asarray(concentration, dtype=np.float64).reshape(-1)
        na, ng, gamma = _validate_count_arrays(n_all, n_gate, area_offset)

        if not (np.all(np.isfinite(Z)) and np.all(np.isfinite(E)) and np.all(np.isfinite(pi)) and np.all(np.isfinite(b))):
            raise ValueError("state_features, drug_features, pi_dmso and b_gate must be finite.")
        if np.any(lam0 <= 0.0) or not np.all(np.isfinite(lam0)):
            raise ValueError("lambda_0 must be strictly positive and finite.")
        if np.any(b < 0.0) or np.any(b > 1.0):
            raise ValueError("b_gate must lie in [0, 1].")

        P_spec, K, dim_z = Z.shape
        num_drugs, dim_d = E.shape
        N = na.size
        if K != self.num_states:
            raise ValueError(f"Expected {self.num_states} states, got {K}")
        if not (s_idx.size == N and d_idx.size == N and conc.size == N):
            raise ValueError("specimen_idx, drug_idx, concentration and n_all must have identical length N.")

        phi1, phi2 = concentration_basis(conc)
        if replicate_weights is None:
            w_rep = np.ones(N, dtype=np.float64)
        else:
            w_rep = np.asarray(replicate_weights, dtype=np.float64).reshape(N)
            if not np.all(np.isfinite(w_rep)) or np.any(w_rep <= 0.0):
                raise ValueError("replicate_weights must be finite and strictly positive.")

        self._dim_z = dim_z
        self._dim_d = dim_d
        self._num_drugs = num_drugs

        rng = np.random.default_rng(self.seed)
        L = self.latent_dim
        theta0 = np.concatenate(
            [
                np.zeros(num_drugs * K, dtype=np.float64),
                np.zeros(num_drugs * K, dtype=np.float64),
                0.05 * rng.standard_normal(L * dim_z),
                0.05 * rng.standard_normal(L * dim_d),
                0.05 * rng.standard_normal(2 * L * L),
            ]
        )

        pi_obs = pi[s_idx]                                               # (N, K)
        pb_obs = pi_obs * b[None, :]                                     # (N, K)
        denom_yield = np.maximum(gamma * lam0[s_idx], 1.0)
        na_f = na.astype(np.float64)
        ng_f = ng.astype(np.float64)
        obs_rel_tot = na_f / denom_yield
        q0_spec = np.clip(pi @ b, 0.03, 0.97)
        q0_obs = q0_spec[s_idx]
        obs_q_gate = np.where(na > 0, ng_f / np.maximum(na_f, 1.0), q0_obs)
        gate_wt = np.where(na > 0, w_rep, 0.0)

        rb_obs = (ng_f / denom_yield) / q0_obs
        rh_obs = ((na_f - ng_f) / denom_yield) / (1.0 - q0_obs)
        win_idx = np.flatnonzero((conc > 0.0) & (rb_obs <= 0.60) & (rh_obs >= 0.80))
        non_win_idx = np.flatnonzero((conc > 0.0) & ~((rb_obs <= 0.60) & (rh_obs >= 0.80)))
        if win_idx.size > 128:
            win_idx = win_idx[:: max(1, win_idx.size // 128)][:128]
        if non_win_idx.size > 128:
            non_win_idx = non_win_idx[:: max(1, non_win_idx.size // 128)][:128]
        has_win_pairs = (self.w_window_margin > 0.0) and (win_idx.size > 0) and (non_win_idx.size > 0)

        pos_n = na > 0
        eps_q = 1e-6
        beta_huber = 0.15
        inv_W = 1.0 / float(max(np.sum(w_rep), 1e-12))

        def _loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                hl, hs, pz, pd, W = self._unpack(theta)
                r_pred, cache = self._forward_with_cache(
                    Z, E, s_idx, d_idx, phi1, phi2, hl, hs, pz, pd, W, self.eta_cap
                )
                m1 = np.maximum(np.sum(pi_obs * r_pred, axis=-1), 1e-15)     # (N,)
                m2 = np.sum(pb_obs * r_pred, axis=-1)                        # (N,)
                q_raw = m2 / m1                                              # (N,)

                # 1. Gate-fraction & total-retention MSE
                diff_q = q_raw - obs_q_gate
                loss = self.w_gate_mse * inv_W * float(np.sum(gate_wt * diff_q**2))
                dq_raw = (2.0 * self.w_gate_mse * inv_W) * gate_wt * diff_q

                diff_tot = m1 - obs_rel_tot
                loss += self.w_total_mse * inv_W * float(np.sum(w_rep * diff_tot**2))
                dm1 = (2.0 * self.w_total_mse * inv_W) * w_rep * diff_tot
                dm2 = np.zeros(N, dtype=np.float64)

                # 2. Compartment Smooth-L1 (beta = 0.15)
                rb_pred = m2 / q0_obs
                rh_pred = (m1 - m2) / (1.0 - q0_obs)
                if self.w_compartment_l1 > 0.0:
                    drb = rb_pred - rb_obs
                    drh = rh_pred - rh_obs
                    l1_b = np.where(np.abs(drb) < beta_huber, 0.5 * drb**2 / beta_huber, np.abs(drb) - 0.5 * beta_huber)
                    l1_h = np.where(np.abs(drh) < beta_huber, 0.5 * drh**2 / beta_huber, np.abs(drh) - 0.5 * beta_huber)
                    loss += self.w_compartment_l1 * inv_W * float(np.sum(w_rep * (l1_b + l1_h)))

                    g_rb = (self.w_compartment_l1 * inv_W) * w_rep * np.clip(drb / beta_huber, -1.0, 1.0)
                    g_rh = (self.w_compartment_l1 * inv_W) * w_rep * np.clip(drh / beta_huber, -1.0, 1.0)
                    dm2 += g_rb / q0_obs - g_rh / (1.0 - q0_obs)
                    dm1 += g_rh / (1.0 - q0_obs)

                # 3. Pairwise selective-window softplus margin
                if has_win_pairs:
                    u_h = rh_pred / 0.80
                    z_cap = 10.0 * (1.2 - u_h)
                    soft_u = 1.2 - 0.1 * np.logaddexp(0.0, z_cap)
                    dsoft_du = expit(z_cap)
                    sel_sc = soft_u - rb_pred / 0.65

                    margin_mat = sel_sc[win_idx][:, None] - sel_sc[non_win_idx][None, :]
                    arg_sp = 0.25 - 3.0 * margin_mat
                    sp_val = np.logaddexp(0.0, arg_sp)
                    pair_w = w_rep[win_idx][:, None] * w_rep[non_win_idx][None, :]
                    pair_w_sum = float(np.sum(pair_w))
                    loss += self.w_window_margin * float(np.sum(pair_w * sp_val)) / pair_w_sum

                    dsp = (-3.0 * self.w_window_margin / pair_w_sum) * pair_w * expit(arg_sp)
                    dsel = np.zeros(N, dtype=np.float64)
                    np.add.at(dsel, win_idx, np.sum(dsp, axis=1))
                    np.add.at(dsel, non_win_idx, -np.sum(dsp, axis=0))

                    g_rh_win = dsel * (dsoft_du / 0.80)
                    g_rb_win = -dsel / 0.65
                    dm1 += g_rh_win / (1.0 - q0_obs)
                    dm2 += g_rb_win / q0_obs - g_rh_win / (1.0 - q0_obs)

                # 4. Joint NB + conditional BB negative log-likelihood (per-well scale: mu_int = denom_yield * m1)
                if self.w_joint_nll > 0.0:
                    mu_int = denom_yield * m1
                    q_safe = eps_q + (1.0 - 2.0 * eps_q) * np.clip(q_raw, 0.0, 1.0)
                    ll_nb = log_nb_pmf(na, mu_int, self.phi_all)
                    ll_bb = log_bb_pmf(ng, na, q_safe, self.kappa_gate)
                    loss += -self.w_joint_nll * inv_W * float(np.sum(w_rep * (ll_nb + ll_bb)))

                    d_nll_dmu = self.phi_all * (mu_int - na_f) / (mu_int * (self.phi_all + mu_int))
                    dm1 += (self.w_joint_nll * inv_W) * w_rep * d_nll_dmu * denom_yield

                    if np.any(pos_n):
                        al = self.kappa_gate * q_safe[pos_n]
                        be = self.kappa_gate * (1.0 - q_safe[pos_n])
                        gi = ng_f[pos_n]
                        ni = na_f[pos_n]
                        d_nll_dqsafe = -self.kappa_gate * (psi(gi + al) - psi(al) - psi(ni - gi + be) + psi(be))
                        dq_nll = np.zeros(N, dtype=np.float64)
                        dq_nll[pos_n] = (self.w_joint_nll * inv_W) * w_rep[pos_n] * (1.0 - 2.0 * eps_q) * d_nll_dqsafe
                        dq_raw += dq_nll

                # Propagate dq_raw -> (dm1, dm2) -> dr_pred -> d(raw_eta)
                dm2 += dq_raw / m1
                dm1 += -dq_raw * m2 / (m1**2)

                dr = dm1[:, None] * pi_obs + dm2[:, None] * pb_obs           # (N, K)
                d_raw_eta = dr * r_pred * (1.0 - cache["tanh_eta"] ** 2)     # (N, K)

                g1 = d_raw_eta * phi1[:, None]                               # (N, K)
                g2 = d_raw_eta * phi2[:, None]                               # (N, K)

                g_hl = np.zeros_like(hl)
                g_hs = np.zeros_like(hs)
                np.add.at(g_hl, d_idx, g1)
                np.add.at(g_hs, d_idx, g2)

                hz_obs = cache["hz_obs"]                                     # (N, K, L)
                hd_obs = cache["hd_obs"]                                     # (N, L)
                g_W0 = np.einsum("nk,nkl,nm->lm", g1, hz_obs, hd_obs)
                g_W1 = np.einsum("nk,nkl,nm->lm", g2, hz_obs, hd_obs)
                g_W = np.stack([g_W0, g_W1], axis=0)

                d_hz_obs = g1[:, :, None] * cache["wh1"][:, None, :] + g2[:, :, None] * cache["wh2"][:, None, :]
                d_hz = np.zeros((P_spec, K, L), dtype=np.float64)
                np.add.at(d_hz, s_idx, d_hz_obs)
                d_uz = d_hz * (1.0 - cache["hz"] ** 2)
                g_pz = np.einsum("pkl,pkf->lf", d_uz, Z)

                zh1 = np.einsum("nk,nkl->nl", g1, hz_obs)                    # (N, L)
                zh2 = np.einsum("nk,nkl->nl", g2, hz_obs)                    # (N, L)
                d_hd_obs = zh1 @ W[0] + zh2 @ W[1]                           # (N, L)
                d_hd = np.zeros((num_drugs, L), dtype=np.float64)
                np.add.at(d_hd, d_idx, d_hd_obs)
                d_ud = d_hd * (1.0 - cache["hd"] ** 2)
                g_pd = d_ud.T @ E

                grad_theta = np.concatenate([g_hl.ravel(), g_hs.ravel(), g_pz.ravel(), g_pd.ravel(), g_W.ravel()])

                # L2 parameter weight decay
                loss += self.l2_penalty * float(np.sum(theta**2))
                grad_theta += (2.0 * self.l2_penalty) * theta
                if not (np.isfinite(loss) and np.all(np.isfinite(grad_theta))):
                    return 1e30, np.zeros_like(theta)
                return float(loss), grad_theta

        res = minimize(
            _loss_and_grad,
            theta0,
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": int(max_iter),
                "maxfun": max(5000, 10 * int(max_iter)),
                "maxcor": 30,
                "gtol": 1e-5,
            },
        )
        (
            self.hill_log_,
            self.hill_sat_,
            self.proj_z_,
            self.proj_d_,
            self.W_bilinear_,
        ) = self._unpack(res.x)
        self.converged_ = bool(res.success)
        self.optimizer_message_ = str(res.message)
        self.n_iter_ = int(res.nit)
        self.n_fev_ = int(res.nfev)
        self.final_loss_ = float(res.fun)

        if not self.converged_:
            msg = (
                f"ZeroDoseCountMIL L-BFGS-B did not meet convergence criteria after "
                f"{self.n_iter_} iterations ({self.n_fev_} evaluations): {self.optimizer_message_}"
            )
            if strict_convergence:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return self

    def predict_retentions(
        self,
        state_features: np.ndarray,
        drug_features: np.ndarray,
        specimen_idx: np.ndarray,
        drug_idx: np.ndarray,
        concentration: np.ndarray,
    ) -> np.ndarray:
        """Predicts state survival retentions r_{pk}(d, c) >= 0 with exact r_{pk}(d, 0) == 1."""
        if self.W_bilinear_ is None:
            raise RuntimeError("Call fit() before predict_retentions().")
        phi1, phi2 = concentration_basis(concentration)
        r_pred, _ = self._forward_with_cache(
            np.asarray(state_features, dtype=np.float64),
            np.asarray(drug_features, dtype=np.float64),
            np.asarray(specimen_idx, dtype=np.int64),
            np.asarray(drug_idx, dtype=np.int64),
            phi1,
            phi2,
            self.hill_log_,
            self.hill_sat_,
            self.proj_z_,
            self.proj_d_,
            self.W_bilinear_,
            self.eta_cap,
        )
        return r_pred


if TORCH_AVAILABLE:

    class TorchZeroDoseCountMIL(nn.Module):
        """Optional PyTorch FP64 zero-dose-anchored contextual Hill-bilinear MIL module."""

        def __init__(
            self,
            dim_z: int,
            dim_d: int,
            num_drugs: int,
            num_states: int = 3,
            latent_dim: int = 16,
            eta_cap: float = 8.0,
        ) -> None:
            super().__init__()
            self.num_states = int(num_states)
            self.eta_cap = float(eta_cap)
            self.drug_hill_log = nn.Parameter(torch.zeros(num_drugs, num_states, dtype=torch.float64))
            self.drug_hill_sat = nn.Parameter(torch.zeros(num_drugs, num_states, dtype=torch.float64))
            self.proj_z = nn.Linear(dim_z, latent_dim, bias=False, dtype=torch.float64)
            self.proj_d = nn.Linear(dim_d, latent_dim, bias=False, dtype=torch.float64)
            self.W_bilinear = nn.Parameter(0.02 * torch.randn(2, latent_dim, latent_dim, dtype=torch.float64))

        def forward(
            self,
            state_features: "torch.Tensor",
            drug_features: "torch.Tensor",
            specimen_idx: "torch.Tensor",
            drug_idx: "torch.Tensor",
            concentration: "torch.Tensor",
        ) -> "torch.Tensor":
            c = concentration.to(torch.float64)
            phi1 = torch.log1p(c)
            phi2 = c / (1.0 + c) - 0.5 * phi1
            hz = torch.tanh(self.proj_z(state_features.to(torch.float64)))[specimen_idx]
            hd = torch.tanh(self.proj_d(drug_features.to(torch.float64)))[drug_idx]
            inter1 = torch.einsum("nkl,lm,nm->nk", hz, self.W_bilinear[0], hd)
            inter2 = torch.einsum("nkl,lm,nm->nk", hz, self.W_bilinear[1], hd)
            raw_eta = (
                phi1.unsqueeze(-1) * (self.drug_hill_log[drug_idx] + inter1)
                + phi2.unsqueeze(-1) * (self.drug_hill_sat[drug_idx] + inter2)
            )
            return torch.exp(self.eta_cap * torch.tanh(raw_eta / self.eta_cap))


class DonorPredictionIntervalCalibrator:
    """Leverage-scaled Student-t prediction intervals calibrated on unseen donors (Protocol II)."""

    def __init__(self, ridge_alpha: float = 1.0, nominal_level: float = 0.90) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.nominal_level = float(nominal_level)
        self._coef: Optional[np.ndarray] = None
        self._gram_inv: Optional[np.ndarray] = None
        self._sigma_hat: Optional[float] = None
        self._df: Optional[float] = None

    @staticmethod
    def _augment(X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return np.column_stack([np.ones(X_arr.shape[0], dtype=np.float64), X_arr])

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, donor_ids: Optional[Sequence[str]] = None) -> "DonorPredictionIntervalCalibrator":
        Xa = self._augment(X_train)
        y = np.asarray(y_train, dtype=np.float64).reshape(-1)
        n, p = Xa.shape
        if y.size != n:
            raise ValueError("X_train and y_train must have matching sample count.")
        pen = self.ridge_alpha * np.eye(p, dtype=np.float64)
        pen[0, 0] = 0.0
        gram_inv = np.linalg.inv(Xa.T @ Xa + pen)
        coef = gram_inv @ (Xa.T @ y)

        if donor_ids is None:
            # Diagonal of symmetric ridge smoother H = Xa @ (Xa^T Xa + pen)^{-1} @ Xa^T; tr(H) = sum(H_ii)
            hat_diag_raw = np.sum((Xa @ gram_inv) * Xa, axis=1)
            eff_df = float(np.sum(hat_diag_raw))
            hat_diag = np.clip(hat_diag_raw, 0.0, 0.95)
            std_resid = (y - Xa @ coef) / np.sqrt(1.0 - hat_diag)
            df = max(1.0, float(n) - eff_df)
        else:
            donors = np.asarray(list(donor_ids))
            uniq = list(dict.fromkeys(donors.tolist()))
            std_list = []
            for d in uniq:
                te = donors == d
                tr = ~te
                if not np.any(tr):
                    continue
                gi_d = np.linalg.inv(Xa[tr].T @ Xa[tr] + pen)
                c_d = gi_d @ (Xa[tr].T @ y[tr])
                lev_d = np.sum((Xa[te] @ gi_d) * Xa[te], axis=1)
                std_list.append((y[te] - Xa[te] @ c_d) / np.sqrt(1.0 + np.maximum(0.0, lev_d)))
            std_resid = np.concatenate(std_list) if std_list else (y - Xa @ coef)
            df = max(1.0, float(len(uniq) - 1))

        self._coef = coef
        self._gram_inv = gram_inv
        self._sigma_hat = float(np.sqrt(np.mean(std_resid**2)))
        self._df = df
        return self

    def predict_interval(self, X_new: np.ndarray) -> Dict[str, np.ndarray]:
        """Returns point prediction, prediction interval (PI) and conditional-mean CI."""
        if self._coef is None or self._gram_inv is None or self._sigma_hat is None or self._df is None:
            raise RuntimeError("Call fit() before predict_interval().")
        Xa = self._augment(X_new)
        mean = Xa @ self._coef
        lev = np.maximum(0.0, np.sum((Xa @ self._gram_inv) * Xa, axis=1))
        crit = float(student_t.ppf(0.5 + 0.5 * self.nominal_level, df=self._df))
        pi_half = crit * self._sigma_hat * np.sqrt(1.0 + lev)
        ci_half = crit * self._sigma_hat * np.sqrt(np.maximum(lev, 1e-12))
        return {
            "mean": mean,
            "pi_lower": mean - pi_half,
            "pi_upper": mean + pi_half,
            "mean_ci_lower": mean - ci_half,
            "mean_ci_upper": mean + ci_half,
        }


def fit_plate_counts_table(
    df: "object",
    latent_dim: int = 8,
    max_iter: int = 1200,
    seed: int = 42,
    strict_convergence: bool = False,
) -> Dict[str, object]:
    """Convenience helper fitting `VehicleBaselineCalibrator` and `ZeroDoseCountMIL` from a plate count DataFrame.

    Expects columns `specimen_id`, `drug_id`, `concentration_um`, `n_all`, `n_gate`,
    optional `area_offset`, and baseline composition columns `pi_1 .. pi_K`.
    """
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        df = pd.read_csv(df)

    pi_cols = sorted([c for c in df.columns if c.startswith("pi_")], key=lambda s: int(s.split("_")[1]))
    if len(pi_cols) < 2:
        raise ValueError("Input table must include at least two baseline proportion columns ('pi_1', 'pi_2', ...).")

    K = len(pi_cols)
    spec_names = list(dict.fromkeys(df["specimen_id"].astype(str).tolist()))
    spec_to_idx = {s: i for i, s in enumerate(spec_names)}
    s_idx_all = np.array([spec_to_idx[s] for s in df["specimen_id"].astype(str)], dtype=np.int64)

    pi_base = np.zeros((len(spec_names), K), dtype=np.float64)
    for s_name, idx in spec_to_idx.items():
        rows_s = df.loc[df["specimen_id"].astype(str) == s_name, pi_cols].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(rows_s)) or np.any(rows_s < 0.0):
            raise ValueError(f"Specimen '{s_name}' has invalid baseline proportions.")
        if rows_s.shape[0] > 1 and float(np.max(np.abs(rows_s - rows_s[0:1]))) > 1e-6:
            raise ValueError(f"Specimen '{s_name}' has inconsistent baseline proportions across rows.")
        row_sum = float(np.sum(rows_s[0]))
        if row_sum <= 0.0:
            raise ValueError(f"Specimen '{s_name}' baseline proportions sum to zero.")
        pi_base[idx] = rows_s[0] / row_sum

    area_raw = None if "area_offset" not in df.columns else df["area_offset"].to_numpy(dtype=np.float64)
    n_all, n_gate, area_all = _validate_count_arrays(
        df["n_all"].to_numpy(), df["n_gate"].to_numpy(), area_raw
    )
    conc_all = df["concentration_um"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(conc_all)) or np.any(conc_all < 0.0):
        raise ValueError("concentration_um must be finite and non-negative.")

    dmso_mask = (conc_all == 0.0) | (df["drug_id"].astype(str).str.upper() == "DMSO")
    if not np.any(dmso_mask):
        raise ValueError("Input table must contain untreated control rows (concentration_um == 0 or drug_id == 'DMSO').")
    if np.any(dmso_mask & (conc_all > 0.0)):
        raise ValueError("Rows with drug_id == 'DMSO' must have concentration_um == 0.0.")

    cal = VehicleBaselineCalibrator().fit(
        specimen_idx=s_idx_all[dmso_mask],
        pi_baseline=pi_base,
        n_all_dmso=n_all[dmso_mask],
        n_gate_dmso=n_gate[dmso_mask],
        area_offset=area_all[dmso_mask],
    )

    treated_drugs = [
        d for d in dict.fromkeys(df.loc[~dmso_mask, "drug_id"].astype(str).tolist())
    ]
    if not treated_drugs:
        treated_drugs = ["DMSO"]
    drug_to_idx = {d: i for i, d in enumerate(treated_drugs)}
    d_idx_all = np.array([drug_to_idx.get(d, 0) for d in df["drug_id"].astype(str)], dtype=np.int64)

    state_eye = np.eye(K, dtype=np.float64)
    Z_states = np.stack(
        [np.column_stack([state_eye, np.full(K, cal.pi_dmso[p, 0]), cal.pi_dmso[p]]) for p in range(len(spec_names))],
        axis=0,
    )
    E_drugs = np.eye(len(treated_drugs), max(len(treated_drugs), 3), dtype=np.float64)

    model = ZeroDoseCountMIL(num_states=K, latent_dim=latent_dim, seed=seed).fit(
        state_features=Z_states,
        drug_features=E_drugs,
        pi_dmso=cal.pi_dmso,
        b_gate=cal.b_gate,
        lambda_0=cal.lambda_0,
        specimen_idx=s_idx_all,
        drug_idx=d_idx_all,
        concentration=conc_all,
        n_all=n_all,
        n_gate=n_gate,
        area_offset=area_all,
        max_iter=max_iter,
        strict_convergence=strict_convergence,
    )
    r_pred = model.predict_retentions(Z_states, E_drugs, s_idx_all, d_idx_all, conc_all)
    r_zero = model.predict_retentions(
        Z_states,
        E_drugs,
        np.arange(len(spec_names), dtype=np.int64),
        np.zeros(len(spec_names), dtype=np.int64),
        np.zeros(len(spec_names), dtype=np.float64),
    )
    return {
        "calibration": cal,
        "model": model,
        "specimen_ids": spec_names,
        "drug_ids": treated_drugs,
        "predicted_retentions": r_pred,
        "max_zero_dose_deviation": float(np.max(np.abs(r_zero - 1.0))),
        "optimizer_converged": bool(cal.optimizer_converged and model.converged_),
        "response_optimizer_iterations": model.n_iter_,
        "response_optimizer_evaluations": model.n_fev_,
    }
