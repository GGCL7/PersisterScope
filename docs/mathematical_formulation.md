# Mathematical Formulation

![PersisterScope](assets/header_hero.png)

PersisterScope models functional drug screens in which heterogeneous cell populations ($K \ge 3$ states) are summarized by low-dimensional well counts, typically total viable cells $N^{\mathrm{all}}$ and surface-marker-positive cells $N^{\mathrm{gate}}$. Because a $2 \times K$ linear observation operator has rank at most two, distinct subpopulation survival vectors can yield identical expected counts. The package separates physical survival estimation, polyhedral ranking certification and sequential or batch experiment selection.

## 1. Vehicle-Anchored Dual-Channel Count Model (`persisterscope.counts`)

![Vehicle-Anchored Dual-Channel Count Model](assets/module1_dual_channel_counts.png)

Let $N_{pdcw}^{\mathrm{all}} \in \mathbb{N}_0$ and $N_{pdcw}^{\mathrm{gate}} \in \{0, \dots, N_{pdcw}^{\mathrm{all}}\}$ denote the integer total viable count and gated marker-positive count in replicate well $w$ of specimen $p$ treated with drug $d$ at concentration $c \ge 0$ ($c = 0$ denoting untreated DMSO vehicle controls). Their joint probability mass factorizes into a negative-binomial (NB) total count model and a conditional beta-binomial (BB) gate model:

$$P\!\left(N_{pdcw}^{\mathrm{all}}, N_{pdcw}^{\mathrm{gate}}\right) = P_{\mathrm{NB}}\!\left(N_{pdcw}^{\mathrm{all}} \;\middle|\; \gamma_{pdcw}\mu_{pdc}^{\mathrm{all}},\, \phi_{\mathrm{all}}\right) P_{\mathrm{BB}}\!\left(N_{pdcw}^{\mathrm{gate}} \;\middle|\; N_{pdcw}^{\mathrm{all}},\, q_{pdc},\, \kappa_{\mathrm{gate}}\right)$$

with degenerate point masses preserved at $\mu^{\mathrm{all}} = 0$, $N^{\mathrm{all}} = 0$ and $q \in \{0, 1\}$. Latent state survival retentions $r_{pk,dc} \ge 0$ map to expected counts via:

$$\mu_{pdc}^{\mathrm{all}} = \Lambda_{p0} \sum_{k=1}^K \tilde{\pi}_{pk}^{\mathrm{DMSO}} r_{pk,dc}, \qquad q_{pdc} = \frac{\sum_{k=1}^K b_k \tilde{\pi}_{pk}^{\mathrm{DMSO}} r_{pk,dc}}{\sum_{k=1}^K \tilde{\pi}_{pk}^{\mathrm{DMSO}} r_{pk,dc}}$$

where $\Lambda_{p0} > 0$ is the untreated vehicle cell yield (requiring strictly positive total viable counts across each specimen's untreated DMSO wells), $\tilde{\pi}_{pk}^{\mathrm{DMSO}} = \pi_{pk} e^{\delta_k} / \sum_j \pi_{pj} e^{\delta_j}$ ($\delta_K = 0$) models baseline-to-vehicle compositional drift, and $b_k \in (0, 1)$ is the marker positivity of state $k$. Local identifiability of the shared vehicle drift and gate vector $(\delta_1, \dots, \delta_{K-1}, b_1, \dots, b_K)$ from untreated controls requires the $P_{\mathrm{info}} \times (2K - 1)$ vehicle-gate Jacobian across specimens with positive vehicle counts to have full column rank $2K - 1$; `VehicleBaselineCalibrator` rejects zero-yield control specimens by default and emits a `UserWarning` when `jacobian_rank < 2K - 1`.

For parametric response fitting across concentrations, `ZeroDoseCountMIL` parameterizes log-retentions using zero-dose concentration basis functions $\phi_1(c) = \log(1 + c)$ and $\phi_2(c) = c/(1 + c) - \tfrac{1}{2}\log(1 + c)$, with smooth bounding $\eta_\theta = \eta_{\mathrm{cap}} \tanh(\tilde{\eta}_\theta / \eta_{\mathrm{cap}})$. Because $\phi_1(0) = \phi_2(0) = 0$, predicted retentions satisfy $r_{pk}(d, 0) = 1$ identically at zero dose regardless of parameter values; numerical convergence is verified independently via `model.converged_` (`L-BFGS-B` projected-gradient norm with exact analytical backpropagation). Each row $(N_i^{\mathrm{all}}, N_i^{\mathrm{gate}})$ represents a per-well count scaled against $\gamma_i \Lambda_{p(i),0}$ (`area_offset` $\gamma_i$ encodes physical imaged area or pooled well multiplicity, whereas `replicate_weights` weights per-row loss contributions without rescaling $\Lambda_{p0}$). The composite objective combines five terms plus $L_2$ weight decay:

$$\mathcal{L}(\theta) = w_{\mathrm{gate}}\,\mathcal{L}_{\mathrm{gate\text{-}MSE}} + w_{\mathrm{tot}}\,\mathcal{L}_{\mathrm{tot\text{-}MSE}} + w_{\mathrm{comp}}\,\mathcal{L}_{\mathrm{Smooth}L_1} + w_{\mathrm{win}}\,\mathcal{L}_{\mathrm{window}} + w_{\mathrm{nll}}\,\mathcal{L}_{\mathrm{NB+BB}} + \lambda_2 \|\theta\|_2^2$$

with default weights $(w_{\mathrm{gate}}, w_{\mathrm{tot}}, w_{\mathrm{comp}}, w_{\mathrm{win}}, w_{\mathrm{nll}}, \lambda_2) = (1.0,\, 0.85,\, 0.08,\, 0.045,\, 0.0003,\, 10^{-4})$. This CPU implementation captures the core mathematical formulation for method demonstration and verification; large-scale cohort experiments trained with mini-batch stochastic optimization and custom pair-sampling caps require the corresponding cohort datasets and training scripts.

## 2. Constant-Moment Kullback-Leibler Retraction (`persisterscope.retraction`)

![Constant-Moment KL Retraction](assets/module2_kl_retraction.png)

Define the $2 \times K$ linear moment operator:

$$A_p = \begin{bmatrix} (\tilde{\pi}_p^{\mathrm{DMSO}})^\top \\ (\tilde{\pi}_p^{\mathrm{DMSO}} \odot b)^\top \end{bmatrix} \in \mathbb{R}^{2 \times K}$$

Given an interior base prediction $r^{(0)} \in \mathbb{R}_{>0}^K$ with fitted moments $m^{(0)} = A_p r^{(0)}$ and an external prior log-shift $\Delta \in \mathbb{R}^K$, adding $\Delta$ directly or taking a first-order tangent step in log space moves off the constant-moment set and changes the fitted count likelihood. Following generalized $I$-projection onto linear moment families (Csiszár, *Ann. Probab.* 3, 146-158, 1975), `retract_kl_constant_moment` solves:

$$r^\star(\Delta) = \arg\min_{r \in \mathbb{R}_{\ge 0}^K} \sum_{k=1}^K \tilde{\pi}_{pk}^{\mathrm{DMSO}} \left( r_k \log \frac{r_k}{r_k^{(0)} e^{\Delta_k}} - r_k + r_k^{(0)} e^{\Delta_k} \right) \quad \text{subject to} \quad A_p r = m^{(0)}$$

When $r^{(0)} > 0$ and $b$ is non-constant across active states ($\tilde{\pi}_{pk}^{\mathrm{DMSO}} > 0$), strong Lagrangian duality gives a unique interior solution:

$$r_k^\star(\Delta) = r_k^{(0)} \exp\!\left(\Delta_k + \lambda_1^\star + \lambda_2^\star b_k\right)$$

where $(\lambda_1^\star, \lambda_2^\star) \in \mathbb{R}^2$ maximizes the strictly concave dual $\mathcal{D}(\lambda_1, \lambda_2) = -\sum_k \tilde{\pi}_{pk}^{\mathrm{DMSO}} r_k^{(0)} \exp(\Delta_k + \lambda_1 + \lambda_2 b_k) + \lambda_1 m_1^{(0)} + \lambda_2 m_2^{(0)}$, solved via shift-compensated damped $2 \times 2$ Newton steps (default gradient tolerance $10^{-14}$).

When projecting directly onto empirical moments $m^{\mathrm{obs}}$ within a bounded biological box $[0, r_{\max}]^K$, `retract_onto_observed_moments` handles three regimes explicitly:
1. **Zero-moment boundary** ($m_1^{\mathrm{obs}} = 0, m_2^{\mathrm{obs}} = 0$): returns $r_k^\star = 0$ on active states (`status="converged_zero_boundary"`);
2. **Face-pinned boundaries**: identifies coordinates pinned to $0$ or $r_{\max}$ across $\{r \in [0, r_{\max}]^K : A_p r = m^{\mathrm{obs}}\}$ via auxiliary linear programs before solving on the remaining free support;
3. **Box-constrained $C^1$ dual and primal fallback** (`r_max is not None`): because the $\tilde{\pi}_{pk}^{\mathrm{DMSO}}$ weights appear in both the generalized KL objective and the rows of $A_p$, they cancel in the stationarity condition on active states, giving $r_k(\lambda) = \min\!\left(r_{\max},\, q_k \exp(\lambda_1 + \lambda_2 b_k)\right)$ (`status="converged_box_boundary"` when at least one coordinate touches $0$ or $r_{\max}$, and `"converged_interior"` otherwise), returning `None` when $\{r \in [0, r_{\max}]^K : A_p r = m^{\mathrm{obs}}\} = \emptyset$.

## 3. Polyhedral Certification and Farkas Conflict Diagnosis (`persisterscope.certification`)

![Polyhedral Certification](assets/module3_polyhedral_certification.png)

For $P \ge 1$ mixtures with normalized pool weights $w \in \Delta^{P-1}$ and per-pool survival vectors $r_p \in [0, r_{\max}]^K$, `PolyhedralCertifier` evaluates four nested assumption sets:
- `C_M`: measurement slabs $|a_{p,i}^\top r_p - y_{p,i}| \le h_{p,i}$ within each pool $p$ over $[0, r_{\max}]^K$;
- `C_MS`: measurement slabs coupled with weighted-mean cross-pool sharing $\bar{r}_k = \sum_{p=0}^{P-1} w_p r_{p,k}$ and $|r_{p,k} - \bar{r}_k| \le \varepsilon$;
- `C_MP`: measurement slabs intersected with explicit prior box bounds $r_{\mathrm{lo}} \le r_p \le r_{\mathrm{hi}}$;
- `C_MSP`: intersection of multi-pool sharing and prior box bounds.

**Target invariance:** Across all four assumption sets, `target_pool_index = p*` (default `0`) evaluates the exact same pool-specific contrast $g_q(r_{p^\star}) = c_q^\top r_{p^\star} - b_q$, whereas `target_pool_index = None` evaluates the cross-pool weighted mean $\sum_p w_p c_q^\top r_p - b_q$. Because strengthening assumptions from `C_M` to `C_MS`, `C_MP` or `C_MSP` only shrinks or preserves the feasible set for an unchanged linear objective, feasible nested intervals satisfy $L_{\mathrm{inner}} \ge L_{\mathrm{outer}}$ and $U_{\mathrm{inner}} \le U_{\mathrm{outer}}$ and cannot invert a certified sign.

For indifference margin $\tau_q \ge 0$ and solver tolerance $\eta_{\mathrm{tol}} > 0$, outward weak-dual padding produces verified bounds $[L_q, U_q]$ cross-checked against primal feasibility violations:
1. `incompatible_conflict` ($\mathcal{P}_t = \emptyset$ verified by a positive Phase-I Farkas witness): returns `lower_bound = upper_bound = None`, jointly $L_1$-normalized inequality multipliers `measurement_weights` ($y_{\mathrm{ub}} \ge 0$) and equality multipliers `equality_weights` ($\nu_{\mathrm{eq}}$, enabling solver-free verification via `verify_farkas_conflict_witness`), active `constraint_labels`, and exact scaled single-LP minimum half-width inflation $\alpha^\star = \min\{\alpha \ge 1 : \mathcal{P}_t(\alpha h) \neq \emptyset\}$ (`None` if conflicting rows have $h_i = 0$);
2. `solver_unresolved`: returned if LP solvers fail numerical verification without a positive Farkas infeasibility certificate;
3. `certified_positive` ($L_q > \tau_q + \eta_{\mathrm{tol}}$ with a verified feasible primal witness);
4. `certified_negative` ($U_q < -\tau_q - \eta_{\mathrm{tol}}$ with a verified feasible primal witness);
5. `uncertified_abstained` ($[L_q, U_q]$ intersects $[-\tau_q - \eta_{\mathrm{tol}}, \tau_q + \eta_{\mathrm{tol}}]$, with `has_verified_positive_witness` and `has_verified_negative_witness` distinguishing verified two-sided ambiguity from conservative abstention).

Under `C_MS` and `C_MSP`, `compute_critical_flip_radius` first solves an exact LP for `min_feasibility_eps` $=\min\{\varepsilon \ge 0 : \mathcal{P}(\varepsilon) \neq \emptyset\}$. When $\varepsilon = 0$ is feasible, $h_{\mathrm{crit}}(q)$ equals `0.0` if uncertified at $\varepsilon = 0$, the exact minimum $\varepsilon^\star > 0$ at which a feasible point touches the tie band, or `None` with `critical_flip_radius_unbounded = True` if single-pool constraints already certify the target for all $\varepsilon \ge 0$.

## 4. Two-Step Geometric Planning and Biopsy Well Selection (`persisterscope.planning`)

![Rolling Two-Step Planning](assets/module4_twostep_planning.png)

### 4.1 Single Tie-Band Projection and 2D Convex-Hull Look-Ahead (`TwoStepProjectionPlanner`)

Under exact shared-state geometry ($\varepsilon = 0$), let $\mathcal{P}_t \subset [0, r_{\max}]^K$ be the revealed feasible polytope. For an unresolved query $q \in U_t$ with closed tie band $T_q = \{r : |c_q^\top r - b_q| \le \tau_q + \eta_{\mathrm{tol}}\}$ and a candidate measurement $(a_j, h_j)$, define the 1D interval projections:

$$I_j = [\ell_j, u_j] = \left\{a_j^\top r : r \in \mathcal{P}_t\right\}, \qquad J_{jq} = [\alpha_{jq}, \beta_{jq}] = \left\{a_j^\top r : r \in \mathcal{P}_t \cap T_q\right\}$$

**Theorem 2 (Single Tie-Band Projection):** A future reading $y_j$ is compatible with $\mathcal{P}_t$ ($\mathcal{P}_t \cap \{r : |a_j^\top r - y_j| \le h_j\} \neq \emptyset$) if and only if $y_j \in [\ell_j - h_j, u_j + h_j]$. Moreover, a **compatible** reading $y_j \in [\ell_j - h_j, u_j + h_j]$ certifies query $q$ outside $T_q$ if and only if $y_j \notin [\alpha_{jq} - h_j, \beta_{jq} + h_j]$ (readings outside $[\ell_j - h_j, u_j + h_j]$ produce an empty updated polytope and route to conflict diagnosis). Single-step expected certification gain therefore reduces to closed-form Gaussian interval probabilities over $[\ell_j - h_j, u_j + h_j] \setminus [\alpha_{jq} - h_j, \beta_{jq} + h_j]$. When $U_t = \emptyset$ (all target queries already certified), `select_next_experiment` returns `selected_action_id = None` and `selected_index = -1`.

To evaluate two-step adaptive (`P2`) and open-loop (`Po`) look-ahead scores, `TwoStepProjectionPlanner` partitions $[\ell_j - h_j, u_j + h_j]$ at all projection breakpoints $\{\alpha_{jq} - h_j, \beta_{jq} + h_j\}$ and places Gauss-Legendre quadrature nodes in predictive Gaussian CDF space (`split8`). For systems with $K \le 5$ states (`use_2d_hull=True`), polytope vertices are sliced by the Step-1 slab $|a_j^\top r - y_j| \le h_j$ at each node and projected onto 2D monotone-chain convex hulls $\mathcal{Q}_{q,k}(j, y_j) = \{(c_q^\top r, a_k^\top r) : r \in \mathcal{P}_t(j, y_j)\}$ to obtain Step-2 intervals without inner-loop linear programs. Systems with $K > 5$ fall back to direct HiGHS linear programming.

### 4.2 Boundary-Active Biopsy Selector (`BoundaryActiveSelector`, `S6`)

![Sparse Biopsy Well Selection](assets/module5_biopsy_and_pool_audit.png)

When clinical specimens have fixed cell proportions and wells must be plated in one batch prior to readout, `BoundaryActiveSelector` adapts threshold-focused active level-set design (Gotovos et al., *Proc. IJCAI*, 1344-1350, 2013) to low-rank bilinear drug embeddings by sequentially maximizing:

$$B(w) = \frac{\sum_{j \in J} a_j (v_w^\top P v_j)^2}{1 + v_w^\top P v_w} + \beta a_w \sigma_w^2$$

where $a_j = p_j(1 - p_j) + c_0$ weights candidates near the selectivity threshold $\tau$, and $P$ is updated sequentially via the Sherman-Morrison rank-1 formula after each selected well without observing assay responses.

## 5. Translational Guardrails and Transcriptomic Distillation

![Translational Guardrails](assets/module6_translational_guardrails.png)

- **Combination Antagonism Envelope (`mccormick_combination_tolerance`)**: Propagates single-agent bounds via McCormick bilinear envelopes to check selectivity under Bliss independence (`guaranteed_under_bliss_independence`) and compute the critical log-interaction multiplier $\exp(\Gamma^\star) = \min\{\tau_{\mathrm{mal}} / U_{\mathrm{mal}}(0),\, H_{\mathrm{norm}}(0) / \tau_{\mathrm{norm}}\}$.
- **Unbound Plasma Exposure Filter (`unbound_media_fraction`, `audit_dose_windows`)**: Converts human plasma unbound fraction $f_{\mathrm{u,plasma}}$ to serum-diluted culture media unbound fraction ($\nu = 0.10$ for 10% FBS) via mass-action scaling $f_{\mathrm{u,media}} = [1 + \nu(f_{\mathrm{u,plasma}}^{-1} - 1)]^{-1}$, checking $c^\star f_{\mathrm{u,media}} \le f_{\mathrm{u,plasma}} C_{\max,\mathrm{plasma}}$ on the optimal sub-maximal selective dose $c^\star < c_{\max}$ (falling back to `lowest_selective_dose` only when the maximum tested concentration is the sole selective point).
- **Blood-First Grey-Zone Triage (`BloodFirstGreyZoneCalibrator`)**: Calibrates a symmetric margin $\pm\delta$ around a peripheral-blood score cutoff, reporting `evaluate_leave_one_donor_out` out-of-fold concordance and `direct_blood_concordance = None` whenever 100% of decisions fall inside the referral grey zone.
- **Longitudinal State-Transition Lower Bound (`conditional_plasticity_lower_bound`)**: Bounds excess post-treatment state proportions beyond selective survival ($s \ge \underline{s}$) and bounded division ($g_{\max}$) at simultaneous confidence level $1 - \alpha$ via Bonferroni-allocated one-sided Clopper-Pearson binomial limits:
  $$L_{1-\alpha}(s; g_{\max}) = \sum_{k=1}^K \max\!\left(0,\; L_{t,k} - \frac{g_{\max} U_{0,k}}{\underline{s}}\right)$$

![Transcriptomic Transfer](assets/module7_rna_molecular_transfer.png)

- **32-Gene Four-Module Transcriptomic Distillation (`persisterscope.transcriptomics`)**: Subtracts non-malignant bystander survival from dual-channel moments (`deconfound_two_compartment_retention`, requiring $b_{\mathrm{mal}} \neq b_{\mathrm{bys}}$, or `compute_mil_kl_malignant_targets` with `on_infeasible="raise"` by default), then fits 4-module ridge weights across the 32-gene panel. By Theorem 1.3 (`audit_retained_mass_widths`), total retained malignant mass $(\tilde{\pi}_1 r_1 + \tilde{\pi}_2 r_2)/(\tilde{\pi}_1 + \tilde{\pi}_2)$ is algebraically determined by two-channel moments when $b_1 = b_2 \neq b_3$, and remains tightly bounded relative to intra-malignant substate contrasts whenever $b_1, b_2 \gg b_3$; consistent with this mechanism, the built-in AML venetoclax `MIL_Plus_KL` and `Direct_2Comp` reference fits exhibit strong empirical weight collinearity (`0.9999995`).

## References

1. Csiszár, I. $I$-divergence geometry of probability distributions and minimization problems. *Ann. Probab.* **3**, 146-158 (1975).
2. Gotovos, A., Casati, N., Hitz, G. & Krause, A. Active learning for level set estimation. *Proc. Twenty-Third International Joint Conference on Artificial Intelligence (IJCAI)*, 1344-1350 (2013).
