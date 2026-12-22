![PersisterScope](docs/assets/header_hero.png)

English | [简体中文](./README-zh.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-0D9488.svg)](./LICENSE)

**PersisterScope** is a Python package for analysing pooled and biopsy-based functional drug screens where heterogeneous cell populations are observed through aggregate well counts (such as total viable cells and cells positive for a surface marker). When two or more cell states share a marker gate, distinct subpopulation survival rates can produce identical well counts, while proportion-only readouts lose absolute cell-killing scale.

PersisterScope separates three tasks that require different mathematical assumptions:

1. **Physical survival estimation** (`persisterscope.counts`, `persisterscope.retraction`): Fits a zero-dose-anchored dual-channel count model (`r_k(d, 0) = 1`) calibrated to on-plate untreated DMSO controls, and projects optional biological priors onto the constant-moment manifold so prior exploration preserves fitted expected counts.
2. **Subpopulation ranking certification** (`persisterscope.certification`): Uses primal-dual linear programming (`SciPy HiGHS`) to compute outward-padded lower and upper bounds on a fixed target linear contrast across `C_M`, `C_MS`, `C_MP` and `C_MSP`, abstaining when bounds straddle zero and extracting Phase-I Farkas witnesses when observations conflict.
3. **Sequential and batch experiment selection** (`persisterscope.planning`): Selects follow-up cell mixtures under shared-state geometry via 1D tie-band projection and 2D convex-hull two-step look-ahead (`P2` / `Po`), or selects informative drug wells on fixed-composition biopsy plates before assay readout via rank-1 Sherman-Morrison inverse-design updates (`S6`).

The package also includes quantitative utilities for downstream assay interpretation (`persisterscope.translational`, `persisterscope.transcriptomics`), including McCormick drug-combination envelopes, serum-dilution unbound plasma exposure checks, leave-one-donor-out peripheral-blood grey-zone calibration, Clopper-Pearson lower bounds on longitudinal state transitions, and 4-module bulk RNA ridge distillation.

For full equations, convergence conditions and input file schemas, see [`docs/mathematical_formulation.md`](./docs/mathematical_formulation.md), [`docs/data_formats.md`](./docs/data_formats.md) and [`docs/cli_reference.md`](./docs/cli_reference.md). Questions can be directed to `tylerlv@tencent.com` or `junwen@hku.hk`.

> **Note:** This software is intended for methodological and biological research only. It is not a medical device and must not be used for clinical diagnosis or treatment selection.

## Overview

![PersisterScope Framework Overview](docs/assets/overview_full.png)

| Module | Primary API / CLI | Inputs | Operating Scope & Behaviour |
| :--- | :--- | :--- | :--- |
| Count model | `ZeroDoseCountMIL`<br>`persisterscope fit-counts` | Integer `(n_all, n_gate)`, baseline `pi`, DMSO controls | Composite dual-channel objective (gate/total MSE, compartment Smooth-L1, selective-window margin, NB+BB NLL) with analytical gradients and donor Student-t prediction intervals. |
| KL retraction | `retract_kl_constant_moment`<br>`persisterscope retract-kl` | Base prediction `r_base`, prior log-shift `delta`, `pi_dmso`, `b_gate` | 2-multiplier generalized I-projection preserving `A_p r* = A_p r_base`, plus box-constrained (`0 <= r_k <= r_max`) moment projection via `retract_onto_observed_moments`. |
| LP certifier | `PolyhedralCertifier`<br>`persisterscope certify` | Weight matrices `A`, observations `y`, noise half-widths `h` | Target-invariant primal-dual LP bounds `[L_q, U_q]` across `C_M`, `C_MS`, `C_MP`, `C_MSP`, exact LP inflation `alpha*` on conflict, and critical flip radius `h_crit`. |
| Pool planner | `TwoStepProjectionPlanner`<br>`persisterscope plan-pools` | Revealed history, candidate mixtures, target queries | Shared-state (`eps = 0`) 1D tie-band projection + segmented CDF quadrature (`split8`); uses 2D convex-hull slicing for `K <= 5` and HiGHS LP for `K > 5`. |
| Biopsy selector | `BoundaryActiveSelector`<br>`persisterscope select-wells` | Candidate embeddings `v_j`, prior `(mu_j, sd_j)`, well budget | Pre-readout batch well selector (`S6`) near selectivity threshold `tau`; post-assay completion and intervals are fitted separately via `persisterscope.counts`. |
| Assay guardrails | `persisterscope.translational`<br>`audit-pk`, `plasticity-bound` | Dose curves, plasma `(C_max, f_u)`, PB/BM scores, state counts | Bliss/McCormick interaction tolerance, 10% FBS `f_u` scaling, LODO 2-stage grey-zone triage, and binomial union-bound transition floor `L_{1-alpha}(s; g_max)`. |
| RNA distillation | `TranscriptomicDistiller`<br>`persisterscope score-rna` | Log-normalized expression across the 32-gene panel | Fits deconfounded 4-module ridge weights or applies AML venetoclax reference weights (cohort z-scoring or frozen reference standardizer; `>= 3` genes per multi-gene module). |

## Installation

Install from a local clone with `pip`:

```bash
cd PersisterScope
pip install -e .
```

Optional dependencies (`torch` for FP64 PyTorch set-decoder modules; `pytest` for test runner):

```bash
pip install -e ".[torch,dev]"
```

Conda and Docker environments are also provided:

```bash
# Conda
conda env create -f environment.yaml
conda activate persisterscope

# Docker
docker build -t persisterscope:latest -f docker/Dockerfile .
docker run --rm persisterscope:latest persisterscope --help
```

## Workflows & Usage

Runnable scripts using synthetic inputs in `examples/data/` are located under [`examples/`](./examples/). All code snippets below can be executed directly from the repository root.

### 1. Dual-Channel Count Calibration and Response Fitting

![Dual-Channel Count Learning](docs/assets/module1_dual_channel_counts.png)

`VehicleBaselineCalibrator` estimates untreated vehicle cell yields `lambda_0`, baseline-to-vehicle compositional drift `delta_drift`, and state marker-gate rates `b_gate` from `c = 0` DMSO control wells (emitting a warning if baseline compositions do not span the required Jacobian rank `2K - 1`). `ZeroDoseCountMIL` then minimizes the analytical-gradient composite dual-channel objective; `r_k(d, 0) = 1` holds by basis construction (`phi_l(0) = 0`), while `optimizer_converged` verifies numerical L-BFGS-B convergence.

```bash
persisterscope fit-counts --input examples/data/plate_counts_demo.csv
```

```python
import persisterscope as ps

fit_summary = ps.fit_plate_counts_table("examples/data/plate_counts_demo.csv", latent_dim=8)
cal = fit_summary["calibration"]

print("Specimens fitted:", len(fit_summary["specimen_ids"]))
print("Optimizer converged:", fit_summary["optimizer_converged"])
print("Estimated gate rates b_gate:", cal.b_gate.round(3))
print("Vehicle Jacobian rank:", f"{cal.jacobian_rank}/{cal.required_jacobian_rank}")
print("Max |r_k(d, 0) - 1|:", fit_summary["max_zero_dose_deviation"])
```

### 2. Constant-Moment KL Prior Retraction

![Constant-Moment KL Retraction](docs/assets/module2_kl_retraction.png)

Given a base prediction `r_base` and a prior log-shift `delta_prior`, `retract_kl_constant_moment` computes the generalized I-projection onto the constant-moment manifold `A_p r_star = A_p r_base`. For direct projection onto empirical moments within `[0, r_max]^K` (including zero or face-pinned boundaries), use `retract_onto_observed_moments(..., r_max=1.5)`.

```bash
persisterscope retract-kl \
  --r-base 0.42,0.58,0.91 \
  --delta -0.65,0.65,0.00 \
  --pi 0.45,0.30,0.25 \
  --b-gate 0.93,0.86,0.04
```

```python
import numpy as np
import persisterscope as ps

r_base = np.array([0.42, 0.58, 0.91])
pi_dmso = np.array([0.45, 0.30, 0.25])
b_gate = np.array([0.93, 0.86, 0.04])

res = ps.retract_kl_constant_moment(
    r_base=r_base,
    delta_prior=np.array([-0.65, 0.65, 0.0]),
    pi_dmso=pi_dmso,
    b_gate=b_gate,
)
print("status:", res.status, "converged:", res.converged)
print("r_star:", res.r_star.round(4))
print("moment_linf_residual:", res.moment_linf_residual)
```

Key fields on `KLRetractionResult`:
- `converged`, `status`: boolean convergence flag and solver regime (`converged_interior`, `converged_box_boundary`, `converged_zero_boundary`, etc.).
- `r_star`: retracted state retention vector `(K,)`.
- `lambda_star`: optimal dual multipliers `(lambda_1, lambda_2)`.
- `moment_linf_residual`: `max |A_p r_star - A_p r_base|`.

### 3. Polyhedral Bounds and Farkas Conflict Detection

![Polyhedral Certification](docs/assets/module3_polyhedral_certification.png)

`PolyhedralCertifier` bounds linear contrasts `c_q^T r - offset` across four nested assumption sets: single mixture (`C_M`), bounded cross-mixture sharing (`C_MS`), single mixture with explicit prior box bounds (`C_MP`), and their intersection (`C_MSP`). All four sets evaluate the exact same target (`target_pool_index=p*` for a specific specimen/pool `p*`, or `target_pool_index=None` for the weighted cross-pool mean), so adding compatible sharing or prior constraints yields nested intervals (`L_inner >= L_outer`, `U_inner <= U_outer`) without inverting the queried target.

```bash
persisterscope certify \
  --input examples/data/mixture_pools_demo.json \
  --assumption-set C_MS \
  --target-pool 0 \
  --sharing-eps 0.055
```

```python
import numpy as np
import persisterscope as ps

pool_a = ps.MixturePoolObservation(
    pool_id="pool_balanced",
    operator=np.array([[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.0, 0.0]]),
    y_obs=np.array([0.60, 0.25]),
    half_width=np.array([0.02, 0.02]),
)
pool_b = ps.MixturePoolObservation(
    pool_id="pool_state0_enriched",
    operator=np.array([[0.65, 0.10, 0.15, 0.10], [0.65, 0.10, 0.0, 0.0]]),
    y_obs=np.array([0.4225, 0.2375]),
    half_width=np.array([0.02, 0.02]),
)

query = ps.LinearQuery(name="r_0_minus_r_1", contrast=np.array([1.0, -1.0, 0.0, 0.0]), margin=0.0)
cert = ps.PolyhedralCertifier(num_states=4, r_max=1.5).certify_query(
    [pool_a, pool_b], query, ps.AssumptionSet.C_MS, target_pool_index=0, sharing_eps=0.055
)
assert cert.lower_bound is not None and cert.upper_bound is not None
print(cert.state.value, (round(cert.lower_bound, 3), round(cert.upper_bound, 3)), cert.critical_flip_radius)
```

Key fields on `ContrastCertificate`:
- `state`: one of `certified_positive`, `certified_negative`, `uncertified_abstained`, `incompatible_conflict`, or `solver_unresolved`.
- `lower_bound`, `upper_bound`: verified outward weak-dual padded interval `[L_q, U_q]` (`None` when infeasible or unresolved).
- `has_verified_positive_witness`, `has_verified_negative_witness`: whether feasible primal witnesses strictly above `+margin` and below `-margin` were both verified (distinguishing verified two-sided ambiguity from conservative abstention).
- `critical_flip_radius`, `min_feasibility_eps`: under `C_MS`/`C_MSP`, exact LP critical sharing tolerance `h_crit` (when `eps = 0` is feasible) and minimum feasible `eps`.
- `farkas_witness`: populated on `incompatible_conflict`, containing jointly normalized inequality `measurement_weights` and `equality_weights` (verifiable directly via `verify_farkas_conflict_witness`), `constraint_labels`, and exact single-LP `min_inflation_alpha` (`None` if conflicting half-widths are identically zero).

### 4. Rolling Two-Step Experiment Planning (`P2` / `Po`)

![Rolling Two-Step Planning](docs/assets/module4_twostep_planning.png)

When candidate mixtures have controllable proportions under shared-state geometry (`eps = 0`), `TwoStepProjectionPlanner` scores actions using single tie-band projection and two-step look-ahead (`P2` adaptive, `Po` open-loop, `Pw` checkpoint-weighted single-step, `P1` cost-normalized greedy). If all target queries are already certified by the revealed history, `selected_action_id` returns `None` (`selected_index = -1`). For `K <= 5` states, inner-loop linear programs are replaced by 2D monotone-chain convex-hull clipping (`use_2d_hull=True`); systems with `K > 5` fall back to direct HiGHS linear programming automatically.

```bash
persisterscope plan-pools \
  --input examples/data/mixture_pools_demo.json \
  --policy P2 \
  --budget 4
```

```python
import numpy as np
import persisterscope as ps

history = ps.MixturePoolObservation(
    pool_id="initial_screen",
    operator=np.array([[0.25, 0.25, 0.25, 0.25], [0.23, 0.22, 0.01, 0.01]]),
    y_obs=np.array([0.575, 0.242]),
    half_width=np.array([0.025, 0.020]),
)
candidates = [
    ps.CandidatePool("mix_A", np.array([0.55, 0.15, 0.20, 0.10]), half_width=0.024, noise_sd=0.012, cost=2),
    ps.CandidatePool("mix_B", np.array([0.15, 0.55, 0.20, 0.10]), half_width=0.024, noise_sd=0.012, cost=2),
    ps.CandidatePool("mix_C", np.array([0.30, 0.30, 0.20, 0.20]), half_width=0.035, noise_sd=0.018, cost=1),
]
queries = [ps.LinearQuery("r_0_minus_r_1", np.array([1.0, -1.0, 0.0, 0.0]))]

planner = ps.TwoStepProjectionPlanner(num_states=4, use_2d_hull=True)
decision = planner.select_next_experiment(history, candidates, queries, remaining_budget=4, policy="P2")
print("Selected:", decision.selected_action_id, "scores:", decision.candidate_scores.round(4))
```

### 5. Sparse Biopsy Well Selection (`S6`)

![Sparse Biopsy Well Selection](docs/assets/module5_biopsy_and_pool_audit.png)

When clinical specimens have fixed cell compositions and wells must be plated in one batch before reading outcomes, `BoundaryActiveSelector` updates its regularized inverse design matrix sequentially to concentrate budget on candidate drugs near the selectivity cutoff `threshold`. Note that `BoundaryActiveSelector` outputs pre-assay well indices and acquisition scores; after those wells are assayed, full-plate completion and prediction intervals are fitted with `ZeroDoseCountMIL` and `DonorPredictionIntervalCalibrator`.

```bash
persisterscope select-wells \
  --input examples/data/biopsy_candidates_demo.csv \
  --budget 4 \
  --threshold 0.16
```

```python
import numpy as np
import persisterscope as ps

selector = ps.BoundaryActiveSelector(threshold=0.16, ridge_lambda=0.12, exploration_beta=0.35)
batch = selector.select_batch(
    drug_embeddings=np.eye(6, 4),
    prior_means=np.array([0.165, 0.152, 0.020, 0.410, 0.158, -0.050]),
    prior_sds=np.array([0.09, 0.09, 0.05, 0.06, 0.10, 0.05]),
    budget=2,
    candidate_ids=["DrugA", "DrugB", "DrugC", "DrugD", "DrugE", "DrugF"],
)
print("Selected wells:", batch["selected_ids"])
```

### 6. Translational Guardrails and Longitudinal Plasticity Bounds

![Translational Guardrails](docs/assets/module6_translational_guardrails.png)

`persisterscope.translational` implements four standalone checks:
- `mccormick_combination_tolerance`: computes Bliss-independence bilinear bounds (`guaranteed_under_bliss_independence`) from single-agent intervals and the critical antagonism multiplier `exp(Gamma*)`.
- `unbound_media_fraction` and `audit_dose_windows`: converts plasma unbound fraction `fu_plasma` to serum-diluted culture media unbound fraction `fu_media` (default 10% FBS, `serum_fraction=0.10`), distinguishes `optimal_submaximal_dose` (`< c_max`) from `lowest_selective_dose`, and checks `c* * fu_media <= fu_plasma * cmax_plasma`.
- `BloodFirstGreyZoneCalibrator`: calibrates a symmetric margin around a peripheral-blood score threshold for bone-marrow reflex testing, with out-of-fold validation via `evaluate_leave_one_donor_out` (`direct_blood_concordance` returns `None` if 100% of calls are referred).
- `conditional_plasticity_lower_bound`: computes a simultaneous `(1 - alpha)` Clopper-Pearson lower bound `L_{1-alpha}(s; g_max)` on post-treatment cells exceeding selective survival `s` and division ceiling `g_max`.

```bash
persisterscope audit-pk \
  --drug Venetoclax \
  --doses 0.01,0.05,0.25,1.0,5.0 \
  --mal-mean 0.88,0.60,0.36,0.24,0.18 \
  --mal-se 0.03,0.03,0.03,0.02,0.02 \
  --healthy-mean 0.96,0.93,0.90,0.85,0.70 \
  --healthy-se 0.02,0.02,0.02,0.02,0.03 \
  --cmax-plasma 3.40 \
  --fu-plasma 0.01

persisterscope plasticity-bound \
  --baseline-counts 640,290,65,5 \
  --treated-counts 100,175,245,380 \
  --survival-floor 0.22 \
  --max-expansion 1.0
```

### 7. 32-Gene Four-Module Transcriptomic Distillation and Scoring

![Transcriptomic Transfer](docs/assets/module7_rna_molecular_transfer.png)

`TranscriptomicDistiller` fits 4-module ridge weights from paired dual-channel retentions after removing non-malignant bystander survival (`deconfound_two_compartment_retention` or `compute_mil_kl_malignant_targets`). `score_frozen_persisterscope` applies built-in weights derived on AML venetoclax screens across the 32-gene panel (requiring at least 3 matched usable genes in each multi-gene module by default, or all 32 genes when `require_complete_panel=True`).

> **Scope and identifiability note:** In the schematic above, the narrower green bar (`Total malignant retention`) and wider blue bar (`Substate contrast`) illustrate Theorem 1.3 (`audit_retained_mass_widths`): when two malignant substates have exact or high marker positivity relative to healthy bystanders (`b_1, b_2 >> b_3`), dual-channel counts tightly constrain total retained malignant mass while leaving intra-malignant substate contrasts wide (exact algebraic equality of total malignant mass holds when `b_1 = b_2 != b_3`). Consistent with this two-moment geometry, in the built-in AML venetoclax reference fit we empirically observe that 3-state MIL with exact KL retraction (`MIL_Plus_KL`) and gate-corrected 2-compartment subtraction (`Direct_2Comp`) yield nearly collinear 4-module RNA weights for total malignant persistence (cosine similarity `0.9999995`), whereas bulk RNA alone does not identify intra-malignant substate contrasts. For single-sample out-of-sample scoring (`n_samples = 1`), fit frozen per-gene means and standard deviations on a reference cohort with `fit_cohort_gene_standardizer` and pass `reference_gene_stats`.

```bash
persisterscope score-rna \
  --input examples/data/bulk_rna_32gene_demo.csv \
  --mode MIL_Plus_KL
```

## Directory Layout

```text
PersisterScope/
├── docs/
│   ├── assets/                     # Workflow and geometric schematics
│   ├── mathematical_formulation.md # Model equations, theorems and assumptions
│   ├── data_formats.md             # CSV and JSON input specifications
│   └── cli_reference.md            # CLI subcommand options
├── examples/
│   ├── data/                       # Synthetic CSV and JSON example inputs
│   ├── 01_count_model_and_kl_retraction.py
│   ├── 02_polyhedral_certification_and_farkas.py
│   ├── 03_two_step_experiment_planning.py
│   ├── 04_sparse_biopsy_well_selection.py
│   └── 05_translational_guardrails_and_rna_score.py
├── persisterscope/
│   ├── counts.py                   # NB + BB count model, analytical gradients and PI calibration
│   ├── retraction.py               # Unbounded and box-constrained constant-moment KL solvers
│   ├── certification.py            # Target-invariant HiGHS LP bounds and Farkas witnesses
│   ├── planning.py                 # 1D tie-band projection, 2D hull look-ahead and S6 selector
│   ├── translational.py            # Combination envelopes, unbound PK, LODO triage and plasticity
│   ├── transcriptomics.py          # 32-gene 4-module standardization and ridge distillation
│   └── cli.py                      # Command-line entry point
└── tests/                          # Unit and regression tests (pytest and unittest compatible)
```

## Running Tests

```bash
pytest -v
# or using standard-library unittest without pytest:
python -m unittest discover -s tests -v
```

## License

Released under the [Apache License 2.0](./LICENSE).
