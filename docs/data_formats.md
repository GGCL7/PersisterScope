# Data Formats and Input Schemas

PersisterScope reads standard CSV tables and JSON files. Synthetic files matching each format below are located in [`examples/data/`](../examples/data/).

## 1. Dual-Channel Well Count Table (`CSV`)

Used by `persisterscope fit-counts`, `fit_plate_counts_table`, `VehicleBaselineCalibrator` and `ZeroDoseCountMIL` (example: [`examples/data/plate_counts_demo.csv`](../examples/data/plate_counts_demo.csv)).

| Column | Type | Description |
| :--- | :--- | :--- |
| `specimen_id` | `str` | Specimen or plate identifier (at least `2K - 1` spanning baseline compositions recommended for local vehicle-gate identifiability) |
| `donor_id` | `str` | Optional donor/patient identifier for grouped prediction-interval calibration |
| `drug_id` | `str` | Compound identifier (`DMSO` for untreated control wells, which must have `concentration_um == 0.0`) |
| `concentration_um` | `float` | Finite non-negative drug concentration in uM (`0.0` for untreated control wells) |
| `n_all` | `int` | Non-negative integer total viable cell count in the well (`n_all >= 0`) |
| `n_gate` | `int` | Integer surface-marker-positive cell count (`0 <= n_gate <= n_all`; fractional or out-of-range values raise `ValueError`) |
| `area_offset` | `float` | Optional imaged-area or pooled-well exposure multiplier (`> 0`, defaults to `1.0`; scales expected yield `area_offset * lambda_0` when multiple wells are summed into one row) |
| `pi_1 .. pi_K` | `float` | Pre-treatment baseline subpopulation proportions (consistent across rows of the same `specimen_id` and normalized to sum to `1.0`) |

## 2. Certification and Pool Planning Specification (`JSON`)

Used by `persisterscope certify` and `persisterscope plan-pools` (example: [`examples/data/mixture_pools_demo.json`](../examples/data/mixture_pools_demo.json)).

```json
{
  "num_states": 4,
  "r_max": 1.5,
  "prior_bounds": {
    "lower": [0.0, 0.0, 0.0, 0.0],
    "upper": [1.5, 1.5, 1.5, 1.5]
  },
  "pools": [
    {
      "pool_id": "pool_initial",
      "operator": [
        [0.25, 0.25, 0.25, 0.25],
        [0.25, 0.25, 0.00, 0.00]
      ],
      "y_obs": [0.50, 0.25],
      "half_width": [0.02, 0.02],
      "noise_sd": [0.01, 0.01]
    }
  ],
  "queries": [
    {
      "name": "r_state0_minus_r_state1",
      "contrast": [1.0, -1.0, 0.0, 0.0],
      "offset": 0.0,
      "margin": 0.0,
      "weight": 1.0
    }
  ],
  "candidates": [
    {
      "action_id": "enriched_mix_A",
      "weight_vector": [0.55, 0.15, 0.20, 0.10],
      "half_width": 0.03,
      "noise_sd": 0.015,
      "cost": 2
    }
  ]
}
```

Field definitions:
- `pools`: Observed mixtures or specimens. Each row of `operator` is a weight vector `a_i` of length `num_states`, paired with scalar observation `y_obs`, calibrated noise half-width `half_width`, and optional `noise_sd` (defaults to `0.5 * half_width` during `plan-pools` predictive Gaussian updates).
- `prior_bounds`: Optional prior box bounds `{"lower": [...], "upper": [...]}` of length `num_states` (or `P * num_states`), required when `--assumption-set` is `C_MP` or `C_MSP` unless supplied on the command line via `--prior-lower` and `--prior-upper`.
- `queries`: Linear contrasts `c_q^T r - offset` with indifference margin `margin >= 0` and priority weight `weight > 0`.
- `candidates`: Selectable follow-up measurement actions (required by `plan-pools`, optional for `certify`), each specifying `weight_vector`, pre-assay `half_width`, predictive `noise_sd` and integer budget `cost`.

## 3. Fixed-Composition Biopsy Candidate Wells (`CSV`)

Used by `persisterscope select-wells` and `BoundaryActiveSelector` (example: [`examples/data/biopsy_candidates_demo.csv`](../examples/data/biopsy_candidates_demo.csv)).

| Column | Type | Description |
| :--- | :--- | :--- |
| `well_id` | `str` | Candidate drug/concentration well identifier |
| `prior_mean` | `float` | Prior selectivity score `mu_j` |
| `prior_sd` | `float` | Prior score standard deviation `sigma_j` |
| `feat_0 .. feat_{D-1}` | `float` | Low-rank drug embedding coordinates `v_j` |

## 4. Bulk RNA Expression Matrix (`CSV`)

Used by `persisterscope score-rna` and `TranscriptomicDistiller` (example: [`examples/data/bulk_rna_32gene_demo.csv`](../examples/data/bulk_rna_32gene_demo.csv)).

- Orientation: Either genes-by-samples (first column = HGNC symbols, remaining columns = sample IDs) or samples-by-genes (first column = sample IDs, remaining columns = HGNC symbols); `score-rna` detects orientation automatically.
- Units & standardization: Log-transformed normalized expression (e.g., `log2(TPM + 1)`), with at least `N >= 2` samples in cohort mode so per-gene z-scores are well defined (for `N = 1` single-specimen out-of-sample scoring in Python, fit `reference_gene_stats` on a reference cohort via `fit_cohort_gene_standardizer`).
- Coverage requirement: By default, each multi-gene module must match at least 3 non-constant genes (`--min-genes-per-module 3`), or all 32 genes when `--require-complete-panel` is set.
- Panel genes (32 total across 4 modules):
  - Module 1 (`Monocytic_CD36_Persister`, 12 genes): `CD36`, `LYZ`, `S100A8`, `S100A9`, `CD14`, `VCAN`, `FCN1`, `ITGAM`, `MAFB`, `CEBPB`, `CCR2`, `CSF1R`
  - Module 2 (`Escape_Ratio_Resistance`, 7 genes): `MCL1`, `BCL2A1`, `BCL2L1`, `BIRC3`, `XIAP`, `PMAIP1`, `BBC3`
  - Module 3 (`OXPHOS_Mito_Priming`, 12 genes): `NDUFA4`, `NDUFB2`, `COX4I1`, `COX5B`, `COX6C`, `UQCRB`, `ATP5F1A`, `ATP5MC2`, `VDAC1`, `SOD2`, `CPT1A`, `PDK4`
  - Module 4 (`BCL2_Direct_Target`, 1 gene): `BCL2`
  - Common aliases (`COXFA4`, `PUMA`, `NOXA`, `CD11B`, `BCL-XL`, `ATP5G2`, `ATP5A1`) are normalized automatically.
