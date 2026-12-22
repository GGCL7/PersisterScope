# Command-Line Interface Reference

Installing the package registers the `persisterscope` entry point with eight subcommands. All JSON outputs strictly follow RFC 8259 (`null` in place of non-finite floats).

```bash
persisterscope --help
```

## 1. `persisterscope fit-counts`

Calibrates untreated DMSO vehicle controls and fits the zero-dose-anchored dual-channel count model from a CSV well table. Exits with code `2` if L-BFGS-B does not converge unless `--allow-nonconverged` is passed.

```bash
persisterscope fit-counts \
  --input examples/data/plate_counts_demo.csv \
  --latent-dim 8
```

Options: `--input` (required), `--latent-dim` (default `8`), `--allow-nonconverged`, `--output`.

## 2. `persisterscope retract-kl`

Projects a prior log-shift vector `--delta` onto the constant-moment set `A_p r* = A_p r_base` (negative first entries such as `--delta -0.60,0.60,0.00` are supported directly).

```bash
persisterscope retract-kl \
  --r-base 0.45,0.55,0.90 \
  --delta -0.60,0.60,0.00 \
  --pi 0.35,0.35,0.30 \
  --b-gate 0.92,0.88,0.04
```

## 3. `persisterscope certify`

Computes target-invariant primal-dual linear-programming bounds `[L_q, U_q]`, critical flip radius `h_crit` and Phase-I Farkas infeasibility witnesses (`min_inflation_alpha`) under `C_M`, `C_MS`, `C_MP` or `C_MSP`.

```bash
persisterscope certify \
  --input examples/data/mixture_pools_demo.json \
  --assumption-set C_MS \
  --target-pool 0 \
  --sharing-eps 0.055

# With explicit prior box bounds under C_MSP:
persisterscope certify \
  --input examples/data/mixture_pools_demo.json \
  --assumption-set C_MSP \
  --target-pool 0 \
  --sharing-eps 0.055 \
  --prior-lower 0.05,0.05,0.05,0.05 \
  --prior-upper 1.25,1.25,1.25,1.25
```

Options: `--input` (required), `--assumption-set` (`C_M`, `C_MS`, `C_MP`, `C_MSP`), `--target-pool` (pool index such as `0`, or `weighted_mean`), `--sharing-eps` (default `0.055`), `--prior-lower`, `--prior-upper`, `--output`.

## 4. `persisterscope plan-pools`

Scores candidate follow-up cell mixtures under shared-state geometry (`eps = 0`) using two-step adaptive (`P2`), two-step open-loop (`Po`), weighted single-step (`Pw`) or greedy unit-cost (`P1`) tie-band projection. Returns `"selected_action_id": null` when all target queries are already certified.

```bash
persisterscope plan-pools \
  --input examples/data/mixture_pools_demo.json \
  --policy P2 \
  --budget 4
```

## 5. `persisterscope select-wells`

Selects a fixed-budget batch of unassayed drug wells on a primary biopsy plate before reading outcomes (`S6` sequential Sherman-Morrison updates).

```bash
persisterscope select-wells \
  --input examples/data/biopsy_candidates_demo.csv \
  --budget 4 \
  --threshold 0.16
```

## 6. `persisterscope audit-pk`

Audits a multi-concentration series for Bonferroni-adjusted selective dose windows (`optimal_submaximal_dose` vs `lowest_selective_dose`) and compares free-drug concentration in serum-diluted culture media against peak unbound human plasma exposure.

```bash
persisterscope audit-pk \
  --drug Venetoclax \
  --doses 0.01,0.05,0.25,1.0,5.0 \
  --mal-mean 0.88,0.62,0.38,0.24,0.18 \
  --mal-se 0.03,0.03,0.03,0.02,0.02 \
  --healthy-mean 0.96,0.93,0.89,0.84,0.71 \
  --healthy-se 0.02,0.02,0.02,0.02,0.03 \
  --cmax-plasma 3.40 \
  --fu-plasma 0.01 \
  --serum-fraction 0.10
```

## 7. `persisterscope plasticity-bound`

Computes the simultaneous `(1 - alpha)` Clopper-Pearson lower bound `L_{1-alpha}(s; g_max)` on cellular state transitions from pre- and post-treatment state cell counts.

```bash
persisterscope plasticity-bound \
  --baseline-counts 620,310,65,5 \
  --treated-counts 110,180,240,370 \
  --survival-floor 0.22 \
  --max-expansion 1.0 \
  --alpha 0.05
```

## 8. `persisterscope score-rna`

Computes 4-module cohort persistence scores across the 32-gene panel (`N >= 2` samples; built-in `MIL_Plus_KL` and `Direct_2Comp` weights correspond to AML venetoclax total malignant persistence).

```bash
persisterscope score-rna \
  --input examples/data/bulk_rna_32gene_demo.csv \
  --mode MIL_Plus_KL \
  --min-genes-per-module 3
```

Options: `--input` (required), `--mode` (`MIL_Plus_KL` or `Direct_2Comp`), `--min-genes-per-module` (default `3`), `--require-complete-panel`, `--output`.
