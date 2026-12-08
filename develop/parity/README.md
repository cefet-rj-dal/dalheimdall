# R ↔ Python parity — `heimdall` → `dalheimdall`

Reproducible artifacts that verify, family by family, that `dalheimdall` reproduces the R
package `heimdall` (concept-drift detection over streams). Methodology and the verdict matrix:
`../parity.md`. Canonical cross-port parity authority:
`../../../pydaltoolbox/develop/parity.md` (§11).

**Profile:** R — *reimplementation* (R and Python are independent implementations; most
detectors are deterministic given the stream, so the per-step statistic is compared ≤1e-9 and
the per-step drift decision exactly).

## How it works

A drift detector is a stateful stream automaton, so comparison is only valid on the **same
stream in the same order**. Each family has an R generator `<family>.R` that `pkgload::load_all`s
the R `heimdall` checkout, reads the frozen stream CSV, drives each detector one observation at a
time through `update_state()` — capturing **both** the per-step numeric output and the per-step
drift boolean (which `fit()` does not retain) — and writes a committed JSON reference
`<family>_ref.json`. The Python guard `tests/test_quality_<family>.py` loads that JSON and
compares. The guards are **R-free at test time**; R is needed only to *regenerate* a reference.

> The guard imports `dalheimdall`, so the package must be importable (editable install, or run
> pytest with `PYTHONPATH=src`).

## Families

| Family | Generator | Reference | Guard | Status |
|---|---|---|---|---|
| Error-based (DDM/EDDM/HDDM/ECDD/CUSUM) | `error_based.R` | `error_based_ref.json` | `test_quality_error_based.py` | committed (exact) |
| Univariate deterministic (ADWIN/PageHinkley) | `univariate.R` | `univariate_ref.json` | `test_quality_univariate.py` | committed (exact) |
| Univariate LBDD (Levene) / MCDD (Shapiro) | `backend.R` | `backend_ref.json` | `test_quality_backend.py` | committed (lbdd exact, mcdd backend) |
| Univariate KSWIN (random sample) | `extended_detectors.R` | `extended_detectors_ref.json` | `test_quality_extended_detectors.py` | committed (stochastic agreeing-regime) |
| Multivariate KL-distance (kldist) | `multivariate.R` | `multivariate_ref.json` | `test_quality_multivariate.py` | committed (exact) |
| Sketch IKS (incremental KS) | `sketch.R` | `sketch_ref.json` | `test_quality_sketch.py` | committed (exact, seeded) |
| Statistical onlinebcp (Bayesian CP) | `statistical.R` | `statistical_ref.json` | `test_quality_statistical.py` | committed (exact) |
| Structural DDE feature-drift (js) | `structural.R` | `structural_ref.json` | `test_quality_structural.py` | committed (exact) |
| Extended (fastlr/greedyks/qts/psi/cosine/kswin) | `extended_detectors.R` | `extended_detectors_ref.json` | `test_quality_extended_detectors.py` | committed (5 exact, kswin stochastic) |
| Ensemble / PROTON / StreamDetection | `ensemble_proton.R` | `ensemble_proton_ref.json` | `test_quality_ensemble_proton.py` | committed (exact) |

Frozen inputs:
- `error_stream.csv` — 160-point 0/1 error stream, low-error (p≈0.10) for 80 steps then an
  abrupt increase (p≈0.70), seeded once and committed.
- `univariate_stream.csv` — 160-point numeric stream, N(0,1) for 80 steps then N(4,1), seeded.
- `multivariate_stream.csv` — 120-row, 2-feature stream; both features shift at row 60, seeded.
- `proton_stream.csv` — 120-row, 3D embedding + 2 class probability stream; OOD shift at row 100.

## Regenerate the reference

```sh
/c/R/R-4.5.0/bin/Rscript.exe develop/parity/error_based.R   # writes error_based_ref.json
```
