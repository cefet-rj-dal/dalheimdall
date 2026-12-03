# R ↔ Python parity — `heimdall` → `dalheimdall`

Reproducible artifacts that verify, family by family, that `dalheimdall` reproduces the R
package `heimdall` (concept-drift detection over streams). Methodology and the verdict matrix:
`../parity.md`. Cross-port uniformization standard:
`../../../pydaltoolbox/develop/parity-uniformizacao.md`.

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
| Error-based (DDM/EDDM/HDDM) | `error_based.R` | `error_based_ref.json` | `test_quality_error_based.py` | committed |
| Error-based (ECDD/CUSUM) | `error_based.R` (extend) | — | — | rollout (M-E2) |
| Univariate window, sketch, multivariate, adaptation | — | — | — | rollout (M-E3/E4) |

Frozen input: `error_stream.csv` — a 160-point 0/1 error stream, stationary low-error (p≈0.10)
for 80 steps then an abrupt increase (p≈0.70), seeded once and committed.

## Regenerate the reference

```sh
/c/R/R-4.5.0/bin/Rscript.exe develop/parity/error_based.R   # writes error_based_ref.json
```
