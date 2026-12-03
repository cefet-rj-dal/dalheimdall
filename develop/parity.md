# Parity Verification for the `heimdall` → `dalheimdall` Port

*Profile R (reimplementation). Derives from the backbone
`../../pydaltoolbox/develop/parity.md`; uniformization standard across the five Python ports:
`../../pydaltoolbox/develop/parity-uniformizacao.md`. Artifacts in `develop/parity/` — see its
`README.md`.*

> **Purpose.** How we verify that `dalheimdall` (the Python port) reproduces `heimdall` (the
> original R package), specialized to **concept-drift detection** over data streams. It shares
> the general methodology of the backbone (central hazard, taxonomy of disagreement, bug
> localization, threats to validity); this document adapts the invariants to streaming drift
> detectors and records the `heimdall`-specific case studies.

---

## 1. The shared protocol (condensed)

1. **Freeze** the input stream once; export to CSV; both sides read the same bytes/order.
2. **Choose** the coarsest decision-level invariant per detector family.
3. **Compare** decisions, not representations.
4. **Classify** each disagreement: exact / benign-stochastic / benign-numeric / weak-default /
   structural / real defect.
5. **Evidence** every "benign" verdict.
6. **Localize** defects by bisecting to the smallest primitive.
7. **Fix** defects on **both** sides (ask before editing the reference).
8. **Lock** the outcome with a guard and keep the runnable `<family>.R` generator next to its
   frozen input and committed JSON reference.

**Central hazard.** A drift detector is a *stateful stream automaton*: its output at step *i*
depends on the whole prefix. Two runs are comparable only on the **same stream in the same
order** — so we freeze the stream to CSV and feed byte-identical input to both sides.

---

## 2. Invariants per detector family

Most `heimdall` detectors are **deterministic** given the stream, so the strongest invariant
applies: the per-step statistic matches **value-wise** and the per-step drift decision matches
**exactly**.

| Family (R → Py) | Invariant compared |
|---|---|
| Error-based (`dfr_ddm`/`dfr_eddm`/`dfr_hddm`/`dfr_ecdd`/`dfr_cusum`) | the per-step numeric drifter output (`max\|Δ\| ≤ 1e-9`) **and** the per-step drift boolean (exact), plus first-drift index and sticky `drifted` |
| Univariate window (`dfr_adwin`/`dfr_page_hinkley`/`dfr_kswin`/`dfr_lbdd`/`dfr_mcdd`/`dfr_padd`) | the per-step statistic (tol/exact per backend) and the drift decision; KSWIN/IKS also vs `scipy.stats.ks_2samp` as an extra invariant |
| Sketch / online (`IKS`, `onlinebcp`, `greedyks`, `qts`) | the statistic (exact vs `scipy` where applicable) and the detection indices |
| Multivariate (`dfr_dde`, divergence-based) | the per-step divergence and the drift decision |
| Studentized / adaptive (`dfr_studd`, `dfr_aedd`) | the per-step statistic and the drift decision |
| Workflow / adaptation (`DriftWorkflow`, `AdpRetrain`, `AdpRecurrent`) | the adaptation events (retrain/recur indices) over a frozen stream |

> **Structural note (fit vs update_state).** On both sides `fit()` retains only the per-step
> **numeric** drifter output (R `.fit_vector_stream` collects `last_drifter_output`; Python
> `drifter_output` is the same single column). The per-step **drift boolean** is returned by
> `update_state()` and is *not* stored in `drifter_output`; the sticky verdict is `drifted`.
> The generators reconstruct the drift vector by driving `update_state()` so the reference
> carries both. (This corrected a docstring that claimed a `drift` column — see §4.1.)

---

## 3. Reference side

References are generated against the R `heimdall` checkout
(`pkgload::load_all("c:/Git/dal/heimdall")`, R 4.5.0). **Reference is not ground truth**: where
the R behavior is itself wrong, fix it on the R side with Eduardo's OK — parity means
*agreement after both are correct*.

Until this pass, `dalheimdall` had **no R-parity harness** at all: the single
`tests/test_quality_detectors.py` mixed docstring/contract hygiene with *mathematical* parity
against `scipy`/brute force (IKS vs `ks_2samp`, `ks_sf` vs `kstwo`, …). That math-parity is kept
as a valuable **extra** invariant, but it is not R↔Python parity. This document starts the
committed R-parity ritual, mirroring pytspredit/pyharbinger.

---

## 4. Case studies

### 4.1 `drifter_output` has no `drift` column — a docstring overclaim (Python side)
Writing the error-based reference exercised the port and showed that `drifter_output` carries
only the numeric statistic (e.g. `miss_prob`), **not** the `drift` column five error-based
docstrings advertised. R behaves the same (its `fit` keeps only `last_drifter_output`), so the
*behavior* is parity-faithful and the *docstring* was wrong. Fixed the five docstrings
(`DfrDdm/DfrEddm/DfrHddm/DfrEcdd/DfrCusum`) to describe the real contract (numeric column only;
drift flag via `update_state()`; sticky `drifted`). *The act of writing a parity reference
flushed out a latent documentation defect* — the backbone's lesson in miniature.

---

## 5. The R↔Python parity matrix

Verdict legend (shared across the DAL ports — see the uniformization standard): **exact**
(≤~1e-9, deterministic) · **near-exact** · **backend** · **stochastic** · **quality** ·
**value-wise** · **✨** (new interface) · **🐞** (fixed on both sides).

As of this pass, one family is committed as an R-free guard with a runnable `<family>.R`
generator and a frozen CSV stream; the rest are the rollout (M-series, mirroring pytspredit M3).

| Family | Invariant | Verdict | Evidence | Guard / generator |
|---|---|---|---|---|
| Error-based: `dfr_ddm`→`DfrDdm`, `dfr_eddm`→`DfrEddm`, `dfr_hddm`→`DfrHddm` | per-step numeric output + drift decision | **exact** 🐞 | `max\|Δ\|` ≤1e-9 on the statistic; drift vectors identical; first drift ddm@84 / eddm@112 / hddm@88 on the frozen stream; docstring fix §4.1 | `error_based.R` → `test_quality_error_based.py` |
| Error-based: `dfr_ecdd`→`DfrEcdd`, `dfr_cusum`→`DfrCusum` | per-step numeric output + drift decision | **(rollout)** | single numeric column confirmed (`Z`, `g`); add to `error_based.R` | — |
| Univariate window (ADWIN/PageHinkley/KSWIN/LBDD/MCDD/PADD) | statistic + drift decision | **(rollout)** | KSWIN/IKS extra invariant vs `scipy.ks_2samp` already in `test_quality_detectors.py` | — |
| Sketch / online (IKS/onlinebcp/greedyks/qts) | statistic + indices | **(rollout)** | IKS==`ks_2samp`, `ks_sf`==`kstwo` already locked | — |
| Multivariate (`dfr_dde`), Studentized (`dfr_studd`/`dfr_aedd`) | divergence/statistic + decision | **(rollout)** | — | — |
| Adaptation (`DriftWorkflow`/`AdpRetrain`/`AdpRecurrent`) | adaptation event indices | **(rollout)** | — | — |

---

## 6. Open items (parity maturity rollout)

- **M-E1 (done):** error-based DDM/EDDM/HDDM committed as an R-free guard; frozen stream +
  `error_based.R` generator + `error_based_ref.json`; five docstrings fixed.
- **M-E2:** extend `error_based.R` to ECDD + CUSUM.
- **M-E3:** univariate window family (ADWIN/PageHinkley/KSWIN/LBDD/MCDD/PADD) with frozen
  numeric stream(s); keep the `scipy` extra invariants.
- **M-E4:** sketch/online, multivariate, studentized, and adaptation families.
- **M-E5:** split `test_quality_detectors.py` into `test_quality_contract.py` (docstring/contract
  hygiene) and the per-family R-parity guards; build the authoritative matrix + `mapeamento.md`.
