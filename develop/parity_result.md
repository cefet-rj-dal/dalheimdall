# Parity Execution Results — `dalheimdall`

*Profile R (reimplementation). Normative 3-layer standard: [`parity.md`](parity.md) (identical across all 5 Python ports). Artifacts in `develop/parity/` — see its `README.md`.*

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
a single `tests/test_quality_detectors.py` mixed docstring/contract hygiene with *mathematical*
parity against `scipy`/brute force (IKS vs `ks_2samp`, `ks_sf` vs `kstwo`, …). That file is now
split (M-E5) into `test_quality_contract.py` (hygiene + fit/reset contract) and
`test_quality_math.py` (the scipy/brute-force invariants, kept as a valuable **extra** invariant
that is *not* R↔Python parity). This document started the committed R-parity ritual, mirroring
pytspredit/pyharbinger.

---

## 4. Case studies

### 4.1 `drifter_output` has no `drift` column — a docstring overclaim (Python side)
Writing the error-based reference exercised the port and showed that `drifter_output` carries
only the numeric statistic (e.g. `miss_prob`), **not** the `drift` column five error-based
docstrings advertised. R behaves the same (its `fit` keeps only `last_drifter_output`), so the
*behavior* is parity-faithful and the *docstring* was wrong. Fixed the five docstrings
(`dfr_ddm/dfr_eddm/dfr_hddm/dfr_ecdd/dfr_cusum`) to describe the real contract (numeric column only;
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
| Error-based: `dfr_ddm`→`dfr_ddm`, `dfr_eddm`→`dfr_eddm`, `dfr_hddm`→`dfr_hddm` | per-step numeric output + drift decision | **exact** 🐞 | `max\|Δ\|` ≤1e-9 on the statistic; drift vectors identical; first drift ddm@84 / eddm@112 / hddm@88 on the frozen stream; docstring fix §4.1 | `error_based.R` → `test_quality_error_based.py` |
| Error-based: `dfr_ecdd`→`dfr_ecdd`, `dfr_cusum`→`dfr_cusum` | per-step numeric output + drift decision | **exact** | `Z`/`g` ≤1e-9; ecdd drift @83, cusum no drift on the frozen stream | `error_based.R` → `test_quality_error_based.py` |
| Univariate window: `dfr_adwin`→`dfr_adwin`, `dfr_page_hinkley`→`dfr_page_hinkley` | per-step statistic + drift decision | **exact** | `width`/`ph_statistic` ≤1e-9; drift adwin @127, page_hinkley @89 | `univariate.R` → `test_quality_univariate.py` |
| Univariate: `dfr_lbdd`→`dfr_lbdd` (Levene p) | per-step `levene_p` + drift decision | **exact** | `levene_p` ≤1e-9 (~1.3e-15); drift @85 — R Levene == scipy Levene | `backend.R` → `test_quality_backend.py` |
| Univariate: `dfr_mcdd`→`dfr_mcdd` (Shapiro p) | Shapiro p-values + drift outcome | **backend** | `old/new_shapiro_p` agree ≤1e-9 on the overlap; `comparison_p` diverges (~2.4e-3) and the output-start step differs, flipping the exact drift index (py @91 / R @88) — both still detect drift | `backend.R` → `test_quality_backend.py` |
| Univariate: `dfr_kswin`→`dfr_kswin` | statistic + drift decision | **stochastic (deferred)** | draws a random window sample; R `sample` ≠ numpy RNG, so not reproducible cross-language even under a shared seed — needs an agreeing-regime/distributional check | — |
| `dfr_padd`→`dfr_padd` | statistic + drift decision | **stochastic/heavy (deferred)** | neural detector (random init + sampling, `chunk_size=200`); belongs with the torch-backed detectors | — |
| Multivariate: `dfr_kldist`→`dfr_kldist` | per-step divergence + drift decision | **exact** | histogram KL `divergence` ≤1e-9; drift @31 on the frozen 2-feature stream | `multivariate.R` → `test_quality_multivariate.py` |
| Sketch: `dfr_iks`→`dfr_iks` (incremental KS) | per-step `D` statistic + drift decision | **exact (seeded)** | seeded LCG tie-break → with `seed=42` both sides, `max\|ΔD\|`=0.0 and drift identical (first @91); also `IKS`==`scipy.ks_2samp` in `test_quality_math.py` | `sketch.R` → `test_quality_sketch.py` |
| Statistical: `dfr_onlinebcp`→`dfr_onlinebcp` (Bayesian online CP) | per-step `max_prob`+`location` + drift decision | **exact** | both columns ≤1e-9; drift @81 on the frozen numeric stream | `statistical.R` → `test_quality_statistical.py` |
| Structural: `dfr_dde`→`dfr_dde` (JS feature-drift) | per-step `drifting` count + drift decision | **exact** | `drifting` ≤1e-9; drift @74 on the frozen 2-feature stream (`test="js"`, `seed=42`) | `structural.R` → `test_quality_structural.py` |
| Sketch / online (IKS/onlinebcp/greedyks/qts) | statistic + indices | **(rollout)** | IKS==`ks_2samp`, `ks_sf`==`kstwo` already locked | — |
| Multivariate (`dfr_dde`), Studentized (`dfr_studd`/`dfr_aedd`) | divergence/statistic + decision | **(rollout)** | — | — |
| Adaptation (`DriftWorkflow`/`AdpRetrain`/`AdpRecurrent`) | adaptation event indices | **(rollout)** | — | — |

---

## 6. Open items (parity maturity rollout)

- **M-E1 (done):** error-based DDM/EDDM/HDDM committed as an R-free guard; frozen stream +
  `error_based.R` + `error_based_ref.json`; five docstrings fixed.
- **M-E2 (done):** `error_based.R` extended to ECDD + CUSUM (both exact).
- **M-E3 (partial):** univariate deterministic ADWIN + PageHinkley committed (exact,
  `univariate.R` + `univariate_ref.json`). Remaining: LBDD/MCDD (backend — Levene/Shapiro p from
  R vs scipy; compare the decision), KSWIN/PADD (stochastic — random window sample; seed/agreeing
  regime). Keep the `scipy` extra invariants from `test_quality_math.py`.
- **M-E4 (partial):** multivariate `dfr_kldist`→`dfr_kldist`, sketch `dfr_iks`→`dfr_iks`, and
  statistical `dfr_onlinebcp`→`dfr_onlinebcp`, and structural `dfr_dde`→`dfr_dde` committed (all
  exact; IKS exact-under-seed). Remaining: sketch/online (greedyks/qts — ✨ native, some already
  vs scipy), `dfr_aedd` (autoencoder — heavy/stochastic), `dfr_llr2` (n_baseline=4096), statistical
  (`dfr_psi`/`dfr_cosine`/`dfr_eikmeans`/`dfr_mmqt` — large default windows / training batches),
  studentized (`dfr_studd` — teacher/student), adaptation. Univariate `dfr_lbdd`→`dfr_lbdd`
  committed **exact** and `dfr_mcdd`→`dfr_mcdd` committed **backend** (`backend.R`); KSWIN/PADD
  deferred as stochastic (cross-language RNG / neural).
- **M-E5 (done):** `test_quality_detectors.py` split into `test_quality_contract.py` (hygiene +
  fit/reset contract) and `test_quality_math.py` (scipy/brute-force invariants); the per-family
  R-parity guards are the `test_quality_<family>.py` files above. Remaining: a `parity.md`
  for dalheimdall once the rollout families land.

---

## 7. Design & API Parity — `heimdall` ↔ `dalheimdall` Mapping


Correspondência entre a API pública do pacote R **heimdall** (`1.5.0`) e o port Python
**dalheimdall**. Convenções: construtores S3 em `snake_case` viram **PascalCase** no Python;
genéricos S3 (`fit`/`update_state`/`reset_state`/`evaluate`/`transform`/`predict`) viram
**métodos de instância**; `data.frame` → `pandas.DataFrame`; funções puras permanecem em
`snake_case`.

**Legenda:** ✅ portado · 🚧 em andamento · ⬜ pendente

### Núcleo / Hierarquia e Genéricos
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `ac_drifter.R` | `drifter`, `fit`, `update_state`, `reset_state`, `drifter_input` | `Drifter`, `.fit()`, `.update_state()`, `.reset_state()`, `.drifter_input()` | ✅ |
| `ac_drifter.R` | `dummy`, `dfr_inactive`, `dfr_passive` | `Dummy`, `DfrInactive`, `DfrPassive` | ✅ |
| `ac_drifter.R` | `error_based`, `dist_based`, `mv_dist_based` | `ErrorBased`, `DistBased`, `MvDistBased` | ✅ |
| `ac_drifter.R` | `dfr_multi_criteria` | `DfrCrisp` | ✅ |
| `ac_drift_workflow.R` | `drift_workflow`, `drift_step` | `DriftWorkflow`, `drift_step` | ✅ |
| `stream_detection.R` | `stream_detection`, `fit.stream_detection` | `StreamDetection`, `.fit()` | ✅ |
| `stream_prediction.R` | `stream_prediction`, `fit.stream_prediction` | `StreamPrediction`, `.fit()` | ✅ |
| `data.R` | `st_drift_examples` | `datasets.st_drift_examples()` | ✅ |

### Métricas, Normalização, Pré-processamento e Memória
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `ac_metrics.R` | `metric`, `mt_accuracy`, `mt_precision`, `mt_recall`, `mt_fscore`, `mt_rocauc` | `Metric`, `MtAccuracy`, `MtPrecision`, `MtRecall`, `MtFscore`, `MtRocauc` | ✅ |
| `metrics.R` | `cm_metrics`, `f1_aggregate` | `cm_metrics`, `f1_aggregate` | ✅ |
| `ac_norm.R` | `nrm_base`, `nrm_memory` | `NrmBase`, `NrmMemory` | ✅ |
| `trans_one_hot.R` | `one_hot` | `OneHot` | ✅ |
| `trans_pipeline.R` | `trans_pipeline` | `TransPipeline` | ✅ |
| `ac_memory_manager.R` | `memory_manager`, `memory_basic`, `memory_balance` | `MemoryManager`, `MemoryBasic`, `.memory_balance()` | ✅ |
| `memory_oversampling.R` | `memory_oversampling` | `MemoryOversampling` | ✅ |
| `memory_undersampling.R` | `memory_undersampling` | `MemoryUndersampling` | ✅ |

### Detectores Clássicos — Error-based (Real Drift)
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_ddm.R` | `dfr_ddm` | `DfrDdm` | ✅ |
| `dfr_eddm.R` | `dfr_eddm` | `DfrEddm` | ✅ |
| `dfr_hddm.R` | `dfr_hddm` | `DfrHddm` | ✅ |
| `dfr_ecdd.R` | `dfr_ecdd` | `DfrEcdd` | ✅ |
| `dfr_cusum.R` | `dfr_cusum` | `DfrCusum` | ✅ |

### Detectores Clássicos — Distribution-based Univariados
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_adwin.R` | `dfr_adwin` | `DfrAdwin` | ✅ |
| `dfr_page_hinkley.R` | `dfr_page_hinkley` | `DfrPageHinkley` | ✅ |
| `dfr_kswin.R` | `dfr_kswin` | `DfrKswin` | ✅ |
| `dfr_lbdd.R` | `dfr_lbdd` | `DfrLbdd` | ✅ |
| `dfr_mcdd.R` | `dfr_mcdd` | `DfrMcdd` | ✅ |

### Detectores Clássicos — Multivariados
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_kldist.R` | `dfr_kldist` | `DfrKldist` | ✅ |
| `dfr_aedd.R` | `dfr_aedd` | `DfrAedd` | ✅ |

### Modelos Adaptativos (`adp_retrain` e `adp_recurrent`)
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `ac_stealthy.R` | `adp_retrain` | `AdpRetrain` | ✅ |
| `ac_remind.R` | `adp_recurrent`, `adapt_static`, `adapt_retrain`, `adapt_reset`, `adapt_incremental`, `recurrent_ensemble`, `recurrent_incremental` | `AdpRecurrent`, `adapt_static`, `adapt_retrain`, `adapt_reset`, `adapt_incremental`, `recurrent_ensemble`, `recurrent_incremental` | ✅ |
| `ac_manager.R` | `concept_pool`, `concept_pool_inactive`, `add_concept`, `check_concept`, `update_concept`, `init_history` | `ConceptPool`, `ConceptPoolInactive` | ✅ |
| `ac_reference.R` | `new_concept`, `project` | `Concept` | ✅ |
| `ac_selector.R` | `selector`, `select_model`, `slct_inactive`, `evictor`, `evict`, `concept_ranker`, `rank_criterion`, `rank_psi`, `rank_ratio` | `Selector`, `SlctInactive`, `Evictor`, `ConceptRanker`, `RankPsi`, `RankRatio` | ✅ |
| `slct_*.R` | `slct_ae`, `slct_error_metrics`, `slct_psi`, `slct_psi_then_best`, `slct_psi_then_error`, `evt_least_used`, `evt_redundant` | `SlctAe`, `SlctErrorMetrics`, `SlctPsi`, `SlctPsiThenBest`, `SlctPsiThenError`, `EvtLeastUsed`, `EvtRedundant` | ✅ |
| `ac_trainer.R` | `model_trainer`, `train_static`, `train_retrain`, `train_incremental`, `advance_concept` | `ModelTrainer`, `TrainStatic`, `TrainRetrain`, `TrainIncremental` | ✅ |
| `ac_policy.R` | `rare_policy`, `rare_drop`, `rare_keep`, `rare_dropped`, `record_policy`, `rec_always`, `rec_stable`, `record_limits`, `learned_limit` | `RarePolicy`, `RareDrop`, `RareKeep`, `RecordPolicy`, `RecAlways`, `RecStable`, `LearnedLimit` | ✅ |

### Detectores Recentes — Estatísticos e Sketch (Ciclo 1)
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_psi.R` | `psi`, `dfr_psi` | `psi`, `DfrPsi` | ✅ |
| `dfr_cosine.R` | `cosine_score`, `dfr_cosine` | `cosine_score`, `DfrCosine` | ✅ |
| `dfr_eikmeans.R` | `eikmeans`, `eikmeans_test`, `dfr_eikmeans` | `eikmeans`, `eikmeans_test`, `DfrEikmeans` | ✅ |
| `dfr_mmqt.R` | `mmqt`, `mmqt_test`, `dfr_mmqt` | `mmqt`, `mmqt_test`, `DfrMmqt` | ✅ |
| `dfr_onlinebcp.R` | `online_bcp`, `dfr_onlinebcp` | `online_bcp`, `DfrOnlinebcp` | ✅ |
| `dfr_fastlr.R` | `fastlr_split`, `dfr_fastlr` | `fastlr_split`, `DfrFastlr` | ✅ |
| `dfr_greedyks.R` / `ks_distribution.R` | `greedyks`, `greedyks_update`, `greedyks_statistic`, `greedyks_pvalue`, `ks_sf`, `dfr_greedyks` | `GreedyKS`, `ks_sf`, `DfrGreedyks` | ✅ |
| `dfr_iks.R` | `iks`, `iks_add`, `iks_remove`, `iks_statistic`, `iks_kuiper`, `iks_ca`, `iks_test`, `dfr_iks` | `IKS`, `iks_ca`, `DfrIks` | ✅ |

### Detectores Recentes — Estruturais, Ensembles e Benchmarks (Ciclo 2)
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_qts.R` | `dfr_qts` | `DfrQts` | ✅ |
| `dfr_dde.R` | `dfr_dde`, `dde_curve`, `dde_score`, `dde_feature_drift` | `DfrDde`, `dde_curve`, `dde_score`, `dde_feature_drift` | ✅ |
| `dfr_llr2.R` | `spbn`, `spbn_loglik`, `dfr_llr2` | `spbn`, `spbn_loglik`, `DfrLlr2` | ✅ |
| `dfr_studd.R` | `dfr_studd` | `DfrStudd` | ✅ |
| `dfr_proton.R` | `dfr_proton` | `DfrProton` | ✅ |
| `dfr_ensemble.R` | `dfr_ensemble`, `ensemble_vote` | `DfrFedd`, `ensemble_vote` | ✅ |
| `dsg_benchmark.R` | `dsg_source`, `dsg_source_data`, `dsg_source_regions`, `dsg_agrawal`, `dsg_sea`, `dsg_sine`, `dsg_mixed`, `dsg_take`, `dsg_drift`, `dsg_stream`, `dsg_mmd_test` | `dsg_*` (módulo `dalheimdall.benchmark`) | ✅ |

### Detectores Recentes — Neurais / Change-Point Profundos (Ciclo 3)
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `nn_autodiff.R`, `nn_layers.R` | motor autodiff + camadas | `dalheimdall.detectors.neural` (Adam/backprop em `numpy`) | ✅ |
| `dfr_padd.R` | `dfr_padd` | `DfrPadd` | ✅ |
| `dfr_mcd.R` | `dfr_mcd` | `DfrMcd` | ✅ |
| `dfr_indid.R` | `indid`, `indid_predict`, `dfr_indid` | `indid`, `indid_predict`, `DfrIndid` | ✅ |
| `dfr_wwaggr.R`, `cpd_members.R` | `wwaggr`, `dfr_wwaggr`, `cpd_ensemble`, `cpd_ensemble_fit`, `cpd_calibrate`, `cpd_scores`, `tscp2`, `ts2vec` | `wwaggr`, `DfrWwAggr`, `cpd_ensemble`, `cpd_ensemble_fit`, `cpd_calibrate`, `cpd_scores`, `tscp2`, `ts2vec` | ✅ |

---

## Documentation, Credit & Examples Audit

- **Docstrings & roxygen:** 1.0.707/1.0.717 audit complete (DOIs verified 1:1 with R `heimdall`), `UFCIRJ` applied.
- **Examples:** 61+ notebooks + 16 navigational `README.md` in semantic hierarchy (`notebooks/conversor.py`), 0 broken links.
- **README & PyPI metadata:** logo + dynamic badges, zero hardcoded versions, absolute GitHub URLs.
- **Contract guard:** `tests/test_quality_contract.py` **active in CI** (reference implementation for all 5 ports).
