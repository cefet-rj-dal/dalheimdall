# Mapeamento R ↔ Python (heimdall ↔ dalheimdall)

Correspondência entre a API pública do pacote R **heimdall** (`1.5.0`) e o port Python
**dalheimdall**. Convenções: construtores S3 em `snake_case` viram **PascalCase** no Python;
genéricos S3 (`fit`/`update_state`/`reset_state`/`evaluate`/`transform`/`predict`) viram
**métodos de instância**; `data.frame` → `pandas.DataFrame`; funções puras permanecem em
`snake_case`.

**Legenda:** ✅ portado · 🚧 em andamento · ⬜ pendente

## Núcleo / Hierarquia e Genéricos
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `ac_drifter.R` | `drifter`, `fit`, `update_state`, `reset_state`, `drifter_input` | `Drifter`, `.fit()`, `.update_state()`, `.reset_state()`, `.drifter_input()` | ✅ |
| `ac_drifter.R` | `dummy`, `dfr_inactive`, `dfr_passive` | `Dummy`, `dfr_inactive`, `dfr_passive` | ✅ |
| `ac_drifter.R` | `error_based`, `dist_based`, `mv_dist_based` | `ErrorBased`, `DistBased`, `MvDistBased` | ✅ |
| `ac_drifter.R` | `dfr_crisp` | `dfr_crisp` | ✅ |
| `ac_drift_workflow.R` | `drift_workflow`, `drift_step` | `DriftWorkflow`, `drift_step` | ✅ |
| `stream_detection.R` | `stream_detection`, `fit.stream_detection` | `StreamDetection`, `.fit()` | ✅ |
| `stream_prediction.R` | `stream_prediction`, `fit.stream_prediction` | `StreamPrediction`, `.fit()` | ✅ |
| `data.R` | `st_drift_examples` | `datasets.st_drift_examples()` | ✅ |

## Métricas, Normalização, Pré-processamento e Memória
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

## Detectores Clássicos — Error-based (Real Drift)
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_ddm.R` | `dfr_ddm` | `dfr_ddm` | ✅ |
| `dfr_eddm.R` | `dfr_eddm` | `dfr_eddm` | ✅ |
| `dfr_hddm.R` | `dfr_hddm` | `dfr_hddm` | ✅ |
| `dfr_ecdd.R` | `dfr_ecdd` | `dfr_ecdd` | ✅ |
| `dfr_cusum.R` | `dfr_cusum` | `dfr_cusum` | ✅ |

## Detectores Clássicos — Distribution-based Univariados
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_adwin.R` | `dfr_adwin` | `dfr_adwin` | ✅ |
| `dfr_page_hinkley.R` | `dfr_page_hinkley` | `dfr_page_hinkley` | ✅ |
| `dfr_kswin.R` | `dfr_kswin` | `dfr_kswin` | ✅ |
| `dfr_lbdd.R` | `dfr_lbdd` | `dfr_lbdd` | ✅ |
| `dfr_mcdd.R` | `dfr_mcdd` | `dfr_mcdd` | ✅ |

## Detectores Clássicos — Multivariados
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_kldist.R` | `dfr_kldist` | `dfr_kldist` | ✅ |
| `dfr_aedd.R` | `dfr_aedd` | `dfr_aedd` | ✅ |

## Modelos Adaptativos (`adp_retrain` e `adp_recurrent`)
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

## Detectores Recentes — Estatísticos e Sketch (Ciclo 1)
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_psi.R` | `psi`, `dfr_psi` | `psi`, `dfr_psi` | ✅ |
| `dfr_cosine.R` | `cosine_score`, `dfr_cosine` | `cosine_score`, `dfr_cosine` | ✅ |
| `dfr_eikmeans.R` | `eikmeans`, `eikmeans_test`, `dfr_eikmeans` | `eikmeans`, `eikmeans_test`, `dfr_eikmeans` | ✅ |
| `dfr_mmqt.R` | `mmqt`, `mmqt_test`, `dfr_mmqt` | `mmqt`, `mmqt_test`, `dfr_mmqt` | ✅ |
| `dfr_onlinebcp.R` | `online_bcp`, `dfr_onlinebcp` | `online_bcp`, `dfr_onlinebcp` | ✅ |
| `dfr_fastlr.R` | `fastlr_split`, `dfr_fastlr` | `fastlr_split`, `dfr_fastlr` | ✅ |
| `dfr_greedyks.R` / `ks_distribution.R` | `greedyks`, `greedyks_update`, `greedyks_statistic`, `greedyks_pvalue`, `ks_sf`, `dfr_greedyks` | `GreedyKS`, `ks_sf`, `dfr_greedyks` | ✅ |
| `dfr_iks.R` | `iks`, `iks_add`, `iks_remove`, `iks_statistic`, `iks_kuiper`, `iks_ca`, `iks_test`, `dfr_iks` | `IKS`, `iks_ca`, `dfr_iks` | ✅ |

## Detectores Recentes — Estruturais, Ensembles e Benchmarks (Ciclo 2)
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `dfr_qts.R` | `dfr_qts` | `dfr_qts` | ✅ |
| `dfr_dde.R` | `dfr_dde`, `dde_curve`, `dde_score`, `dde_feature_drift` | `dfr_dde`, `dde_curve`, `dde_score`, `dde_feature_drift` | ✅ |
| `dfr_llr2.R` | `spbn`, `spbn_loglik`, `dfr_llr2` | `spbn`, `spbn_loglik`, `dfr_llr2` | ✅ |
| `dfr_studd.R` | `dfr_studd` | `dfr_studd` | ✅ |
| `dfr_proton.R` | `dfr_proton` | `dfr_proton` | ✅ |
| `dfr_fedd.R` | `dfr_fedd`, `ensemble_vote` | `dfr_fedd`, `ensemble_vote` | ✅ |
| `dsg_benchmark.R` | `dsg_source`, `dsg_source_data`, `dsg_source_regions`, `dsg_agrawal`, `dsg_sea`, `dsg_sine`, `dsg_mixed`, `dsg_take`, `dsg_drift`, `dsg_stream`, `dsg_mmd_test` | `dsg_*` (módulo `dalheimdall.benchmark`) | ✅ |

## Detectores Recentes — Neurais / Change-Point Profundos (Ciclo 3)
| R (arquivo) | R (símbolo) | Python | Status |
|---|---|---|---|
| `nn_autodiff.R`, `nn_layers.R` | motor autodiff + camadas | `dalheimdall.detectors.neural` (Adam/backprop em `numpy`) | ✅ |
| `dfr_padd.R` | `dfr_padd` | `dfr_padd` | ✅ |
| `dfr_mcd.R` | `dfr_mcd` | `dfr_mcd` | ✅ |
| `dfr_indid.R` | `indid`, `indid_predict`, `dfr_indid` | `indid`, `indid_predict`, `dfr_indid` | ✅ |
| `dfr_wwaggr.R`, `cpd_members.R` | `wwaggr`, `dfr_wwaggr`, `cpd_ensemble`, `cpd_ensemble_fit`, `cpd_calibrate`, `cpd_scores`, `tscp2`, `ts2vec` | `wwaggr`, `dfr_wwaggr`, `cpd_ensemble`, `cpd_ensemble_fit`, `cpd_calibrate`, `cpd_scores`, `tscp2`, `ts2vec` | ✅ |
