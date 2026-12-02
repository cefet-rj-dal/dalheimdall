# dalheimdall Rendered Examples

This folder mirrors the practical learning area of the R `heimdall` package. Each rendered example pairs the theoretical foundation and original academic citation with minimal, executable Python code and visual output.

## Folder Structure

- `1_detection/`: each of the 33 drifters monitoring a stream on its own (`update_state()` / `fit()`).
- `2_online_prediction/`: each `AdpRetrain`-compatible detector plugged into an adaptive classifier, plus recurrent concept pooling (`adp_recurrent.md`).

The sources are executable Markdown notebooks under `notebooks/`; `python notebooks/conversor.py` runs them and renders this folder.

## Examples by Drifter

| Drifter | Kind | Detection | Online prediction | What it shows |
|---|---|---|---|---|
| `DfrCusum` | real (error-based) | [detection](./1_detection/dfr_cusum.md) | [online prediction](./2_online_prediction/dfr_cusum.md) | Sequential error monitoring with a cumulative sum. |
| `DfrDdm` | real (error-based) | [detection](./1_detection/dfr_ddm.md) | [online prediction](./2_online_prediction/dfr_ddm.md) | A classic error-rate drift detector. |
| `DfrEcdd` | real (error-based) | [detection](./1_detection/dfr_ecdd.md) | [online prediction](./2_online_prediction/dfr_ecdd.md) | EWMA control-chart monitoring of the errors. |
| `DfrEddm` | real (error-based) | [detection](./1_detection/dfr_eddm.md) | [online prediction](./2_online_prediction/dfr_eddm.md) | Gradual degradation, through the distance between errors. |
| `DfrFastlr` | real (error-based) | [detection](./1_detection/dfr_fastlr.md) | [online prediction](./2_online_prediction/dfr_fastlr.md) | Fast Bernoulli likelihood-ratio split on binary error streams. |
| `DfrHddm` | real (error-based) | [detection](./1_detection/dfr_hddm.md) | [online prediction](./2_online_prediction/dfr_hddm.md) | Error-rate monitoring based on Hoeffding bounds. |
| `DfrAdwin` | virtual (univariate) | [detection](./1_detection/dfr_adwin.md) | [online prediction](./2_online_prediction/dfr_adwin.md) | A simple first example with an adaptive window. |
| `DfrGreedyks` | virtual (univariate) | [detection](./1_detection/dfr_greedyks.md) | [online prediction](./2_online_prediction/dfr_greedyks.md) | Constant-memory online one-sample KS test. |
| `DfrKswin` | virtual (univariate) | [detection](./1_detection/dfr_kswin.md) | [online prediction](./2_online_prediction/dfr_kswin.md) | Window comparison with the Kolmogorov-Smirnov test. |
| `DfrLbdd` | virtual (univariate) | [detection](./1_detection/dfr_lbdd.md) | [online prediction](./2_online_prediction/dfr_lbdd.md) | Changes of spread across windows. |
| `DfrMcdd` | virtual (univariate) | [detection](./1_detection/dfr_mcdd.md) | [online prediction](./2_online_prediction/dfr_mcdd.md) | Changes of location across windows. |
| `DfrOnlinebcp` | virtual (univariate) | [detection](./1_detection/dfr_onlinebcp.md) | [online prediction](./2_online_prediction/dfr_onlinebcp.md) | Online Bayesian posterior of the last change point. |
| `DfrPageHinkley` | virtual (univariate) | [detection](./1_detection/dfr_page_hinkley.md) | [online prediction](./2_online_prediction/dfr_page_hinkley.md) | A classic sequential change-point detector. |
| `DfrAedd` | virtual (multivariate) | [detection](./1_detection/dfr_aedd.md) | [online prediction](./2_online_prediction/dfr_aedd.md) | Autoencoder reconstruction error, unsupervised. |
| `DfrCosine` | virtual (multivariate) | [detection](./1_detection/dfr_cosine.md) | [online prediction](./2_online_prediction/dfr_cosine.md) | Cosine similarity monitoring for embeddings. |
| `DfrDde` | virtual (multivariate) | [detection](./1_detection/dfr_dde.md) | [online prediction](./2_online_prediction/dfr_dde.md) | Domino drift effect on correlated feature subsets. |
| `DfrEikmeans` | virtual (multivariate) | [detection](./1_detection/dfr_eikmeans.md) | [online prediction](./2_online_prediction/dfr_eikmeans.md) | Equal-intensity k-means histogram chi-square test. |
| `DfrIks` | virtual (multivariate) | [detection](./1_detection/dfr_iks.md) | [online prediction](./2_online_prediction/dfr_iks.md) | Incremental two-sample KS test on a treap. |
| `DfrKldist` | virtual (multivariate) | [detection](./1_detection/dfr_kldist.md) | [online prediction](./2_online_prediction/dfr_kldist.md) | Distribution comparison with a binned divergence. |
| `DfrLlr2` | virtual (multivariate) | [detection](./1_detection/dfr_llr2.md) | [online prediction](./2_online_prediction/dfr_llr2.md) | Semiparametric Bayesian network log-likelihood ratio. |
| `DfrMcd` | virtual (multivariate) | [detection](./1_detection/dfr_mcd.md) | [online prediction](./2_online_prediction/dfr_mcd.md) | Maximum Concept Discrepancy with contrastive set encoder. |
| `DfrMmqt` | virtual (multivariate) | [detection](./1_detection/dfr_mmqt.md) | [online prediction](./2_online_prediction/dfr_mmqt.md) | Batch-wise Multimodal QuantTree change detection. |
| `DfrPadd` | virtual (multivariate) | [detection](./1_detection/dfr_padd.md) | [online prediction](./2_online_prediction/dfr_padd.md) | Parallel activations of a random neural network. |
| `DfrPsi` | virtual (multivariate) | [detection](./1_detection/dfr_psi.md) | [online prediction](./2_online_prediction/dfr_psi.md) | Population Stability Index on quantile bins. |
| `DfrQts` | virtual (multivariate) | [detection](./1_detection/dfr_qts.md) | [online prediction](./2_online_prediction/dfr_qts.md) | Quadtree spatial occupancy and derivative monitoring. |
| `DfrIndid` | virtual (deep / sequence) | [detection](./1_detection/dfr_indid.md) | — *(pre-trained sequence model)* | Supervised LSTM sequence-to-sequence disorder detection. |
| `DfrProton` | virtual (OOD / VLM) | [detection](./1_detection/dfr_proton.md) | — *(frozen model embeddings + probs)* | Prototype-based test-time online OOD detection. |
| `DfrStudd` | virtual (student-teacher) | [detection](./1_detection/dfr_studd.md) | — *(self-contained adaptive classifier)* | Student-teacher mimicking error drift detection. |
| `DfrWwAggr` | virtual (deep ensemble) | [detection](./1_detection/dfr_wwaggr.md) | — *(pre-trained CPD ensemble)* | Window Wasserstein aggregation of deep CPD models. |
| `DfrEnsemble` | combined | [detection](./1_detection/dfr_ensemble.md) | — *(standalone ensemble)* | Crisp (CEDD) and fuzzy (FEDD) ensemble voting. |
| `DfrMultiCriteria` | combined | [detection](./1_detection/dfr_multi_criteria.md) | [online prediction](./2_online_prediction/dfr_multi_criteria.md) | Several detectors combined into one decision. |
| `DfrInactive` | baseline | [detection](./1_detection/dfr_inactive.md) | [online prediction](./2_online_prediction/dfr_inactive.md) | Never reports a drift: the model is never retrained. |
| `DfrPassive` | baseline | [detection](./1_detection/dfr_passive.md) | [online prediction](./2_online_prediction/dfr_passive.md) | Always reports a drift: the model is retrained on every batch. |

### Recurrent Concept Adaptation

- [`AdpRecurrent` / `recurrent_ensemble`](./2_online_prediction/adp_recurrent.md) — Concept pool reuse across recurring regimes (`A -> B -> A`).

## Suggested Learning Path

1. Start with the detection examples of `DfrAdwin` or `DfrDdm`.
2. Compare them with `DfrKswin`, `DfrEcdd`, or `DfrPsi`.
3. Move to `2_online_prediction/` and compare an active detector against the `DfrInactive` and `DfrPassive` baselines.
4. Explore multivariate detectors (`DfrAedd`, `DfrKldist`, `DfrEnsemble`) and recurrent adaptation (`AdpRecurrent`).
