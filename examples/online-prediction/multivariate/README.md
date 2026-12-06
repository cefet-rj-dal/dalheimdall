# Multivariate & Structural Detectors — Online Prediction

Reactive retraining (`AdpRetrain`) driven by multivariate distribution, structural and neural (autoencoder, random-network, contrastive and deep change-point) detectors across all numeric input features simultaneously.

- [dfr_kldist.md](dfr_kldist.md) — `AdpRetrain` + `DfrKldist`: KL-Divergence — binned Kullback-Leibler divergence between reference and recent windows.
- [dfr_psi.md](dfr_psi.md) — `AdpRetrain` + `DfrPsi`: Population Stability Index — quantile-binned stability index across features.
- [dfr_cosine.md](dfr_cosine.md) — `AdpRetrain` + `DfrCosine`: Cosine Similarity — monitors angular drift in high-dimensional feature or embedding vectors.
- [dfr_eikmeans.md](dfr_eikmeans.md) — `AdpRetrain` + `DfrEikmeans`: EI-kMeans — equal-intensity k-means partitioning with a chi-square distribution test.
- [dfr_mmqt.md](dfr_mmqt.md) — `AdpRetrain` + `DfrMmqt`: MMQT — batch-wise Multimodal QuantTree nonparametric change detection.
- [dfr_iks.md](dfr_iks.md) — `AdpRetrain` + `DfrIks`: IKS — incremental two-sample Kolmogorov-Smirnov test backed by a treap.
- [dfr_qts.md](dfr_qts.md) — `AdpRetrain` + `DfrQts`: QTS — quadtree spatial occupancy and derivative monitoring for 2D/multivariate streams.
- [dfr_dde.md](dfr_dde.md) — `AdpRetrain` + `DfrDde`: DDE — Domino Drift Effect monitoring across correlated feature subsets.
- [dfr_llr2.md](dfr_llr2.md) — `AdpRetrain` + `DfrLlr2`: LLR2 — semiparametric Bayesian network log-likelihood ratio test.
- [dfr_aedd.md](dfr_aedd.md) — `AdpRetrain` + `DfrAedd`: AEDD — autoencoder reconstruction-error comparison between reference and recent windows.
- [dfr_padd.md](dfr_padd.md) — `AdpRetrain` + `DfrPadd`: PADD — t-tests on the activations of a random, untrained neural network.
- [dfr_mcd.md](dfr_mcd.md) — `AdpRetrain` + `DfrMcd`: MCD-DD — maximum concept discrepancy from a contrastive set encoder.
- [dfr_indid.md](dfr_indid.md) — `AdpRetrain` + `DfrIndid`: InDiD — LSTM change-point model trained offline on labelled sequences.
- [dfr_wwaggr.md](dfr_wwaggr.md) — `AdpRetrain` + `DfrWwAggr`: WWAggr — Window Wasserstein aggregation over an ensemble of change-point models.
