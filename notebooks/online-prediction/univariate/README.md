# Univariate Distribution Detectors (Virtual Drift) — Online Prediction

Reactive retraining (`AdpRetrain`) triggered by univariate distribution shifts on a monitored feature, enabling label-free drift detection before accuracy collapses.

- [dfr_adwin.md](dfr_adwin.md) — `AdpRetrain` + `DfrAdwin`: Adaptive Windowing — dynamically resizes a sliding window when sub-window means diverge.
- [dfr_page_hinkley.md](dfr_page_hinkley.md) — `AdpRetrain` + `DfrPageHinkley`: Page-Hinkley Test — classic sequential cumulative test for abrupt mean shifts.
- [dfr_kswin.md](dfr_kswin.md) — `AdpRetrain` + `DfrKswin`: Kolmogorov-Smirnov Windowing — sliding-window two-sample Kolmogorov-Smirnov test.
- [dfr_lbdd.md](dfr_lbdd.md) — `AdpRetrain` + `DfrLbdd`: Levene-Based Drift Detection — monitors changes in spread (variance) across windows.
- [dfr_mcdd.md](dfr_mcdd.md) — `AdpRetrain` + `DfrMcdd`: Mean Comparison Drift Detection — monitors shifts in the central tendency (location) of the feature.
- [dfr_onlinebcp.md](dfr_onlinebcp.md) — `AdpRetrain` + `DfrOnlinebcp`: Online Bayesian Change Point — maintains the posterior distribution over the last change point.
- [dfr_greedyks.md](dfr_greedyks.md) — `AdpRetrain` + `DfrGreedyks`: GreedyKS — constant-memory online one-sample Kolmogorov-Smirnov test.
