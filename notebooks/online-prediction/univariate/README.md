# Univariate Distribution Detectors (Virtual Drift) — Online Prediction

Reactive retraining (`AdpRetrain`) triggered by univariate distribution shifts on a monitored feature, enabling label-free drift detection before accuracy collapses.

- [dfr_adwin.md](dfr_adwin.md) — `AdpRetrain` + `dfr_adwin`: Adaptive Windowing — dynamically resizes a sliding window when sub-window means diverge.
- [dfr_page_hinkley.md](dfr_page_hinkley.md) — `AdpRetrain` + `dfr_page_hinkley`: Page-Hinkley Test — classic sequential cumulative test for abrupt mean shifts.
- [dfr_kswin.md](dfr_kswin.md) — `AdpRetrain` + `dfr_kswin`: Kolmogorov-Smirnov Windowing — sliding-window two-sample Kolmogorov-Smirnov test.
- [dfr_lbdd.md](dfr_lbdd.md) — `AdpRetrain` + `dfr_lbdd`: Levene-Based Drift Detection — monitors changes in spread (variance) across windows.
- [dfr_mcdd.md](dfr_mcdd.md) — `AdpRetrain` + `dfr_mcdd`: Mean Comparison Drift Detection — monitors shifts in the central tendency (location) of the feature.
- [dfr_onlinebcp.md](dfr_onlinebcp.md) — `AdpRetrain` + `dfr_onlinebcp`: Online Bayesian Change Point — maintains the posterior distribution over the last change point.
- [dfr_greedyks.md](dfr_greedyks.md) — `AdpRetrain` + `dfr_greedyks`: GreedyKS — constant-memory online one-sample Kolmogorov-Smirnov test.
