# Error-Based Detectors (Real Concept Drift) — Online Prediction

Reactive retraining (`AdpRetrain`) driven by supervised error-stream detectors. Because these detectors react directly to accuracy drops, they avoid unnecessary retraining under purely virtual shifts.

- [dfr_ddm.md](dfr_ddm.md) — `AdpRetrain` + `dfr_ddm`: Drift Detection Method — classic Bernoulli error-rate monitoring with warning and drift levels.
- [dfr_eddm.md](dfr_eddm.md) — `AdpRetrain` + `dfr_eddm`: Early Drift Detection Method — tracks the distance between consecutive errors to catch gradual degradation.
- [dfr_hddm.md](dfr_hddm.md) — `AdpRetrain` + `dfr_hddm`: Hoeffding Drift Detection Method — distribution-free Hoeffding bounds on moving error averages.
- [dfr_ecdd.md](dfr_ecdd.md) — `AdpRetrain` + `dfr_ecdd`: EWMA for Concept Drift Detection — exponentially weighted moving average control chart on errors.
- [dfr_cusum.md](dfr_cusum.md) — `AdpRetrain` + `dfr_cusum`: Cumulative Sum (CUSUM) — sequential change-point detection on binary error streams.
- [dfr_fastlr.md](dfr_fastlr.md) — `AdpRetrain` + `dfr_fastlr`: Fast Likelihood Ratio — Bernoulli likelihood-ratio split test for abrupt error shifts.
