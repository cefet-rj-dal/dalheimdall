# Baselines — Detection

Reference baselines that define the two extremes of drift signaling: never triggering (`DfrInactive`) and always triggering (`DfrPassive`). They are essential controls when benchmarking real detectors.

- [dfr_inactive.md](dfr_inactive.md) — `DfrInactive`: Never reports a drift; establishes the static (no-retraining) baseline.
- [dfr_passive.md](dfr_passive.md) — `DfrPassive`: Always reports a drift; establishes the unconditional-retraining baseline.
