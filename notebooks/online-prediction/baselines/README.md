# Baselines — Online Prediction

Static (`DfrInactive`) and always-retrain (`DfrPassive`) baselines inside `AdpRetrain`. Use them as lower and upper retraining-cost references when evaluating active drift detectors.

- [dfr_inactive.md](dfr_inactive.md) — `AdpRetrain` + `DfrInactive`: Never reports a drift; establishes the static (no-retraining) baseline.
- [dfr_passive.md](dfr_passive.md) — `AdpRetrain` + `DfrPassive`: Always reports a drift; establishes the unconditional-retraining baseline.
