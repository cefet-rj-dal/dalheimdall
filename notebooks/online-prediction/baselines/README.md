# Baselines — Online Prediction

Static (`dfr_inactive`) and always-retrain (`dfr_passive`) baselines inside `AdpRetrain`. Use them as lower and upper retraining-cost references when evaluating active drift detectors.

- [dfr_inactive.md](dfr_inactive.md) — `AdpRetrain` + `dfr_inactive`: Never reports a drift; establishes the static (no-retraining) baseline.
- [dfr_passive.md](dfr_passive.md) — `AdpRetrain` + `dfr_passive`: Always reports a drift; establishes the unconditional-retraining baseline.
