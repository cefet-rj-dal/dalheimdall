# Ensemble & Student-Teacher Detectors — Online Prediction

Reactive retraining (`AdpRetrain`) driven by crisp drift combination (`DfrCrisp`). Standalone ensemble (`DfrFedd`) and student-teacher (`DfrStudd`) workflows appear under `detection/ensemble/`.

- [dfr_crisp.md](dfr_crisp.md) — `AdpRetrain` + `DfrCrisp`: Combines several detectors via logical (`or`/`and`) or fuzzy voting rules.
