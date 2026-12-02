# Ensemble, Multi-Criteria & Student-Teacher Detectors — Detection

Detectors that combine multiple drift signals or use a student-teacher paradigm to reduce false alarms and improve sensitivity across heterogeneous drift types.

- [dfr_multi_criteria.md](dfr_multi_criteria.md) — `DfrMultiCriteria`: Combines several detectors via logical (`or`/`and`) or fuzzy voting rules.
- [dfr_ensemble.md](dfr_ensemble.md) — `DfrEnsemble`: Crisp (CEDD) and fuzzy (FEDD) ensemble voting across base detectors.
- [dfr_studd.md](dfr_studd.md) — `DfrStudd`: STUDD — student-teacher mimicking error for unsupervised concept drift detection.
