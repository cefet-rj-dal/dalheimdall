# Neural, Deep CPD & OOD Detectors — Online Prediction

Reactive retraining (`AdpRetrain`) driven by neural representation detectors (`DfrAedd`, `DfrPadd`, `DfrMcd`). Note that sequence/OOD detectors (`DfrIndid`, `DfrWwAggr`, `DfrProton`) operate on pre-trained embeddings or sequence models and appear under `detection/neural/`.

- [dfr_aedd.md](dfr_aedd.md) — `AdpRetrain` + `DfrAedd`: Autoencoder Drift Detection — tracks unsupervised reconstruction error on multivariate inputs.
- [dfr_padd.md](dfr_padd.md) — `AdpRetrain` + `DfrPadd`: PADD — monitors parallel activations of a random neural network.
- [dfr_mcd.md](dfr_mcd.md) — `AdpRetrain` + `DfrMcd`: Maximum Concept Discrepancy — contrastive set-encoder discrepancy between batches.
