# dalheimdall Examples

This folder is the practical learning area of `dalheimdall`. Each example pairs the theoretical foundation and original academic citation with minimal, executable Python code and visual output.

The examples are organized semantically into three thematic areas, mirroring the structure of `daltoolbox` and `pydaltoolbox`:

## Thematic Example Collections

- [Drift Detection](detection/README.md) — standalone monitoring of data streams (`update_state()` / `fit()`) grouped by detector family: baselines, error-based, univariate, multivariate (including the neural detectors), and ensemble.
- [Online Prediction](online-prediction/README.md) — reactive retraining (`AdpRetrain`) pairing each compatible detector with an online classifier, grouped by the same detector families.
- [Concept Management](concept-management/README.md) — recurrent concept pooling (`AdpRecurrent`) to store, select, and reuse models across recurring regimes (`A -> B -> A`).

## Suggested Learning Path

If you are new to `dalheimdall`, a practical reading order is:

1. **Start with standalone detection:** open [Error-Based Detectors](detection/error-based/README.md) (`dfr_ddm`) and [Univariate Detectors](detection/univariate/README.md) (`dfr_adwin`) to see real vs. virtual drift in action.
2. **Compare against controls:** check [Baselines](online-prediction/baselines/README.md) (`dfr_inactive` and `dfr_passive`) and then compare them with an active detector in [Online Prediction](online-prediction/README.md).
3. **Scale to richer streams:** explore [Multivariate](detection/multivariate/README.md) (including the neural detectors) and [Ensemble](detection/ensemble/README.md) detectors.
4. **Handle recurring concepts:** finish with [Concept Management](concept-management/README.md) to reuse previously learned models instead of retraining from scratch.

## Folder Contents

Inside each leaf category folder under `examples/`:

- `*.md`: rendered walkthroughs.
- `fig/`: figures generated during rendering.
- `python/`: extracted pure Python scripts for users who prefer a plain script version.

## Generating the Rendered Examples

The sources are executable Markdown notebooks under `notebooks/`. Run the converter from any directory to execute and render all examples:

```bash
python notebooks/conversor.py
```

To rebuild a single category or notebook, pass its path relative to `notebooks/`:

```bash
python notebooks/conversor.py detection/error-based
python notebooks/conversor.py detection/error-based/dfr_ddm.md
```
