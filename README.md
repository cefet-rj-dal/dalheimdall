# dalheimdall

[![Python versions](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/cefet-rj-dal/dalheimdall/blob/main/LICENSE)

Python port of the R [heimdall](https://github.com/cefet-rj-dal/heimdall) package —
*Drift Adaptable Models*.

`dalheimdall` extends the DAL **Experiment Line** (`pydaltoolbox`) to streaming data and
non-stationary environments, providing a unified API for **concept drift detection**,
**reactive retraining**, **recurrent concept pools**, and **controlled drift benchmarking**.

## Installation

```bash
pip install dalheimdall
```

For local development:

```bash
pip install -e ".[dev]"
```

## Quickstart

### 1. Concept Drift Detection

```python
import dalheimdall as ph

data = ph.datasets.st_drift_examples()
stream = data["multivariate"]

detector = ph.DfrAdwin(target_feat="x1", delta=0.002)
detector.fit(stream)

print("Drift detected:", detector.drifted)
print(detector.drifter_output.tail())
```

### 2. Reactive Retraining (`AdpRetrain`)

```python
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

rng = np.random.default_rng(42)
x = rng.normal(0, 1, size=(200, 2))
y = (x[:, 0] > 0).astype(int)
y[100:] = (x[100:, 0] <= 0).astype(int)  # abrupt concept flip
df = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": y.astype(str)})

workflow = ph.AdpRetrain(
    model=dal.ClaDtree("y", slevels=["0", "1"], random_state=42),
    drift_method=ph.DfrDdm(min_instances=20),
    warmup_size=40,
)
for start in range(0, len(df), 40):
    batch = df.iloc[start : start + 40]
    workflow.fit(batch[["x1", "x2"]], batch[["y"]])

print("Drift detected on last batch:", workflow.drifted)
```

### 3. Recurrent Concept Pools (`AdpRecurrent`)

```python
import pydaltoolbox as dal
import dalheimdall as ph

workflow = ph.recurrent_ensemble(
    method=dal.ClaDtree("y", slevels=["0", "1"], random_state=42),
    train_size=40,
    numerical_cols=["x1", "x2"],
    detector=ph.DfrAdwin(target_feat="x1"),
    memory=ph.MemoryBasic(),
)
```

## What's Included

Every detector inherits from `Drifter` (`ErrorBased`, `DistBased`, or `MvDistBased`),
supporting streaming `update_state(value) -> bool`, batch `fit(data) -> self`
(populating `drifter_output`), and `reset_state()`.

| Group | Classes & Functions |
|---|---|
| **Core & Infrastructure** | `Drifter`, `Dummy`, `DfrInactive`, `DfrPassive`, `ErrorBased`, `DistBased`, `MvDistBased`, `DfrMultiCriteria`, `DriftWorkflow`, `drift_step`, `OneHot`, `TransPipeline`, `NrmBase`, `NrmMemory`, `MemoryManager`, `MemoryBasic`, `MemoryOversampling`, `MemoryUndersampling` |
| **Metrics** | `Metric`, `MtAccuracy`, `MtPrecision`, `MtRecall`, `MtFscore`, `MtRocauc`, `cm_metrics`, `f1_aggregate` |
| **Error-Based Detectors** | `DfrDdm`, `DfrEddm`, `DfrHddm`, `DfrEcdd`, `DfrCusum` |
| **Univariate Distribution Detectors** | `DfrAdwin`, `DfrPageHinkley`, `DfrKswin`, `DfrLbdd`, `DfrMcdd`, `DfrPsi`, `DfrOnlinebcp`, `DfrFastlr`, `DfrGreedyks`, `DfrIks`, `DfrQts`, `psi`, `online_bcp`, `fastlr_split`, `ks_sf`, `GreedyKS`, `iks_ca`, `IKS` |
| **Multivariate & Structural Detectors** | `DfrKldist`, `DfrAedd`, `DfrCosine`, `DfrEikmeans`, `DfrMmqt`, `DfrDde`, `DfrLlr2`, `cosine_score`, `eikmeans`, `eikmeans_test`, `mmqt`, `mmqt_test`, `dde_curve`, `dde_score`, `dde_feature_drift`, `spbn`, `spbn_loglik` |
| **Ensemble, OOD & Student-Teacher** | `DfrStudd`, `DfrProton`, `DfrEnsemble`, `ensemble_vote` |
| **Neural & Deep CPD Detectors** | `DfrPadd`, `DfrMcd`, `DfrIndid`, `DfrWwAggr`, `indid`, `indid_predict`, `tscp2`, `ts2vec`, `cpd_scores`, `cpd_calibrate`, `cpd_ensemble`, `cpd_ensemble_fit`, `wwaggr` |
| **Adaptive Workflows** | `AdpRetrain`, `AdpRecurrent`, `adapt_static`, `adapt_retrain`, `adapt_incremental`, `adapt_reset`, `recurrent_ensemble`, `recurrent_incremental`, `Concept`, `ConceptPool`, `ConceptPoolInactive`, `TrainStatic`, `TrainRetrain`, `TrainIncremental`, `SlctInactive`, `SlctPsi`, `SlctErrorMetrics`, `SlctPsiThenBest`, `SlctPsiThenError`, `SlctAe`, `EvtLeastUsed`, `EvtRedundant`, `RankRatio`, `RankPsi`, `RareKeep`, `RareDrop`, `RecAlways`, `RecStable`, `LearnedLimit` |
| **Benchmarks & Datasets** | `datasets.st_drift_examples()`, `dsg_source`, `dsg_take`, `dsg_drift`, `dsg_stream`, `dsg_mmd_test`, `dsg_source_data`, `dsg_source_regions`, `dsg_sea`, `dsg_sine`, `dsg_mixed`, `dsg_agrawal` |

## Examples

Rendered examples live in [examples/README.md](https://github.com/cefet-rj-dal/dalheimdall/blob/main/examples/README.md) and are generated from
executable Markdown notebooks under `notebooks/` via:

```bash
python notebooks/conversor.py
```

## Related DAL Projects

- [pydaltoolbox](https://github.com/cefet-rj-dal/pydaltoolbox) — Experiment Line foundations (Python)
- [heimdall](https://github.com/cefet-rj-dal/heimdall) — R original
- [Data Analytics Lab](https://eic.cefet-rj.br/~dal/)

## License

MIT
