# LLR2 Online Prediction Example

`DfrLlr2` monitors a semiparametric Bayesian network log-likelihood ratio between a sliding and a reference window. In this online prediction workflow, `DfrLlr2` is plugged into `AdpRetrain` to monitor **virtual concept drift (multivariate)** and retrain the classifier whenever a drift is reported.

**Reference:** Sojo, L., Bielza, C., and Larrañaga, P. (2027). *LLR2: Unsupervised concept drift detection with semiparametric Bayesian networks*. Expert Systems with Applications.

## Learning goal

This example shows how to plug `DfrLlr2` into `AdpRetrain` for adaptive online classification:

1. load the built-in stream `st_drift_examples()["mv_vct_real_drift"]`;
2. split the stream into sequential batches;
3. wrap a decision tree classifier and `DfrLlr2` inside `AdpRetrain`;
4. evaluate prequential classification metrics and visualize the batches where drift triggered retraining.

```python
# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```

```python
# Fix the seed for reproducibility.
rng = np.random.default_rng(1)
```

```python
# Load the built-in synthetic stream.
st_drift_examples = ph.datasets.st_drift_examples()
df = st_drift_examples["mv_vct_real_drift"].copy()
features = ["serie1", "serie2"]
target = "target"
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())
```

```python
# Partition the stream into sequential batches of 50 observations.
batch_size = 50

model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=1),
    drift_method=ph.DfrLlr2(n_baseline=100, window_size=50, step=25, alpha=0.05),
    norm_class=ph.NrmMemory(norm_class=dal.MinMax()),
    warmup_size=batch_size * 2,
    incremental_memory=False,
    class_balance="inactive",
    target_uni_drifter=False,
    active_warmup=False,
    verbose=True,
)
```

```python
# Run the prequential batch loop (fit on previous batch, predict on current batch).
th = 0.5
sim = ph.StreamPrediction(model, features=features, target=target, batch_size=batch_size, th=th).fit(df)
results = sim.results.drop(columns=["elapsed"])
print(results)
```

```python
# Compute overall online classification metrics.
s = sim.summary
print(f"Precision={s['precision']:.3f} Recall={s['recall']:.3f} F1={s['f1']:.3f} Accuracy={s['accuracy']:.3f}")
```

```python
# Plot the stream and mark the batches where drift triggered retraining.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie1"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.xlabel("Observation")
plt.ylabel("serie1")
plt.title("DfrLlr2 online prediction")
plt.axvline(250, color="blue", linestyle="--")
for b in sim.drifts:
    plt.axvline(b * batch_size, color="red", linestyle="--")
plt.show()
```

```python
print(f"Successfull run at {datetime.now()}")
```
