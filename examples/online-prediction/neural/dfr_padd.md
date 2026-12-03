# Parallel Activations Drift Detector (PADD) Online Prediction Example

`DfrPadd` passes incoming chunks through a random neural network and tests activation shifts with repeated t-tests. In this online prediction workflow, `DfrPadd` is plugged into `AdpRetrain` to monitor **virtual concept drift (multivariate)** and retrain the classifier whenever a drift is reported.

**Reference:** Komorniczak, J., and Ksieniewicz, P. (2024). *PADD: Parallel Activations Drift Detector*. arXiv:2404.07776.

## Learning goal

This example shows how to plug `DfrPadd` into `AdpRetrain` for adaptive online classification:

1. load the built-in stream `st_drift_examples()["mv_vct_real_drift"]`;
2. split the stream into sequential batches;
3. wrap a decision tree classifier and `DfrPadd` inside `AdpRetrain`;
4. evaluate prequential classification metrics and visualize the batches where drift triggered retraining.


```
# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```


```
# Fix the seed for reproducibility.
rng = np.random.default_rng(1)
```


```
# Load the built-in synthetic stream.
st_drift_examples = ph.datasets.st_drift_examples()
df = st_drift_examples["mv_vct_real_drift"].copy()
features = ["serie1", "serie2"]
target = "target"
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())
```


```
# Partition the stream into sequential batches of 50 observations.
batch_size = 50

model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=1),
    drift_method=ph.DfrPadd(chunk_size=50, outputs=10, replications=10, sample_size=25, alpha=0.05, threshold=0.17, seed=1),
    norm_class=ph.NrmMemory(norm_class=dal.MinMax()),
    warmup_size=batch_size * 2,
    incremental_memory=False,
    class_balance="inactive",
    target_uni_drifter=False,
    active_warmup=False,
    verbose=True,
)
```


```
# Run the prequential batch loop (fit on previous batch, predict on current batch).
th = 0.5
sim = ph.StreamPrediction(model, features=features, target=target, batch_size=batch_size, th=th).fit(df)
results = sim.results.drop(columns=["elapsed"])
print(results)
```

    AdpRetrain detected a drift, discarding old data
    AdpRetrain detected a drift, discarding old data
       batch  tp  fp  tn  fn  drifted  accuracy  precision  recall        f1
    0      1   0   0   0   0    False       NaN        NaN     NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN     NaN       NaN
    2      3  28   3  19   0    False      0.94   0.903226     1.0  0.949153
    3      4  27   3  20   0     True      0.94   0.900000     1.0  0.947368
    4      5   0   0   0   0    False       NaN        NaN     NaN       NaN
    5      6  25  25   0   0    False      0.50   0.500000     1.0  0.666667
    6      7  15  35   0   0    False      0.30   0.300000     1.0  0.461538
    7      8  27  23   0   0     True      0.54   0.540000     1.0  0.701299
    8      9   0   0   0   0    False       NaN        NaN     NaN       NaN
    9     10  23   0  27   0    False      1.00   1.000000     1.0  1.000000



```
# Compute overall online classification metrics.
s = sim.summary
print(f"Precision={s['precision']:.3f} Recall={s['recall']:.3f} F1={s['f1']:.3f} Accuracy={s['accuracy']:.3f}")
```

    Precision=0.620 Recall=1.000 F1=0.765 Accuracy=0.703



```
# Plot the stream and mark the batches where drift triggered retraining.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie1"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.xlabel("Observation")
plt.ylabel("serie1")
plt.title("DfrPadd online prediction")
plt.axvline(250, color="blue", linestyle="--")
for b in sim.drifts:
    plt.axvline(b * batch_size, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_padd/output_7_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:16:09.169883

