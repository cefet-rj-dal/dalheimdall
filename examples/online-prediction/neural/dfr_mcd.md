# Maximum Concept Discrepancy (MCD-DD) Online Prediction Example

`DfrMcd` trains a contrastive set encoder on sub-windows and signals drift when concept discrepancy exceeds a learned quantile. In this online prediction workflow, `DfrMcd` is plugged into `AdpRetrain` to monitor **virtual concept drift (multivariate)** and retrain the classifier whenever a drift is reported.

**Reference:** Wan, K., Liang, Y., and Yoon, S. (2024). *Online drift detection with maximum concept discrepancy*. ACM SIGKDD. <doi:10.1145/3637528.3672016>

## Learning goal

This example shows how to plug `DfrMcd` into `AdpRetrain` for adaptive online classification:

1. load the built-in stream `st_drift_examples()["mv_vct_real_drift"]`;
2. split the stream into sequential batches;
3. wrap a decision tree classifier and `DfrMcd` inside `AdpRetrain`;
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
    drift_method=ph.DfrMcd(window_size=100, n_sub=5, m=10, k=4, hidden_size=12, output_size=12, epochs=1, seed=1),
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
       batch  tp  fp  tn  fn  drifted  accuracy  precision    recall        f1
    0      1   0   0   0   0    False       NaN        NaN       NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN       NaN       NaN
    2      3  28   3  19   0    False      0.94   0.903226  1.000000  0.949153
    3      4  27   3  20   0    False      0.94   0.900000  1.000000  0.947368
    4      5  21   4  25   0    False      0.92   0.840000  1.000000  0.913043
    5      6  25  25   0   0     True      0.50   0.500000  1.000000  0.666667
    6      7   0   0   0   0    False       NaN        NaN       NaN       NaN
    7      8  24   0  23   3    False      0.94   1.000000  0.888889  0.941176
    8      9  21   0  23   6    False      0.88   1.000000  0.777778  0.875000
    9     10  18   1  26   5    False      0.88   0.947368  0.782609  0.857143



```
# Compute overall online classification metrics.
s = sim.summary
print(f"Precision={s['precision']:.3f} Recall={s['recall']:.3f} F1={s['f1']:.3f} Accuracy={s['accuracy']:.3f}")
```

    Precision=0.820 Recall=0.921 F1=0.868 Accuracy=0.857



```
# Plot the stream and mark the batches where drift triggered retraining.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie1"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.xlabel("Observation")
plt.ylabel("serie1")
plt.title("DfrMcd online prediction")
plt.axvline(250, color="blue", linestyle="--")
for b in sim.drifts:
    plt.axvline(b * batch_size, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_mcd/output_7_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:16:08.794808

