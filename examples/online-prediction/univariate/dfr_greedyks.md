# GreedyKS Online Prediction Example

`DfrGreedyks` monitors the univariate feature stream with an online one-sample Kolmogorov-Smirnov test backed by a constant-memory sketch. In this online prediction workflow, `DfrGreedyks` is plugged into `AdpRetrain` to monitor **virtual concept drift (univariate)** and retrain the classifier whenever a drift is reported.

**Reference:** Cardoso, D. O., and Galeno, R. (2023). *GreedyKS: Online Kolmogorov-Smirnov test with constant memory*. Journal of Computational Science, 71, 102057. <doi:10.1016/j.jocs.2023.102057>

## Learning goal

This example shows how to plug `DfrGreedyks` into `AdpRetrain` for adaptive online classification:

1. load the built-in stream `st_drift_examples()["uv_vct_real_drift"]`;
2. split the stream into sequential batches;
3. wrap a decision tree classifier and `DfrGreedyks` inside `AdpRetrain`;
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
df = st_drift_examples["uv_vct_real_drift"].copy()
features = ["serie"]
target = "target"
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())
```


```
# Partition the stream into sequential batches of 50 observations.
batch_size = 50

model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=1),
    drift_method=ph.DfrGreedyks(cdf="norm", reference_size=100, m=50, alpha=0.05, target_feat="serie"),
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
       batch  tp  fp  tn  fn  drifted  accuracy  precision  recall        f1
    0      1   0   0   0   0    False       NaN        NaN     NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN     NaN       NaN
    2      3  28   0  22   0    False      1.00   1.000000     1.0  1.000000
    3      4  24   0  26   0    False      1.00   1.000000     1.0  1.000000
    4      5  32   0  18   0    False      1.00   1.000000     1.0  1.000000
    5      6   0   0  27  23     True      0.54        NaN     0.0       NaN
    6      7   0   0   0   0    False       NaN        NaN     NaN       NaN
    7      8  27   2  21   0    False      0.96   0.931034     1.0  0.964286
    8      9  28   0  22   0    False      1.00   1.000000     1.0  1.000000
    9     10  32   1  17   0    False      0.98   0.969697     1.0  0.984615



```
# Compute overall online classification metrics.
s = sim.summary
print(f"Precision={s['precision']:.3f} Recall={s['recall']:.3f} F1={s['f1']:.3f} Accuracy={s['accuracy']:.3f}")
```

    Precision=0.983 Recall=0.881 F1=0.929 Accuracy=0.926



```
# Plot the stream and mark the batches where drift triggered retraining.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.xlabel("Observation")
plt.ylabel("serie")
plt.title("DfrGreedyks online prediction")
plt.axvline(250, color="blue", linestyle="--")
for b in sim.drifts:
    plt.axvline(b * batch_size, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_greedyks/output_7_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:16:09.910428

