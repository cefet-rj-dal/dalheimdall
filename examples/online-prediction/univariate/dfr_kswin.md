# KSWIN Example

KSWIN applies a Kolmogorov-Smirnov test between a recent window and a reference sample from older observations. It is a practical detector when you want to identify changes in the distribution of a numeric stream.

In this example, KSWIN is used for **virtual concept drift** detection.

**Reference:** Raab, C., Heusinger, M., and Schleif, F.-M. (2020). *Reactive soft prototype computing for concept drift streams*. Neurocomputing, 416, 340-351. <doi:10.1016/j.neucom.2019.11.111>

## Learning goal

This example is a compact template for online prediction with distribution-based central-tendency drift monitoring with dalheimdall.


```
# Load dalheimdall and the built-in synthetic data stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```


```
# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the univariate stream and derive the binary monitored signal.
st_drift_examples = ph.datasets.st_drift_examples()
df = st_drift_examples["uv_vct_real_drift"].copy()
```


```
# Plot the binary stream monitored by ADWIN.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df["target"], "red", "black"))
plt.show()
```


    
![png](fig/dfr_kswin/output_4_0.png)
    



```
# Define features
features = ["serie"]

## Force Target as Factor
target = "target"
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())

# Model threshold
th = 0.5

# Simulation parameters
batch_size = 50
warmup_size = batch_size * 2
# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=seed),  # Decision Tree Classifier
    drift_method=ph.DfrKswin(target_feat="serie", window_size=100, stat_size=50, alpha=0.0001),  # Using KSWIN
    norm_class=ph.NrmMemory(norm_class=dal.MinMax()),  # Normalization with MinMax
    warmup_size=warmup_size,  # Warmup size used to train models
    incremental_memory=False,  # Do not force retrain in each batch
    class_balance="inactive",  # No class balancing
    target_uni_drifter=False,  # Uses each features individually
    active_warmup=False,  # Only trains when warmup_size rows are available
    verbose=True,  # Shows status messages
)
```


```
# Simulation
sim = ph.StreamPrediction(model, features=features, target=target, batch_size=batch_size, th=th).fit(df)
results = sim.results.drop(columns=["elapsed"])
```

    AdpRetrain detected a drift, discarding old data
    AdpRetrain detected a drift, discarding old data
    AdpRetrain detected a drift, discarding old data



```
# Print the positions where DDM detected drift.
print(results)
```

       batch  tp  fp  tn  fn  drifted  accuracy  precision  recall        f1
    0      1   0   0   0   0    False       NaN        NaN     NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN     NaN       NaN
    2      3  28   0  22   0    False      1.00   1.000000     1.0  1.000000
    3      4  24   0  26   0    False      1.00   1.000000     1.0  1.000000
    4      5  32   0  18   0    False      1.00   1.000000     1.0  1.000000
    5      6   0   0  27  23     True      0.54        NaN     0.0       NaN
    6      7   0   0   0   0    False       NaN        NaN     NaN       NaN
    7      8  27   2  21   0     True      0.96   0.931034     1.0  0.964286
    8      9   0   0   0   0    False       NaN        NaN     NaN       NaN
    9     10  32   0  18   0     True      1.00   1.000000     1.0  1.000000



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.9862068965517241 Recall 0.8614457831325302 F1 0.9196141479099679 Accuracy 0.9166666666666666



```
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_kswin/output_9_0.png)
    

