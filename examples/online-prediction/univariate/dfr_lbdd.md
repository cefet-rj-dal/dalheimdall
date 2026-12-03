# LBDD Example

LBDD compares the variability of historical and recent windows using Levene's test. It is useful when the most relevant change is not the average level of the signal, but its dispersion.

In this example, LBDD is used for **virtual concept drift** detection.

**Reference:** Giusti, L., Carvalho, L., Gomes, A. T., Coutinho, R., Soares, J., and Ogasawara, E. (2021). *Analysing flight delay under concept drift*. Evolving Systems. <doi:10.1007/s12530-021-09415-z>

## Learning goal

This example is a compact template for online prediction with distribution-based dispersion drift monitoring with dalheimdall.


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
df = st_drift_examples["uv_vdp_real_drift"].copy()
```


```
# Plot the binary stream monitored by ADWIN.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df["target"], "red", "black"))
plt.show()
```


    
![png](fig/dfr_lbdd/output_4_0.png)
    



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
    drift_method=ph.DfrLbdd(target_feat="serie", alpha=0.05, window_size=100),  # Using LBDD
    norm_class=ph.NrmMemory(norm_class=dal.ZScore()),  # Normalization with Z-Score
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



```
# Print the positions where DDM detected drift.
print(results)
```

       batch  tp  fp  tn  fn  drifted  accuracy  precision  recall   f1
    0      1   0   0   0   0    False       NaN        NaN     NaN  NaN
    1      2   0   0   0   0    False       NaN        NaN     NaN  NaN
    2      3  22   0  28   0    False       1.0        1.0     1.0  1.0
    3      4  26   0  24   0    False       1.0        1.0     1.0  1.0
    4      5  18   0  32   0    False       1.0        1.0     1.0  1.0
    5      6   0  28   0  22     True       0.0        0.0     0.0  NaN
    6      7   0   0   0   0    False       NaN        NaN     NaN  NaN
    7      8  24   0  26   0    False       1.0        1.0     1.0  1.0
    8      9  29   0  21   0    False       1.0        1.0     1.0  1.0
    9     10  27   0  23   0    False       1.0        1.0     1.0  1.0



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.8390804597701149 Recall 0.8690476190476191 F1 0.8538011695906432 Accuracy 0.8571428571428571



```
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_lbdd/output_9_0.png)
    

