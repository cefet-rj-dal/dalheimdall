# AEDD Example

AEDD is an unsupervised multivariate detector based on autoencoder reconstruction error. The intuition is that if recent data become harder to reconstruct than historical data, the feature distribution may have changed.

In this example, AEDD is used on a multivariate stream, so the interpretation is **virtual concept drift**.

**Reference:** Kaminskyi, D., Li, B., and Muller, E. (2022). *Reconstruction-based unsupervised drift detection over multivariate streaming data*. IEEE ICDMW. <doi:10.1109/ICDMW58026.2022.00109>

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
from pydaltoolboxdp import AutoencEd
```


```
# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)

# The autoencoder trains with torch, so seed it too.
import torch
torch.manual_seed(seed)
```


```
# Load the univariate stream and derive the binary monitored signal.
st_drift_examples = ph.datasets.st_drift_examples()
df = st_drift_examples["mv_vct_real_drift"].copy()
```


```
# Plot the binary stream monitored by ADWIN.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie1"], s=10, c=np.where(df["target"], "red", "black"))
plt.show()
```


    
![png](fig/dfr_aedd/output_4_0.png)
    



```
# Define features
features = ["serie1", "serie2"]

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
    drift_method=ph.DfrAedd(
        encoding_size=1, ae_class=AutoencEd, criteria="psi", threshold=0.1,
        monitoring_step=batch_size),  # Using AEDD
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



```
# Print the positions where DDM detected drift.
print(results)
```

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
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.82 Recall 0.9213483146067416 F1 0.8677248677248677 Accuracy 0.8571428571428571



```
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie1"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_aedd/output_9_0.png)
    

