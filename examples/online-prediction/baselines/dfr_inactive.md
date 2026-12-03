# Inactive Baseline Example

`DfrInactive` is a dummy detector that never reports a drift. Wrapped in `AdpRetrain`, it gives a model that is trained once, after the warmup, and never retrained.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. <doi:10.1145/2523813>

## Learning goal

This example is the lower baseline of the online prediction walkthroughs: compare its metrics with those of a real detector to measure what drift detection adds.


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
# Plot the stream, coloured by the target.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df["target"], "red", "black"))
plt.show()
```


    
![png](fig/dfr_inactive/output_4_0.png)
    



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
    drift_method=ph.DfrInactive(),  # Never reports a drift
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


```
# Print the results of each batch and the batches where a drift was reported.
print(results)
```

       batch  tp  fp  tn  fn  drifted  accuracy  precision  recall   f1
    0      1   0   0   0   0    False       NaN        NaN     NaN  NaN
    1      2   0   0   0   0    False       NaN        NaN     NaN  NaN
    2      3  28   0  22   0    False      1.00        1.0     1.0  1.0
    3      4  24   0  26   0    False      1.00        1.0     1.0  1.0
    4      5  32   0  18   0    False      1.00        1.0     1.0  1.0
    5      6   0   0  27  23    False      0.54        NaN     0.0  NaN
    6      7   0   0  30  20    False      0.60        NaN     0.0  NaN
    7      8   0   0  23  27    False      0.46        NaN     0.0  NaN
    8      9   0   0  22  28    False      0.44        NaN     0.0  NaN
    9     10   0   0  18  32    False      0.36        NaN     0.0  NaN



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 1.0 Recall 0.3925233644859813 F1 0.5637583892617449 Accuracy 0.675



```
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_inactive/output_9_0.png)
    

