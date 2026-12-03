# Passive Baseline Example

`DfrPassive` is a dummy detector that reports a drift on every observation. Wrapped in `AdpRetrain`, it gives a model that discards its data and is retrained on every batch, which is a passive (blind) adaptation strategy.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. <doi:10.1145/2523813>

## Learning goal

This example is the passive-adaptation baseline of the online prediction walkthroughs: compare its metrics with those of a real detector to see whether reacting only to detected drifts pays off.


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


    
![png](fig/dfr_passive/output_4_0.png)
    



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
    drift_method=ph.DfrPassive(),  # Reports a drift on every batch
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
    AdpRetrain detected a drift, discarding old data



```
# Print the results of each batch and the batches where a drift was reported.
print(results)
```

       batch  tp  fp  tn  fn  drifted  accuracy  precision  recall   f1
    0      1   0   0   0   0    False       NaN        NaN     NaN  NaN
    1      2   0   0   0   0    False       NaN        NaN     NaN  NaN
    2      3  28   0  22   0     True       1.0        1.0     1.0  1.0
    3      4   0   0   0   0    False       NaN        NaN     NaN  NaN
    4      5  32   0  18   0     True       1.0        1.0     1.0  1.0
    5      6   0   0   0   0    False       NaN        NaN     NaN  NaN
    6      7  20   0  30   0     True       1.0        1.0     1.0  1.0
    7      8   0   0   0   0    False       NaN        NaN     NaN  NaN
    8      9  28   0  22   0     True       1.0        1.0     1.0  1.0
    9     10   0   0   0   0    False       NaN        NaN     NaN  NaN



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 1.0 Recall 1.0 F1 1.0 Accuracy 1.0



```
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_passive/output_9_0.png)
    

