# Passive Baseline Example

`dfr_passive` is a dummy detector that reports a drift on every observation. Wrapped in `AdpRetrain`, it gives a model that discards its data and is retrained on every batch, which is a passive (blind) adaptation strategy.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. <doi:10.1145/2523813>

## Learning goal

This example is the passive-adaptation baseline of the online prediction walkthroughs: compare its metrics with those of a real detector to see whether reacting only to detected drifts pays off. The passive baseline is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


```
# Load pydaltoolbox, dalheimdall and the built-in synthetic data streams.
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
# Load the synthetic streams and define the features, the target and the simulation parameters.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]
target = "target"

# Model threshold
th = 0.5

# Simulation parameters
batch_size = 50
warmup_size = batch_size * 2
```

## Mean shift (`mv_vct_real_drift`)

Both features shift their mean by +15 at observation 250.


```
# Load the stream with a mean shift and force the target as a factor.
df = st_drift_examples["mv_vct_real_drift"].copy()
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())
```


```
# Plot the features, coloured by the target.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_passive/output_6_0.png)
    



    
![png](fig/dfr_passive/output_6_1.png)
    



```
# Instantiate the passive baseline.
# It reports a drift on every batch.
drifter = ph.dfr_passive()

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaKnn(target, slevels, k=1),  # 1-nearest-neighbour classifier (same predictions in R and Python)
    drift_method=drifter,  # Using the passive baseline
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

       batch  tp  fp  tn  fn  drifted  accuracy  precision    recall        f1
    0      1   0   0   0   0    False       NaN        NaN       NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN       NaN       NaN
    2      3  25   3  19   3     True      0.88   0.892857  0.892857  0.892857
    3      4   0   0   0   0    False       NaN        NaN       NaN       NaN
    4      5  20   2  27   1     True      0.94   0.909091  0.952381  0.930233
    5      6   0   0   0   0    False       NaN        NaN       NaN       NaN
    6      7  14   5  30   1     True      0.88   0.736842  0.933333  0.823529
    7      8   0   0   0   0    False       NaN        NaN       NaN       NaN
    8      9  25   3  20   2     True      0.90   0.892857  0.925926  0.909091
    9     10   0   0   0   0    False       NaN        NaN       NaN       NaN



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.865979381443299 Recall 0.9230769230769231 F1 0.8936170212765957 Accuracy 0.9



```
# Show the detected drifts over each feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.axvline(250, color="blue", linestyle="--")
    for drift_index in sim.drifts:
        plt.axvline(drift_index * batch_size, color="red", linestyle=":")
    plt.show()
```


    
![png](fig/dfr_passive/output_11_0.png)
    



    
![png](fig/dfr_passive/output_11_1.png)
    



```
# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
```

    Missing predictions: 300 of 500 (60%)



```
# Plot the classification performance over time (accuracy of each batch). Grey areas are
# batches with missing predictions; dotted red lines mark the detected drifts (retraining).
plt.figure(figsize=(8, 4))
plt.plot(results["batch"] * batch_size, results["accuracy"], color="black", marker="o")
for b in results.loc[missing > 0, "batch"]:
    plt.axvspan((b - 1) * batch_size, b * batch_size, color="grey", alpha=0.3, linewidth=0)
plt.title(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
plt.xlabel("Observation")
plt.ylabel("Batch accuracy")
plt.ylim(0, 1.05)
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle=":")
plt.show()
```


    
![png](fig/dfr_passive/output_13_0.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift and force the target as a factor.
df = st_drift_examples["mv_vdp_real_drift"].copy()
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())
```


```
# Plot the features, coloured by the target.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_passive/output_16_0.png)
    



    
![png](fig/dfr_passive/output_16_1.png)
    



```
# Instantiate the passive baseline.
# It reports a drift on every batch.
drifter = ph.dfr_passive()

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaKnn(target, slevels, k=1),  # 1-nearest-neighbour classifier (same predictions in R and Python)
    drift_method=drifter,  # Using the passive baseline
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

       batch  tp  fp  tn  fn  drifted  accuracy  precision    recall        f1
    0      1   0   0   0   0    False       NaN        NaN       NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN       NaN       NaN
    2      3  25   3  19   3     True      0.88   0.892857  0.892857  0.892857
    3      4   0   0   0   0    False       NaN        NaN       NaN       NaN
    4      5  20   2  27   1     True      0.94   0.909091  0.952381  0.930233
    5      6   0   0   0   0    False       NaN        NaN       NaN       NaN
    6      7   9  22  13   6     True      0.44   0.290323  0.600000  0.391304
    7      8   0   0   0   0    False       NaN        NaN       NaN       NaN
    8      9  11  17   6  16     True      0.34   0.392857  0.407407  0.400000
    9     10   0   0   0   0    False       NaN        NaN       NaN       NaN



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.5963302752293578 Recall 0.7142857142857143 F1 0.65 Accuracy 0.65



```
# Show the detected drifts over each feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.axvline(250, color="blue", linestyle="--")
    for drift_index in sim.drifts:
        plt.axvline(drift_index * batch_size, color="red", linestyle=":")
    plt.show()
```


    
![png](fig/dfr_passive/output_21_0.png)
    



    
![png](fig/dfr_passive/output_21_1.png)
    



```
# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
```

    Missing predictions: 300 of 500 (60%)



```
# Plot the classification performance over time (accuracy of each batch). Grey areas are
# batches with missing predictions; dotted red lines mark the detected drifts (retraining).
plt.figure(figsize=(8, 4))
plt.plot(results["batch"] * batch_size, results["accuracy"], color="black", marker="o")
for b in results.loc[missing > 0, "batch"]:
    plt.axvspan((b - 1) * batch_size, b * batch_size, color="grey", alpha=0.3, linewidth=0)
plt.title(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
plt.xlabel("Observation")
plt.ylabel("Batch accuracy")
plt.ylim(0, 1.05)
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle=":")
plt.show()
```


    
![png](fig/dfr_passive/output_23_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-06 16:41:42.818693

