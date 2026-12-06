# Inactive Baseline Example

`DfrInactive` is a dummy detector that never reports a drift. Wrapped in `AdpRetrain`, it gives a model that is trained once, after the warmup, and never retrained.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. <doi:10.1145/2523813>

## Learning goal

This example is the lower baseline of the online prediction walkthroughs: compare its metrics with those of a real detector to measure what drift detection adds. The inactive baseline is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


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


    
![png](fig/dfr_inactive/output_6_0.png)
    



    
![png](fig/dfr_inactive/output_6_1.png)
    



```
# Instantiate the inactive baseline.
# It never reports a drift.
drifter = ph.DfrInactive()

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=seed),  # Decision Tree Classifier
    drift_method=drifter,  # Using the inactive baseline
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

       batch  tp  fp  tn  fn  drifted  accuracy  precision  recall        f1
    0      1   0   0   0   0    False       NaN        NaN     NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN     NaN       NaN
    2      3  28   3  19   0    False      0.94   0.903226     1.0  0.949153
    3      4  27   3  20   0    False      0.94   0.900000     1.0  0.947368
    4      5  21   4  25   0    False      0.92   0.840000     1.0  0.913043
    5      6  25  25   0   0    False      0.50   0.500000     1.0  0.666667
    6      7  15  35   0   0    False      0.30   0.300000     1.0  0.461538
    7      8  27  23   0   0    False      0.54   0.540000     1.0  0.701299
    8      9  27  23   0   0    False      0.54   0.540000     1.0  0.701299
    9     10  23  27   0   0    False      0.46   0.460000     1.0  0.630137



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.5744047619047619 Recall 1.0 F1 0.7296786389413988 Accuracy 0.6425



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


    
![png](fig/dfr_inactive/output_11_0.png)
    



    
![png](fig/dfr_inactive/output_11_1.png)
    


The model is never retrained, so no drift is marked.


```
# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
```

    Missing predictions: 100 of 500 (20%)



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


    
![png](fig/dfr_inactive/output_14_0.png)
    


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


    
![png](fig/dfr_inactive/output_17_0.png)
    



    
![png](fig/dfr_inactive/output_17_1.png)
    



```
# Instantiate the inactive baseline.
# It never reports a drift.
drifter = ph.DfrInactive()

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=seed),  # Decision Tree Classifier
    drift_method=drifter,  # Using the inactive baseline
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

       batch  tp  fp  tn  fn  drifted  accuracy  precision    recall        f1
    0      1   0   0   0   0    False       NaN        NaN       NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN       NaN       NaN
    2      3  28   3  19   0    False      0.94   0.903226  1.000000  0.949153
    3      4  27   3  20   0    False      0.94   0.900000  1.000000  0.947368
    4      5  21   4  25   0    False      0.92   0.840000  1.000000  0.913043
    5      6  11  12  13  14    False      0.48   0.478261  0.440000  0.458333
    6      7  10  18  17   5    False      0.54   0.357143  0.666667  0.465116
    7      8  18  10  13   9    False      0.62   0.642857  0.666667  0.654545
    8      9  19  15   8   8    False      0.54   0.558824  0.703704  0.622951
    9     10  17   8  19   6    False      0.72   0.680000  0.739130  0.708333



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.6741071428571429 Recall 0.7823834196891192 F1 0.7242206235011991 Accuracy 0.7125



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


    
![png](fig/dfr_inactive/output_22_0.png)
    



    
![png](fig/dfr_inactive/output_22_1.png)
    


The model is never retrained, so no drift is marked.


```
# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
```

    Missing predictions: 100 of 500 (20%)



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


    
![png](fig/dfr_inactive/output_25_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-04 07:49:48.760773

