# WWAggr (Window Wasserstein Aggregation) Online Prediction Example

`dfr_wwaggr` aggregates the calibrated change-point scores of an ensemble of deep change-point detectors (`cpd_ensemble_fit()` + `cpd_calibrate()`) using window Wasserstein distance (or MMD / summary statistics) and raises an alarm when the aggregated score exceeds `threshold`. In this online prediction workflow, `dfr_wwaggr` is plugged into `AdpRetrain` to monitor **virtual concept drift (multivariate)** and retrain the classifier whenever a drift is reported.

**Reference:** Stepikin, A., Romanenkova, E., and Zaytsev, A. (2025). *WWAggr: A window Wasserstein-based aggregation for ensemble change point detection*. 2025 IEEE International Conference on Data Mining (ICDM), 1535-1544. <doi:10.1109/ICDM65498.2025.00163>

## Learning goal

This example is a compact template for online prediction with multivariate drift monitoring with dalheimdall. WWAggr is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`). The detector monitors both features jointly. With these settings, WWAggr detects both shifts right after observation 250.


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

## Train the change-point model

WWAggr learns from labelled example sequences, so it is trained once before the simulation. The training sequences are simulated and **standardized** (mean 0, standard deviation 1): the detector standardizes the normalized features it receives from `AdpRetrain` with the statistics of a reference period (`reference_size`), collected again after every drift so that the new regime becomes the new normal. A share of the sequences contains a generic change (a mean shift or a larger spread) at a random position; the rest are stationary, which keeps the model from raising alarms just because time passes.


```
# Simulate standardized training sequences of 32 observations with two features.
# A share p_change of them contains a change at a random position: a mean shift of
# 3 to 6 standard deviations or a 2- to 3-fold larger spread. Labels mark the
# observations after the change.
def make_sequences(n, seq_len=32, p_change=0.2):
    x = rng.standard_normal((n, seq_len, 2))
    labels = np.zeros((n, seq_len))
    for i in np.flatnonzero(rng.uniform(size=n) < p_change):
        change = rng.integers(1, seq_len)
        if rng.uniform() < 0.5:
            x[i, change:] += rng.choice([-1, 1]) * rng.uniform(3, 6)
        else:
            x[i, change:] *= rng.uniform(2, 3)
        labels[i, change:] = 1
    return x, labels


train_x, train_labels = make_sequences(400)
```


```
# Train an ensemble of 3 change-point models and calibrate their scores.
ensemble = ph.cpd_ensemble_fit(train_x, train_labels, model="bce", n_models=3, epochs=10, learning_rate=0.01, seed=seed)
ensemble = ph.cpd_calibrate(ensemble, train_x, train_labels)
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


    
![png](fig/dfr_wwaggr/output_9_0.png)
    



    
![png](fig/dfr_wwaggr/output_9_1.png)
    



```
# Instantiate the WWAggr detector.
# The first 30 rows after each reset form the reference used to standardize the stream,
# the scores are compared over windows of 2 rows, and the members restart every 32 rows.
drifter = ph.dfr_wwaggr(ensemble, window_size=2, threshold=0.5, horizon=32, reference_size=30)

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaKnn(target, slevels, k=1),  # 1-nearest-neighbour classifier (same predictions in R and Python)
    drift_method=drifter,  # Using the WWAggr detector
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
# Print the results of each batch and the batches where a drift was reported.
print(results)
```

       batch  tp  fp  tn  fn  drifted  accuracy  precision    recall        f1
    0      1   0   0   0   0    False       NaN        NaN       NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN       NaN       NaN
    2      3  25   3  19   3    False      0.88   0.892857  0.892857  0.892857
    3      4  25   2  21   2    False      0.92   0.925926  0.925926  0.925926
    4      5  21   3  26   0    False      0.94   0.875000  1.000000  0.933333
    5      6  25  25   0   0     True      0.50   0.500000  1.000000  0.666667
    6      7   0   0   0   0    False       NaN        NaN       NaN       NaN
    7      8  20   0  23   7    False      0.86   1.000000  0.740741  0.851064
    8      9  26   2  21   1    False      0.94   0.928571  0.962963  0.945455
    9     10  20   4  23   3    False      0.86   0.833333  0.869565  0.851064



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.8059701492537313 Recall 0.9101123595505618 F1 0.8548812664907652 Accuracy 0.8428571428571429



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


    
![png](fig/dfr_wwaggr/output_14_0.png)
    



    
![png](fig/dfr_wwaggr/output_14_1.png)
    



```
# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
```

    Missing predictions: 150 of 500 (30%)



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


    
![png](fig/dfr_wwaggr/output_16_0.png)
    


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


    
![png](fig/dfr_wwaggr/output_19_0.png)
    



    
![png](fig/dfr_wwaggr/output_19_1.png)
    



```
# Instantiate the WWAggr detector.
# The first 30 rows after each reset form the reference used to standardize the stream,
# the scores are compared over windows of 2 rows, and the members restart every 32 rows.
drifter = ph.dfr_wwaggr(ensemble, window_size=2, threshold=0.5, horizon=32, reference_size=30)

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaKnn(target, slevels, k=1),  # 1-nearest-neighbour classifier (same predictions in R and Python)
    drift_method=drifter,  # Using the WWAggr detector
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
# Print the results of each batch and the batches where a drift was reported.
print(results)
```

       batch  tp  fp  tn  fn  drifted  accuracy  precision    recall        f1
    0      1   0   0   0   0    False       NaN        NaN       NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN       NaN       NaN
    2      3  25   3  19   3    False      0.88   0.892857  0.892857  0.892857
    3      4  25   2  21   2    False      0.92   0.925926  0.925926  0.925926
    4      5  21   3  26   0    False      0.94   0.875000  1.000000  0.933333
    5      6  12  11  14  13     True      0.52   0.521739  0.480000  0.500000
    6      7   0   0   0   0    False       NaN        NaN       NaN       NaN
    7      8  17   9  14  10    False      0.62   0.653846  0.629630  0.641509
    8      9  11  13  10  16    False      0.42   0.458333  0.407407  0.431373
    9     10   9  16  11  14    False      0.40   0.360000  0.391304  0.375000



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.6779661016949152 Recall 0.6741573033707865 F1 0.676056338028169 Accuracy 0.6714285714285714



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


    
![png](fig/dfr_wwaggr/output_24_0.png)
    



    
![png](fig/dfr_wwaggr/output_24_1.png)
    



```
# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
```

    Missing predictions: 150 of 500 (30%)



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


    
![png](fig/dfr_wwaggr/output_26_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-06 16:43:24.482364

