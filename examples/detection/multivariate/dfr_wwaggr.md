# WWAggr (Window Wasserstein Aggregation) Example

`dfr_wwaggr` aggregates the calibrated change-point scores of an ensemble of deep change-point detectors (`cpd_ensemble_fit()` + `cpd_calibrate()`) using window Wasserstein distance (or MMD / summary statistics) and raises an alarm when the aggregated score exceeds `threshold`. It detects **virtual concept drift**.

**Reference:** Stepikin, A., Romanenkova, E., and Zaytsev, A. (2025). *WWAggr: A window Wasserstein-based aggregation for ensemble change point detection*. 2025 IEEE International Conference on Data Mining (ICDM), 1535-1544. <doi:10.1109/ICDM65498.2025.00163>

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. WWAggr is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


```
# Load dalheimdall and the built-in synthetic data streams.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```


```
# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the synthetic streams and choose the monitored features.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]
```

## Train the change-point model

WWAggr learns from labelled example sequences, so it is trained once before monitoring. The training sequences are simulated and **standardized** (mean 0, standard deviation 1): the detector standardizes the stream with the statistics of a reference period (`reference_size`), collected again after every drift so that the new regime becomes the new normal. A share of the sequences contains a generic change (a mean shift or a larger spread) at a random position; the rest are stationary, which keeps the model from raising alarms just because time passes.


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
# Load the stream with a mean shift.
data = st_drift_examples["mv_vct_real_drift"].copy()
```


```
# Plot the features monitored by WWAggr.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_wwaggr/output_9_0.png)
    



    
![png](fig/dfr_wwaggr/output_9_1.png)
    



```
# Instantiate the WWAggr detector.
# The first 30 rows after each reset form the reference used to standardize the stream,
# the scores are compared over windows of 2 rows, and the members restart every 32 rows.
model = ph.dfr_wwaggr(ensemble, window_size=2, threshold=0.5, horizon=32, reference_size=30)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where WWAggr detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    252  252   True  drift



```
# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()
```


    
![png](fig/dfr_wwaggr/output_13_0.png)
    



    
![png](fig/dfr_wwaggr/output_13_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by WWAggr.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_wwaggr/output_16_0.png)
    



    
![png](fig/dfr_wwaggr/output_16_1.png)
    



```
# Instantiate the WWAggr detector.
# The first 30 rows after each reset form the reference used to standardize the stream,
# the scores are compared over windows of 2 rows, and the members restart every 32 rows.
model = ph.dfr_wwaggr(ensemble, window_size=2, threshold=0.5, horizon=32, reference_size=30)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where WWAggr detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    290  290   True  drift



```
# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()
```


    
![png](fig/dfr_wwaggr/output_20_0.png)
    



    
![png](fig/dfr_wwaggr/output_20_1.png)
    

