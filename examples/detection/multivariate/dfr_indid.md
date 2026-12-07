# InDiD (Instant Disorder Detection) Example

`dfr_indid` wraps a sequence-to-sequence LSTM model trained with the InDiD (or BCE) loss (`indid()`) to output the probability of a change point at every step of an incoming stream. It detects **virtual concept drift**.

**Reference:** Romanenkova, E., Stepikin, A., Morozov, M., and Zaytsev, A. (2022). *InDiD: Instant disorder detection via a principled neural network*. Proceedings of the 30th ACM International Conference on Multimedia, 3152-3162. <doi:10.1145/3503161.3548182>

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. InDiD is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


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

InDiD learns from labelled example sequences, so it is trained once before monitoring. The training sequences are simulated and **standardized** (mean 0, standard deviation 1): the detector standardizes the stream with the statistics of a reference period (`reference_size`), collected again after every drift so that the new regime becomes the new normal. A share of the sequences contains a generic change (a mean shift or a larger spread) at a random position; the rest are stationary, which keeps the model from raising alarms just because time passes.


```
# Simulate standardized training sequences of 32 observations with two features.
# A share p_change of them contains a change at a random position: a mean shift of
# 3 to 6 standard deviations or a 2- to 3-fold larger spread. Labels mark the
# observations after the change.
def make_sequences(n, seq_len=32, p_change=0.3):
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
# Train the InDiD model, a small LSTM that outputs the probability of a change at each step.
indid_model = ph.indid(train_x, train_labels, hidden_size=8, learning_rate=0.02, epochs=100, seed=seed)
```

## Mean shift (`mv_vct_real_drift`)

Both features shift their mean by +15 at observation 250.


```
# Load the stream with a mean shift.
data = st_drift_examples["mv_vct_real_drift"].copy()
```


```
# Plot the features monitored by InDiD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_indid/output_9_0.png)
    



    
![png](fig/dfr_indid/output_9_1.png)
    



```
# Instantiate the InDiD detector.
# The first 30 rows after each reset form the reference used to standardize the stream,
# and the LSTM state restarts every 32 rows, the length of the training sequences.
model = ph.dfr_indid(indid_model, threshold=0.8, horizon=32, reference_size=30)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where InDiD detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    250  250   True  drift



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


    
![png](fig/dfr_indid/output_13_0.png)
    



    
![png](fig/dfr_indid/output_13_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by InDiD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_indid/output_16_0.png)
    



    
![png](fig/dfr_indid/output_16_1.png)
    



```
# Instantiate the InDiD detector.
# The first 30 rows after each reset form the reference used to standardize the stream,
# and the LSTM state restarts every 32 rows, the length of the training sequences.
model = ph.dfr_indid(indid_model, threshold=0.8, horizon=32, reference_size=30)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where InDiD detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    256  256   True  drift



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


    
![png](fig/dfr_indid/output_20_0.png)
    



    
![png](fig/dfr_indid/output_20_1.png)
    

