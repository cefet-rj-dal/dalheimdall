# LLR2 (Bayesian Network Log-Likelihood Ratio) Example

`dfr_llr2` fits a semiparametric Bayesian network (`spbn()`) on an initial baseline and applies a chi-square test to the per-node log-likelihood ratio between a sliding window and a reference window. It detects **virtual concept drift** in multivariate streams, including changes in feature dependencies.

**Reference:** Sojo, L., Bielza, C., and Larrañaga, P. (2027). *LLR2: Unsupervised concept drift detection with semiparametric Bayesian networks*. Expert Systems with Applications.

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. LLR2 is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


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

## Mean shift (`mv_vct_real_drift`)

Both features shift their mean by +15 at observation 250.


```
# Load the stream with a mean shift.
data = st_drift_examples["mv_vct_real_drift"].copy()
```


```
# Plot the features monitored by LLR2.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_llr2/output_6_0.png)
    



    
![png](fig/dfr_llr2/output_6_1.png)
    



```
# Instantiate the LLR2 detector.
# Fit the Bayesian network on the first 200 rows; test windows of 25 rows every 10 rows.
model = ph.dfr_llr2(n_baseline=200, window_size=25, step=10)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where LLR2 detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    259  259   True  drift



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


    
![png](fig/dfr_llr2/output_10_0.png)
    



    
![png](fig/dfr_llr2/output_10_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by LLR2.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_llr2/output_13_0.png)
    



    
![png](fig/dfr_llr2/output_13_1.png)
    



```
# Instantiate the LLR2 detector.
# Fit the Bayesian network on the first 200 rows; test windows of 25 rows every 10 rows.
model = ph.dfr_llr2(n_baseline=200, window_size=25, step=10)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where LLR2 detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    269  269   True  drift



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


    
![png](fig/dfr_llr2/output_17_0.png)
    



    
![png](fig/dfr_llr2/output_17_1.png)
    

