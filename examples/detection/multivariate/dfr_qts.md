# Quadtree Spatial Mapping (QTS) Example

`dfr_qts` maps recent observations onto a quadtree over `[lower, upper]` and signals **virtual concept drift** when the tree occupancy (number of occupied leaves) shifts or its derivative changes significantly relative to a reference period.

**Reference:** Ramos, G., et al. (2024). *Quadtree Spatial Mapping for Unsupervised Concept Drift Detection*. European Symposium on Artificial Neural Networks (ESANN).

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. QTS is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


```
# Load dalheimdall and the built-in synthetic data streams.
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
# Plot the features monitored by QTS.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_qts/output_6_0.png)
    



    
![png](fig/dfr_qts/output_6_1.png)
    



```
# QTS maps observations onto the unit square [0, 1]^2, so rescale the features.
# For simplicity the scale is learned on the whole stream; in production, learn
# it on a reference period and apply it to the incoming data.
monitored = data[features].copy()
monitored[features] = dal.MinMax().fit(monitored).transform(monitored)
```


```
# Instantiate the QTS detector.
# Use the first 200 rows as reference and windows of 50 rows.
model = ph.dfr_qts(window_size=50, reference_size=200, height=3, recent=0.2)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(monitored)
detection = sim.events
```


```
# Print the positions where QTS detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    254  254   True  drift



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


    
![png](fig/dfr_qts/output_11_0.png)
    



    
![png](fig/dfr_qts/output_11_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by QTS.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_qts/output_14_0.png)
    



    
![png](fig/dfr_qts/output_14_1.png)
    



```
# QTS maps observations onto the unit square [0, 1]^2, so rescale the features.
# For simplicity the scale is learned on the whole stream; in production, learn
# it on a reference period and apply it to the incoming data.
monitored = data[features].copy()
monitored[features] = dal.MinMax().fit(monitored).transform(monitored)
```


```
# Instantiate the QTS detector.
# Use the first 200 rows as reference and windows of 50 rows.
model = ph.dfr_qts(window_size=50, reference_size=200, height=3, recent=0.2)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(monitored)
detection = sim.events
```


```
# Print the positions where QTS detected drift.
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


    
![png](fig/dfr_qts/output_19_0.png)
    



    
![png](fig/dfr_qts/output_19_1.png)
    

