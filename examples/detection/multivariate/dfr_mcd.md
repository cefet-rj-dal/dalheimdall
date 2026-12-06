# Maximum Concept Discrepancy (MCD-DD) Example

`dfr_mcd` trains a contrastive set encoder over sample sets drawn from sub-windows and signals **virtual concept drift** when the Maximum Concept Discrepancy (MCD) between consecutive sub-window concepts exceeds a learned quantile threshold.

**Reference:** Wan, K., Liang, Y., and Yoon, S. (2024). *Online drift detection with maximum concept discrepancy*. Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 2924-2935. <doi:10.1145/3637528.3672016>

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. MCD is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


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
# Plot the features monitored by MCD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_mcd/output_6_0.png)
    



    
![png](fig/dfr_mcd/output_6_1.png)
    



```
# Instantiate the MCD detector.
# Learn concepts from sub-windows of a 200-row window with a small set encoder.
model = ph.dfr_mcd(window_size=200, n_sub=10, m=10, k=6, hidden_size=16, output_size=16, seed=1)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where MCD detected drift.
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


    
![png](fig/dfr_mcd/output_10_0.png)
    



    
![png](fig/dfr_mcd/output_10_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by MCD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_mcd/output_13_0.png)
    



    
![png](fig/dfr_mcd/output_13_1.png)
    



```
# Instantiate the MCD detector.
# Learn concepts from sub-windows of a 200-row window with a small set encoder.
model = ph.dfr_mcd(window_size=200, n_sub=10, m=10, k=6, hidden_size=16, output_size=16, seed=1)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where MCD detected drift.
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


    
![png](fig/dfr_mcd/output_17_0.png)
    



    
![png](fig/dfr_mcd/output_17_1.png)
    

