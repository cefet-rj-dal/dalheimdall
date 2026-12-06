# Population Stability Index (PSI) Example

`dfr_psi` computes the Population Stability Index per feature over quantile bins of a baseline reference window and flags **virtual concept drift** when any feature's PSI exceeds `threshold` (commonly `0.1` for moderate drift and `0.25` for major drift).

**Reference:** Kurian, F., and Allali, J. (2024). *Population Stability Index for monitoring model inputs*. Journal of Data, Information and Management.

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. PSI is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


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
# Plot the features monitored by PSI.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_psi/output_6_0.png)
    



    
![png](fig/dfr_psi/output_6_1.png)
    



```
# Instantiate the PSI detector.
# Use the first 200 rows as reference and windows of 50 rows.
model = ph.dfr_psi(n_reference=200, window_size=50, threshold=0.5)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where PSI detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    299  299   True  drift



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


    
![png](fig/dfr_psi/output_10_0.png)
    



    
![png](fig/dfr_psi/output_10_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by PSI.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_psi/output_13_0.png)
    



    
![png](fig/dfr_psi/output_13_1.png)
    



```
# Instantiate the PSI detector.
# Use the first 200 rows as reference and windows of 50 rows.
model = ph.dfr_psi(n_reference=200, window_size=50, threshold=0.5)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where PSI detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    299  299   True  drift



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


    
![png](fig/dfr_psi/output_17_0.png)
    



    
![png](fig/dfr_psi/output_17_1.png)
    

