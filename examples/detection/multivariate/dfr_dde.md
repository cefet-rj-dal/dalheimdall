# Domino Drift Effect (DDE) Example

`dfr_dde` monitors a subset of features in a multivariate stream and uses a correlation-based domino curve to estimate the drift probability of the unmonitored features. Because it monitors input distributions, it targets **virtual concept drift**.

**Reference:** Szűcs, G., and Németh, M. (2025). *Domino drift effect approach for probability estimation of feature drift in high-dimensional data*. Knowledge and Information Systems, 67, 4597-4621. <doi:10.1007/s10115-025-02362-0>

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. DDE is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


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
# Plot the features monitored by DDE.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_dde/output_6_0.png)
    



    
![png](fig/dfr_dde/output_6_1.png)
    



```
# Instantiate the DDE detector.
# Compare windows of 50 rows with the Kolmogorov-Smirnov test every 10 rows.
model = ph.dfr_dde(test="ks", window_size=50, monitoring_step=10, seed=1)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where DDE detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    294  294   True  drift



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


    
![png](fig/dfr_dde/output_10_0.png)
    



    
![png](fig/dfr_dde/output_10_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by DDE.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_dde/output_13_0.png)
    



    
![png](fig/dfr_dde/output_13_1.png)
    



```
# Instantiate the DDE detector.
# Compare windows of 50 rows with the Kolmogorov-Smirnov test every 10 rows.
model = ph.dfr_dde(test="ks", window_size=50, monitoring_step=10, seed=1)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where DDE detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    314  314   True  drift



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


    
![png](fig/dfr_dde/output_17_0.png)
    



    
![png](fig/dfr_dde/output_17_1.png)
    

