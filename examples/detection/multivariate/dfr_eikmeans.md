# EI-kMeans Example

`dfr_eikmeans` partitions the feature space using equal-intensity k-means clusters learned on an initial training window and tests each subsequent window against the reference histogram with Pearson's chi-square test. It detects **virtual concept drift** in multivariate streams.

**Reference:** Liu, A., Lu, J., and Zhang, G. (2021). *Concept drift detection via equal intensity k-means space partitioning*. IEEE Transactions on Cybernetics, 51(6), 3198-3211. <doi:10.1109/TCYB.2020.2983962>

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. EI-kMeans is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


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
# Plot the features monitored by EI-kMeans.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_eikmeans/output_6_0.png)
    



    
![png](fig/dfr_eikmeans/output_6_1.png)
    



```
# Instantiate the EI-kMeans detector.
# Learn 4 equal-intensity clusters on the first 200 rows; test windows of 25 rows.
model = ph.dfr_eikmeans(n_train=200, window_size=25, k=4, min_points=5)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where EI-kMeans detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    274  274   True  drift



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


    
![png](fig/dfr_eikmeans/output_10_0.png)
    



    
![png](fig/dfr_eikmeans/output_10_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by EI-kMeans.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_eikmeans/output_13_0.png)
    



    
![png](fig/dfr_eikmeans/output_13_1.png)
    



```
# Instantiate the EI-kMeans detector.
# Learn 4 equal-intensity clusters on the first 200 rows; test windows of 25 rows.
model = ph.dfr_eikmeans(n_train=200, window_size=25, k=4, min_points=5)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where EI-kMeans detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    274  274   True  drift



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


    
![png](fig/dfr_eikmeans/output_17_0.png)
    



    
![png](fig/dfr_eikmeans/output_17_1.png)
    

