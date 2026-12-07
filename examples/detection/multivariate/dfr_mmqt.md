# Multimodal QuantTree (MMQT) Example

`dfr_mmqt` fits one QuantTree histogram per modality discovered via k-means on initial training batches, then tests each incoming batch against its closest modality. It targets **virtual concept drift** in multimodal batch streams.

**Reference:** Stucchi, D., Carrera, D., and Boracchi, G. (2023). *Kernel-Based and QuantTree Multimodal Change Detection in Data Streams*. IEEE Transactions on Neural Networks and Learning Systems. <doi:10.1109/TNNLS.2022.3176731>

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. MMQT is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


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
# Plot the features monitored by MMQT.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_mmqt/output_6_0.png)
    



    
![png](fig/dfr_mmqt/output_6_1.png)
    



```
# Instantiate the MMQT detector.
# Train on the first 9 batches of 25 rows and test each following batch.
model = ph.dfr_mmqt(nu=25, n_train_batches=9, bins=4, n_repeats=2, n_sim=500, seed=1)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where MMQT detected drift.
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


    
![png](fig/dfr_mmqt/output_10_0.png)
    



    
![png](fig/dfr_mmqt/output_10_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by MMQT.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_mmqt/output_13_0.png)
    



    
![png](fig/dfr_mmqt/output_13_1.png)
    



```
# Instantiate the MMQT detector.
# Train on the first 9 batches of 25 rows and test each following batch.
model = ph.dfr_mmqt(nu=25, n_train_batches=9, bins=4, n_repeats=2, n_sim=500, seed=1)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where MMQT detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    324  324   True  drift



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


    
![png](fig/dfr_mmqt/output_17_0.png)
    



    
![png](fig/dfr_mmqt/output_17_1.png)
    

