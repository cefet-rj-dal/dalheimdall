# KLDIST Example

This detector compares historical and recent windows through the Kullback-Leibler divergence. It is a direct way to monitor whether the observed distribution itself is changing over time.

In this example, KLDIST is used for **virtual concept drift** detection.

**Reference:** Kullback, S., and Leibler, R. A. (1951). *On information and sufficiency*. The Annals of Mathematical Statistics, 22(1), 79-86. <doi:10.1214/aoms/1177729694>

## Learning goal

This example is useful for users who want a distribution-comparison detector with a simple streaming interface.


```
# Load dalheimdall and the example data stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```


```
# Fix the seed to keep the example reproducible.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the univariate stream monitored in this walkthrough.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```


```
# Plot the monitored numeric signal before detection.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()
```


    
![png](fig/dfr_kldist/output_4_0.png)
    



```
# Instantiate the KL-divergence-based detector.
model = ph.DfrKldist(window_size=100, threshold=0.10)
```


```
# Update the detector sequentially and store drift alarms.
sim = ph.StreamDetection(model).fit(serie[["serie"]])
detection = sim.events
```


```
# Print the points where KLDIST detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    144  144   True  drift
    244  244   True  drift
    344  344   True  drift
    444  444   True  drift



```
# Overlay the detected drifts on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_kldist/output_8_0.png)
    

