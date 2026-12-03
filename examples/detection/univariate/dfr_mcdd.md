# MCDD Example

MCDD compares historical and recent windows through statistical tests on their central tendency. It is useful when you want to detect shifts in the average behavior of the monitored signal.

In this example, MCDD is used for **virtual concept drift** detection.

**Reference:** Giusti, L., Carvalho, L., Gomes, A. T., Coutinho, R., Soares, J., and Ogasawara, E. (2021). *Analysing flight delay under concept drift*. Evolving Systems. <doi:10.1007/s12530-021-09415-z>

## Learning goal

This example demonstrates a mean-comparison workflow that fits the same streaming pattern used by the other dalheimdall detectors.


```
# Load dalheimdall and the synthetic stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```


```
# Fix the seed to keep the walkthrough reproducible.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the univariate series monitored in this example.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```


```
# Plot the monitored signal before running the detector.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()
```


    
![png](fig/dfr_mcdd/output_4_0.png)
    



```
# Instantiate the mean-comparison detector.
model = ph.DfrMcdd(target_feat="serie", window_size=100)
```


```
# Update the detector sequentially and collect the alarm positions.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```


```
# Print the detected drift points.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    224  224   True  drift
    331  331   True  drift
    431  431   True  drift



```
# Overlay the detected drifts on the original series.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_mcdd/output_8_0.png)
    

