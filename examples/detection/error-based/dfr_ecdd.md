# ECDD Example

ECDD adapts an EWMA control chart to concept drift detection by smoothing the online error stream and checking whether it departs from its expected range. Because it monitors performance-related signals, it is aimed at **real concept drift**.

**Reference:** Ross, G. J., Adams, N. M., Tasoulis, D. K., and Hand, D. J. (2012). *Exponentially weighted moving average charts for detecting concept drift*. Pattern Recognition Letters, 33(2), 191-198. <doi:10.1016/j.patrec.2011.08.019>

## Learning goal

This example is useful if you want to learn how a smoother, control-chart-style detector can be used inside the standard dalheimdall streaming loop.


```
# Load dalheimdall and the synthetic example stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```


```
# Fix the seed for reproducibility.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the stream and derive the binary monitored signal.
st_drift_examples = ph.datasets.st_drift_examples()
data = st_drift_examples["uv_virtual_drift"].copy()
data["prediction"] = st_drift_examples["uv_virtual_drift"]["serie"] > 4
```


```
# Plot the binary stream that ECDD will monitor.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["prediction"], s=10, facecolors="none", edgecolors="black")
plt.show()
```


    
![png](fig/dfr_ecdd/output_4_0.png)
    



```
# Instantiate the ECDD detector.
model = ph.DfrEcdd()
```


```
# Update the detector sequentially and store the detected alarms.
sim = ph.StreamDetection(model).fit(data["prediction"])
detection = sim.events
```


```
# Print the drift points signaled by ECDD.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    200  200   True  drift



```
# Overlay the alarms on the original numeric signal.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_ecdd/output_8_0.png)
    

