# Online Bayesian Change Point (onlineBcp) Example

`dfr_onlinebcp` maintains the online posterior distribution of the most recent change point under a normal model with a normal-inverse-gamma prior and geometric prior on segment lengths. It detects **virtual concept drift** in univariate numeric streams.

**Reference:** Xu, J., Yigiter, A., and Chen, J. (2022). *onlineBcp: An R package for online Bayesian change point detection*. SoftwareX, 18, 101040. <doi:10.1016/j.softx.2022.101040>

## Learning goal

This example is meant to help you understand the standard dalheimdall workflow for a distribution-based detector:

1.  load a stream;
2.  instantiate the detector;
3.  update it one observation at a time;
4.  store the detected drift points;
5.  visualize the alarms on top of the signal.


```
# Load dalheimdall so the detector and built-in datasets are available.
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
# Load the synthetic univariate stream used in the walkthrough.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```


```
# Plot the monitored variable before starting the sequential updates.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()
```


    
![png](fig/dfr_onlinebcp/output_4_0.png)
    



```
# Instantiate onlineBcp with the posterior threshold used to signal a change point
# and a normal-inverse-gamma prior (alpha, beta) suited to the scale of the stream.
model = ph.dfr_onlinebcp(target_feat="serie", theta=0.99, threshold=0.3, alpha=10.0, beta=10.0)
```


```
# Run the sequential detection loop and record every drift alarm.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```


```
# Print the drift positions detected by onlineBcp.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    114  114   True  drift
    200  200   True  drift
    413  413   True  drift



```
# Overlay the detected drifts on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_onlinebcp/output_8_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 21:12:15.575509

