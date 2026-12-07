# GreedyKS Example

`dfr_greedyks` performs an online one-sample Kolmogorov-Smirnov test on arbitrarily large streams using a constant-memory bucket sketch (GreedyKS). It can compare incoming observations against a known reference CDF or one estimated from an initial reference window, targeting **virtual concept drift** (or **real concept drift** when given an error signal).

**Reference:** Cardoso, D. O., and Galeno, R. (2023). *GreedyKS: Online Kolmogorov-Smirnov test with constant memory*. Journal of Computational Science, 71, 102057. <doi:10.1016/j.jocs.2023.102057>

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


    
![png](fig/dfr_greedyks/output_4_0.png)
    



```
# Instantiate GreedyKS, estimating a normal reference distribution from the first 30
# observations after each reset.
model = ph.dfr_greedyks(target_feat="serie", cdf="norm", reference_size=30, alpha=0.01)
```


```
# Run the sequential detection loop and record every drift alarm.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```


```
# Print the drift positions detected by GreedyKS.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    100  100   True  drift
    201  201   True  drift
    308  308   True  drift
    409  409   True  drift



```
# Overlay the detected drifts on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_greedyks/output_8_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 21:12:13.751484

