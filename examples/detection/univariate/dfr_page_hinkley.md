# Page-Hinkley Example

The Page-Hinkley test monitors cumulative deviations from a running mean and raises an alarm when those deviations become persistently large. It is a classical sequential change-point detector and a good tool for learning the idea of stream monitoring.

In this example, Page-Hinkley is used on a numeric stream, so the interpretation is **virtual concept drift**.

**Reference:** Page, E. S. (1954). *Continuous inspection schemes*. Biometrika, 41(1/2), 100-115. <doi:10.2307/2333009>

## Learning goal

This example gives a compact introduction to a classic sequential detector and shows how easily it fits into the dalheimdall update loop.


```
# Load dalheimdall and the synthetic stream example.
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
# Load the univariate numeric stream monitored in this example.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```


```
# Plot the monitored signal before detection.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()
```


    
![png](fig/dfr_page_hinkley/output_4_0.png)
    



```
# Instantiate the Page-Hinkley detector.
model = ph.DfrPageHinkley(target_feat="serie")
```


```
# Update the detector sequentially and record every drift alarm.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```


```
# Print the detected drift points.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    204  204   True  drift



```
# Overlay those alarms on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_page_hinkley/output_8_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:54.194910

