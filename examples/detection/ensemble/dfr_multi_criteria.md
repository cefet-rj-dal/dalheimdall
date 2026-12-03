# Multi-Criteria Example

`DfrMultiCriteria` combines several distribution-based detectors into a single decision. Each detector keeps monitoring the stream on its own, and the combination rule decides when their alarms amount to a drift: `"or"` reports a drift as soon as any detector does, `"and"` when every detector has reported one within `fuzzy_window` observations, and `"fuzzy"` when the decaying weights of the recent alarms exceed half the number of detectors.

In this example, the combined detectors monitor a numeric stream, so the interpretation is **virtual concept drift**.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. <doi:10.1145/2523813>

## Learning goal

This example shows how to combine detectors that see different kinds of change (Page-Hinkley reacts to shifts of the mean and LBDD to changes of spread) and how to read the decision of each one in `drifter_output`.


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


    
![png](fig/dfr_multi_criteria/output_4_0.png)
    



```
# Combine a detector of mean shifts with a detector of spread changes.
model = ph.DfrMultiCriteria(
    drifter_list={
        "ph": ph.DfrPageHinkley(target_feat="serie"),
        "lbdd": ph.DfrLbdd(target_feat="serie", window_size=100, alpha=0.001),
    },
    combination="or",
)
```


```
# Update the combined detector sequentially and record every drift alarm.
sim = ph.StreamDetection(model).fit(serie[["serie"]])
detection = sim.events
```


```
# Print the detected drift points.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    125  125   True  drift
    204  204   True  drift
    327  327   True  drift
    427  427   True  drift



```
# Fit the combined detector on the whole stream to inspect the decision of each detector.
model = model.fit(serie[["serie"]])
print(model.drifter_output.head())
print(model.drifter_output.sum())
```

          ph   lbdd
    0  False  False
    1  False  False
    2  False  False
    3  False  False
    4  False  False
    ph      1
    lbdd    7
    dtype: int64



```
# Overlay the combined alarms on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_multi_criteria/output_9_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:07.673819

