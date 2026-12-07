# Page-Hinkley Example

The Page-Hinkley test monitors cumulative deviations from a running mean and raises an alarm when those deviations become persistently large. It is a classical sequential change-point detector and a good tool for learning the idea of stream monitoring.

In this example, Page-Hinkley is used on a numeric stream, so the interpretation is **virtual concept drift**.

**Reference:** Page, E. S. (1954). *Continuous inspection schemes*. Biometrika, 41(1/2), 100-115. <doi:10.2307/2333009>

## Learning goal

This example is meant to help you understand the standard dalheimdall workflow for a distribution-based detector:

1.  load a stream;
2.  instantiate the detector;
3.  update it one observation at a time;
4.  store the detected drift points;
5.  visualize the alarms on top of the signal.

```python
# Load dalheimdall so the detector and built-in datasets are available.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```

```python
# Fix the seed to keep the example reproducible.
seed = 1
rng = np.random.default_rng(seed)
```

```python
# Load the synthetic univariate stream used in the walkthrough.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```

```python
# Plot the monitored variable before starting the sequential updates.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()
```

```python
# Instantiate the Page-Hinkley detector, watching for both increases and decreases of the mean.
model = ph.dfr_page_hinkley(target_feat="serie", min_instances=10, delta=2.0, threshold=15, direction="both")
```

```python
# Run the sequential detection loop and record every drift alarm.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```

```python
# Print the drift positions detected by Page-Hinkley.
print(detection[detection["type"] == "drift"])
```

```python
# Overlay the detected drifts on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```

```python
print(f"Successfull run at {datetime.now()}")
```
