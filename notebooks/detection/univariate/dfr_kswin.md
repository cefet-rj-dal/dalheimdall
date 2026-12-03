# KSWIN Example

KSWIN applies a Kolmogorov-Smirnov test between a recent window and a reference sample from older observations. It is a practical detector when you want to identify changes in the distribution of a numeric stream.

In this example, KSWIN is used for **virtual concept drift** detection.

**Reference:** Raab, C., Heusinger, M., and Schleif, F.-M. (2020). *Reactive soft prototype computing for concept drift streams*. Neurocomputing, 416, 340-351. <doi:10.1016/j.neucom.2019.11.111>

## Learning goal

This example demonstrates how to use a classical window-based statistical test inside the dalheimdall update loop.

```python
# Load dalheimdall and the synthetic univariate stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```

```python
# Fix the seed for reproducibility.
seed = 1
rng = np.random.default_rng(seed)
```

```python
# Load the numeric stream used by the detector.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```

```python
# Plot the monitored variable before detection.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()
```

```python
# Instantiate KSWIN with explicit window parameters.
model = ph.DfrKswin(target_feat="serie", window_size=100, stat_size=50)
```

```python
# Update the detector sequentially and store the alarm positions.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```

```python
# Print the points where KSWIN raised drift alarms.
print(detection[detection["type"] == "drift"])
```

```python
# Overlay the detected drifts on the original stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```
