# HDDM Example

HDDM_A uses Hoeffding bounds to test whether the mean of the monitored error stream has increased more than expected under stationarity. In practice, this makes it a detector for **real concept drift**.

**Reference:** Frias-Blanco, I., del Campo-Avila, J., Ramos-Jimenez, G., Morales-Bueno, R., Ortiz-Diaz, A., and Caballero-Mota, Y. (2015). *Online and nonparametric drift detection methods based on Hoeffding's bounds*. IEEE Transactions on Knowledge and Data Engineering, 27(3), 810-823. <doi:10.1109/TKDE.2014.2345382>

## Learning goal

This example demonstrates how to use a statistically grounded error-based detector within the standard dalheimdall workflow.

```python
# Load dalheimdall and the synthetic stream example.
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
# Load the stream and derive the binary monitored signal.
st_drift_examples = ph.datasets.st_drift_examples()
data = st_drift_examples["uv_virtual_drift"].copy()
data["prediction"] = st_drift_examples["uv_virtual_drift"]["serie"] > 4
```

```python
# Plot the binary stream that HDDM_A will monitor.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["prediction"], s=10, facecolors="none", edgecolors="black")
plt.show()
```

```python
# Instantiate the HDDM_A detector.
model = ph.DfrHddm()
```

```python
# Process the stream sequentially and record the detector alarms.
sim = ph.StreamDetection(model).fit(data["prediction"])
detection = sim.events
```

```python
# Print the detected drift points.
print(detection[detection["type"] == "drift"])
```

```python
# Overlay the alarms on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```
