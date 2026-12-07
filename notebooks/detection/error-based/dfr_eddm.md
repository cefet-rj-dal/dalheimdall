# EDDM Example

EDDM extends DDM by monitoring the distance between classification errors instead of only the error rate. This makes it especially useful when **real concept drift** is gradual rather than abrupt.

**Reference:** Baena-Garcia, M., del Campo-Avila, J., Fidalgo, R., Bifet, A., Gavaldà, R., and Morales-Bueno, R. (2006). *Early drift detection method*. Fourth International Workshop on Knowledge Discovery from Data Streams.

## Learning goal

This example is a practical template for users who want to monitor gradual degradation in predictive behavior.

```python
# Load dalheimdall and the built-in synthetic stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```

```python
# Fix the seed so the results are reproducible.
seed = 1
rng = np.random.default_rng(seed)
```

```python
# Load the error stream: 1 = wrong prediction, 0 = correct prediction.
# The error rate rises from about 10% to 50% at row 250 (real drift).
st_drift_examples = ph.datasets.st_drift_examples()
data = st_drift_examples["uv_error_real_drift"].copy()
```

```python
# Visualize the binary stream that EDDM will monitor.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["error"], s=10, facecolors="none", edgecolors="black")
plt.show()
```

```python
# Instantiate the EDDM detector. A stricter drift level (out_control_level=0.8)
# ignores the natural fluctuation of the distance between errors.
model = ph.dfr_eddm(out_control_level=0.8)
```

```python
# Process the stream sequentially and store each detected alarm.
sim = ph.StreamDetection(model).fit(data["error"])
detection = sim.events
```

```python
# Print the drift alarms returned by EDDM.
print(detection[detection["type"] == "drift"])
```

```python
# Show the detected drifts over the rolling error rate (window of 30 rows).
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(data)), data["error"].rolling(30).mean(), color="black")
plt.ylabel("Rolling error rate")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```
