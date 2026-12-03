# DDM Example

DDM monitors the online error rate of a predictive process under the assumption that a stable model should keep its error under control over time. Because it operates on model errors, it is a detector of **real concept drift**.

**Reference:** Gama, J., Medas, P., Castillo, G., and Rodrigues, P. P. (2004). *Learning with drift detection*. SBIA. <doi:10.1007/978-3-540-28645-5_29>

## Learning goal

This example is a compact template for error-based drift monitoring with dalheimdall.

```python
# Load dalheimdall and the built-in synthetic data stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```

```python
# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)
```

```python
# Load the univariate stream and derive the binary monitored signal.
st_drift_examples = ph.datasets.st_drift_examples()
data = st_drift_examples["uv_virtual_drift"].copy()
data["prediction"] = st_drift_examples["uv_virtual_drift"]["serie"] > 4
```

```python
# Plot the binary stream monitored by DDM.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["prediction"], s=10, facecolors="none", edgecolors="black")
plt.show()
```

```python
# Instantiate the DDM detector.
model = ph.DfrDdm()
```

```python
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data["prediction"])
detection = sim.events
```

```python
# Print the positions where DDM detected drift.
print(detection[detection["type"] == "drift"])
```

```python
# Show the detected drifts over the original numeric signal.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```
