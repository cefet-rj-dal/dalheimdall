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
# Load the error stream: 1 = wrong prediction, 0 = correct prediction.
# The error rate rises from about 10% to 50% at row 250 (real drift).
st_drift_examples = ph.datasets.st_drift_examples()
data = st_drift_examples["uv_error_real_drift"].copy()
```

```python
# Plot the binary stream monitored by DDM.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["error"], s=10, facecolors="none", edgecolors="black")
plt.show()
```

```python
# Instantiate the DDM detector. A longer warm-up (min_instances=50) avoids
# alarms while the error-rate estimate is still based on few observations.
model = ph.dfr_ddm(min_instances=50)
```

```python
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data["error"])
detection = sim.events
```

```python
# Print the positions where DDM detected drift.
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
