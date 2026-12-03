# LBDD Example

LBDD compares the variability of historical and recent windows using Levene's test. It is useful when the most relevant change is not the average level of the signal, but its dispersion.

In this example, LBDD is used for **virtual concept drift** detection.

**Reference:** Giusti, L., Carvalho, L., Gomes, A. T., Coutinho, R., Soares, J., and Ogasawara, E. (2021). *Analysing flight delay under concept drift*. Evolving Systems. <doi:10.1007/s12530-021-09415-z>

## Learning goal

This example is intended to show how a variance-oriented detector can be used in the same streaming workflow as the other dalheimdall methods.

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
# Load the numeric stream monitored by the detector.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```

```python
# Plot the series before starting drift detection.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()
```

```python
# Instantiate the Levene-based detector.
model = ph.DfrLbdd(target_feat="serie", window_size=100)
```

```python
# Update the detector over the stream and record each drift alarm.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```

```python
# Print the positions where LBDD detected drift.
print(detection[detection["type"] == "drift"])
```

```python
# Overlay those drift points on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```
