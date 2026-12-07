# FastLR Example

`dfr_fastlr` monitors a binary stream (such as model prediction errors `0`/`1`) by finding the best two-segment Bernoulli likelihood-ratio split over border indices with a `(1 - eps)` approximation guarantee. Because it monitors prediction errors, it detects **real concept drift**.

**Reference:** Tatti, N. (2019). *Fast Algorithm for Finding the Best Change Point in Binary Streams*. Joint European Conference on Machine Learning and Knowledge Discovery in Databases (ECML PKDD). <doi:10.1007/978-3-030-10925-7_38>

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
# Plot the binary stream monitored by FastLR.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["error"], s=10, facecolors="none", edgecolors="black")
plt.show()
```

```python
# Instantiate the FastLR detector.
model = ph.dfr_fastlr()
```

```python
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data["error"])
detection = sim.events
```

```python
# Print the positions where FastLR detected drift.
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
