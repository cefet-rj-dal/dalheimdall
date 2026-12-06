# Incremental Kolmogorov-Smirnov (IKS) Example

`dfr_iks` maintains an incremental two-sample Kolmogorov-Smirnov test per feature on a treap with lazy propagation, comparing a reference sample against a sliding window in `O(log n)` per update. It targets **virtual concept drift**.

**Reference:** dos Reis, D. M., Flach, P., Matwin, S., and Batista, G. (2016). *Fast Unsupervised Online Drift Detection Using Incremental Kolmogorov-Smirnov Test*. Proceedings of the 22nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 1545-1554. <doi:10.1145/2939672.2939836>

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. IKS is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).

```python
# Load dalheimdall and the built-in synthetic data streams.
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
# Load the synthetic streams and choose the monitored features.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]
```

## Mean shift (`mv_vct_real_drift`)

Both features shift their mean by +15 at observation 250.

```python
# Load the stream with a mean shift.
data = st_drift_examples["mv_vct_real_drift"].copy()
```

```python
# Plot the features monitored by IKS.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```

```python
# Instantiate the IKS detector.
# Compare a reference sample with a sliding window of 100 rows.
model = ph.dfr_iks(window_size=100, seed=1)
```

```python
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```

```python
# Print the positions where IKS detected drift.
print(detection[detection["type"] == "drift"])
```

```python
# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()
```

## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.

```python
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```

```python
# Plot the features monitored by IKS.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```

```python
# Instantiate the IKS detector.
# Compare a reference sample with a sliding window of 100 rows.
model = ph.dfr_iks(window_size=100, seed=1)
```

```python
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```

```python
# Print the positions where IKS detected drift.
print(detection[detection["type"] == "drift"])
```

```python
# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()
```
