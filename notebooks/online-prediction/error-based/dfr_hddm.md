# HDDM Example

HDDM_A uses Hoeffding bounds to test whether the mean of the monitored error stream has increased more than expected under stationarity. In practice, this makes it a detector for **real concept drift**.

**Reference:** Frias-Blanco, I., del Campo-Avila, J., Ramos-Jimenez, G., Morales-Bueno, R., Ortiz-Diaz, A., and Caballero-Mota, Y. (2015). *Online and nonparametric drift detection methods based on Hoeffding's bounds*. IEEE Transactions on Knowledge and Data Engineering, 27(3), 810-823. <doi:10.1109/TKDE.2014.2345382>

## Learning goal

This example is a compact template for online prediction with error-based drift monitoring with dalheimdall.

```python
# Load dalheimdall and the built-in synthetic data stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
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
df = st_drift_examples["mv_real_drift"].copy()
```

```python
# Plot the binary stream monitored by DDM.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie1"], s=10, c=np.where(df["target"], "red", "black"))
plt.show()
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie2"], s=10, c=np.where(df["target"], "red", "black"))
plt.show()
```

```python
# Define features
features = ["serie1", "serie2"]

## Force Target as Factor
target = "target"
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())

# Model threshold
th = 0.5

# Simulation parameters
batch_size = 50
warmup_size = batch_size * 2
# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=seed),  # Decision Tree Classifier
    drift_method=ph.DfrHddm(drift_confidence=0.01),  # Using HDDM
    norm_class=ph.NrmMemory(norm_class=dal.MinMax()),  # Normalization with MinMax
    warmup_size=warmup_size,  # Warmup size used to train models
    incremental_memory=False,  # Do not force retrain in each batch
    class_balance="inactive",  # No class balancing
    target_uni_drifter=False,  # Uses each features individually
    active_warmup=False,  # Only trains when warmup_size rows are available
    verbose=True,  # Shows status messages
)
```

```python
# Simulation
sim = ph.StreamPrediction(model, features=features, target=target, batch_size=batch_size, th=th).fit(df)
results = sim.results.drop(columns=["elapsed"])
```

```python
# Print the positions where DDM detected drift.
print(results)
```

```python
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

```python
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie2"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle="--")
plt.show()
```
