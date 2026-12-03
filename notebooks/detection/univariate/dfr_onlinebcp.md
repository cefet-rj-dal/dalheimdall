# Online Bayesian Change Point (onlineBcp) Example

`DfrOnlinebcp` maintains the online posterior distribution of the most recent change point under a normal model with a normal-inverse-gamma prior and geometric prior on segment lengths. It detects **virtual concept drift** in univariate numeric streams.

**Reference:** Xu, J., Yigiter, A., and Chen, J. (2022). *onlineBcp: An R package for online Bayesian change point detection*. SoftwareX, 18, 101040. <doi:10.1016/j.softx.2022.101040>

## Learning goal

This example shows how to detect change points with `DfrOnlinebcp`:

1. create a univariate stream with a shift in mean;
2. run `DfrOnlinebcp` on the stream;
3. inspect the estimated change points (`model.changepoints`) and posterior probabilities;
4. plot the stream with detected change points overlaid.

```python
# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```

```python
# Fix the seed for reproducibility.
rng = np.random.default_rng(1)
```

```python
# Univariate stream with a mean shift at observation 101.
data = pd.DataFrame({"serie": np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 100)])})
```

```python
# Run onlineBcp on the stream.
model = ph.DfrOnlinebcp(target_feat="serie", theta=0.95, threshold=0.7).fit(data)
print(model.changepoints)
```

```python
# Plot the stream and mark detected change points.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(data)), data["serie"])
plt.xlabel("Observation")
plt.ylabel("serie")
plt.title("DfrOnlinebcp detections")
plt.axvline(100, color="blue", linestyle="--")
for idx in model.changepoints["location"]:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()
```

```python
print(f"Successfull run at {datetime.now()}")
```
