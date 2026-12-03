# Parallel Activations Drift Detector (PADD) Example

`DfrPadd` passes incoming data chunks through a random, untrained neural network and applies repeated t-tests to compare the resulting output activations against those collected since the last drift. It detects **virtual concept drift** in multivariate streams without labels.

**Reference:** Komorniczak, J., and Ksieniewicz, P. (2024). *PADD: Parallel Activations Drift Detector*. arXiv:2404.07776.

## Learning goal

This example shows how to run `DfrPadd` on a 10-feature chunked stream:

1. build 12 chunks of 200 observations where 3 of the 10 features shift at chunk 7;
2. fit `DfrPadd` on the stream;
3. inspect the fraction of significant activation tests in `drifter_output["significant"]`;
4. plot the significance ratio across chunks against the threshold.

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
# 12 chunks of 200 observations; features 1..3 shift by +1 from chunk 7 onward.
x = rng.standard_normal((2400, 10))
x[1200:, :3] = x[1200:, :3] + 1
stream = pd.DataFrame(x, columns=[f"V{i}" for i in range(1, 11)])
```

```python
# Fit PADD on the multivariate stream.
detector = ph.DfrPadd(
    chunk_size=200,
    outputs=12,
    replications=12,
    sample_size=50,
    alpha=0.07,
    threshold=0.19,
    seed=1,
)
model = detector.fit(stream)
```

```python
# Inspect evaluated chunks and detected drifts.
out = model.drifter_output
evaluated = np.flatnonzero(out["significant"].notna())
print(pd.DataFrame({"idx": evaluated, "significant": out["significant"].to_numpy()[evaluated]}))
drifts = np.flatnonzero(out["significant"].notna() & (out["significant"] > 0.19))
print(drifts)
```

```python
# Plot proportion of significant activations per chunk.
plt.figure(figsize=(8, 4))
plt.plot((evaluated + 1) / 200, out["significant"].iloc[evaluated], marker="o")
plt.xlabel("Chunk index")
plt.ylabel("Significant fraction")
plt.title("DfrPadd activation test ratio")
plt.axhline(0.19, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline((idx + 1) / 200, color="red", linestyle="--")
plt.show()
```

```python
print(f"Successfull run at {datetime.now()}")
```
