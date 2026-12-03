# Multimodal QuantTree (MMQT) Example

`DfrMmqt` fits one QuantTree histogram per modality discovered via k-means on initial training batches, then tests each incoming batch against its closest modality. It targets **virtual concept drift** in multimodal batch streams.

**Reference:** Stucchi, D., Carrera, D., and Boracchi, G. (2023). *Kernel-Based and QuantTree Multimodal Change Detection in Data Streams*. IEEE Transactions on Neural Networks and Learning Systems. <doi:10.1109/TNNLS.2022.3176731>

## Learning goal

This example demonstrates batch-wise multimodal monitoring with `DfrMmqt`:

1. build a 2D stream of batches alternating between two modes, where the first mode shifts after batch 50;
2. fit `DfrMmqt` on the stream;
3. inspect the discovered number of modalities and the flagged batches;
4. plot the batch test statistic against its threshold.


```
# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```


```
# Fix the seed for reproducibility.
rng = np.random.default_rng(1)
```


```
# Batches of 64 points alternating between two modes; mode 1 shifts after batch 50.
def make_batch(center):
    return pd.DataFrame({"x": rng.normal(center, 1, 64), "y": rng.normal(center, 1, 64)})


centers = [0, 4] * 25 + [1.5, 4] * 10
stream = pd.concat([make_batch(c) for c in centers], ignore_index=True)
```


```
# Fit MMQT on the multimodal batch stream.
detector = ph.DfrMmqt(nu=64, n_train_batches=40, bins=8, n_repeats=2, n_sim=1000, seed=1)
model = detector.fit(stream)
print(model.model["n_modalities"])
```

    2



```
# Identify batches whose statistic exceeded the threshold.
out = model.drifter_output
evaluated = np.flatnonzero(out["statistic"].notna())
drifts = np.flatnonzero(out["statistic"] > out["threshold"])
print((drifts + 1) // 64)
```

    [45 48 51 53 55 57 59 61 63 65 67 69]



```
# Plot batch test statistics and threshold.
batch = (evaluated + 1) / 64
plt.figure(figsize=(8, 4))
plt.plot(batch, out["statistic"].iloc[evaluated], marker="o")
plt.plot(batch, out["threshold"].iloc[evaluated], color="blue", linestyle="--")
plt.xlabel("Batch index")
plt.ylabel("MMQT statistic")
plt.title("DfrMmqt batch statistics")
for idx in drifts:
    plt.axvline((idx + 1) / 64, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_mmqt/output_6_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:33.139361

